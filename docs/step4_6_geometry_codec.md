# Step 4.6：Occupancy Octree 与 Huffman 几何编解码器实现报告

## 一、本次任务目标

基于 Step 4.5 产出的无重复规范 Morton 排序体素快照 `SmolGeometrySnapshot`，实现 Smol-GS（`arXiv:2512.00850v3`）独立几何压缩编码器与解码器，覆盖稀疏 Morton 前缀 Occupancy Octree 构建、自上而下 BFS 字节序列化、独立 Octree 解码器、Canonical Huffman 熵编解码、版本化二进制码流容器 `SMOLGEO1` 封装与读取、合成及真实场景（`tandt/truck`）多深度 `R ∈ {14, 15, 16, 17, 18}` 无损一致性及码率基准测试，为后续特征熵编码接入提供稳定的空间几何主干。

本阶段严格不修改属性预测网络 `SmolAttributeDecoder`、光栅化子模块 `submodules/*`、原始 HAC++ 代码路径及 `train.py`。

---

## 二、论文依据与前序设计约定

| 参考来源 | 对应内容 | 本实现约定 |
| --- | --- | --- |
| Smol-GS v3 Section 3.1 / Eq. (1) | 非对称 AABB、体素边长 $\text{voxel\_size} = (\mathbf{x}_{\max} - \mathbf{x}_{\min}) / 2^R$、$\lfloor \cdot \rfloor$ 量化与体素中心反量化 | 复用 [smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py) `float64` 核心几何算子，码流保存 `float32` 边界 `[3]` |
| Smol-GS v3 Section 3.2 / Sec. 3.3 | 深度 $R$ 的 8 叉树空间划分、每个最深体素最多保留一个 Gaussian、BFS Occupancy Byte 序列化与 Huffman 熵编码 | 在 [smol_octree_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py) 中通过稀疏 Morton 前缀构建树并执行 BFS 字节流 Huffman 压缩 |
| Step 4.2 设计方案 [step4_2_geometry_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_2_geometry_design.md) | `child_id = 4*x_bit + 2*y_bit + z_bit`、MSB-first 层级前缀、LSB-first Occupancy Byte `1 << child_id`、`SMOLGEO1` `78` 字节定长头 + `(sym, len)` 码本 | 完全遵循 `SMOLGEO_HEADER_STRUCT = <8sHHBB2s3f3fQQQQIH`（78 字节）与 `CRC32` 全域校验 |
| 环境约束（Step 4.1 审计） | 仓库环境未安装 Kaolin SPC（`KAOLIN_SPC_MAX_LEVELS = 15` 且亦不支持 `R = 16..18`）与 `bitarray` | 使用纯 PyTorch + NumPy 稀疏 Morton 前缀树与自研确定性 Canonical Huffman，不引入外部编译依赖 |

---

## 三、新增与验证文件清单

| 文件路径 | 角色说明 | 主要符号 |
| --- | --- | --- |
| [utils/smol_octree_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py) | 稀疏 Occupancy Octree、Canonical Huffman 与 `SMOLGEO1` 编解码器实现 | [`OccupancyOctree`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L46)、[`build_occupancy_octree`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L232)、[`decode_occupancy_octree`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L299)、[`HuffmanCodebook`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L70)、[`huffman_encode_bytes`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L530)、[`huffman_decode_bytes`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L585)、[`encode_geometry_snapshot`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L794)、[`decode_geometry_file`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L946)、[`verify_roundtrip_consistency`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L966) |
| [tests/test_smol_octree_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_octree_codec.py) | 手工真值、Huffman 边界、全检查 A–E、损坏拦截及独立子进程解码单元测试 | [`TestSmolOctreeCodec`](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_octree_codec.py#L33) |
| [tests/verify_step4_6_real_scene.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step4_6_real_scene.py) | `tandt/truck` 真实场景多深度 `R=14..18` 压缩率、内存耗时与渲染一致性验证脚本 | [`main`](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step4_6_real_scene.py#L58) |
| [outputs/step4_6_verify/step4_6_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step4_6_verify/step4_6_summary.json) | 真实场景实测 JSON 指标输出（含 SHA-256 与各深度明细） | — |
| [outputs/step4_6_verify/truck_R16.smolgeo](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step4_6_verify/truck_R16.smolgeo) | `tandt/truck` 在 `R=16` 下导出的独立磁盘几何码流文件（`266,222` 字节） | — |

---

## 四、核心数据结构、数学定义与 Tensor Shape

### 4.1 稀疏 Occupancy Octree 构建与解码

设已排序且无重复的叶节点 Morton 编码向量为 $m \in \mathbb{Z}^{U}$（`int64`，严格单调递增），对应八叉树深度为 $R$。

自底向上由层 $r = R$ 至 $1$ 迭代提取节点前缀：

$$\text{prefix}_{r} \xrightarrow{} \text{parent\_prefix} = \text{prefix}_{r} \gg 3, \qquad \text{child\_id} = \text{prefix}_{r} \mathbin{\&} 7 \in \{0, \dots, 7\}$$

利用前缀严格递增性质，直接使用线性扫描 `torch.unique_consecutive(parents, return_inverse=True)` 聚合同父节点子节点，并通过二维布尔掩码张量 `has_child[M, 8]` 的幂等赋值完成按位 OR 聚合：

$$\text{occupancy}_i = \bigvee_{c \in \text{children}(i)} (1 \ll c) \in \{1, \dots, 255\}$$

该方式天然避免对未去重子节点直接求和导致的进位污染，并将结果按浅层到深层反转拼接，输出 `uint8` BFS 字节流及长度为 $R$ 的每层内部节点计数 `level_node_counts`（根节点固定为 `1`）。解码器 [`decode_occupancy_octree`](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py#L299) 仅接收字节流、`depth` 与可选 `expected_num_leaves`，通过预计算查找表 `_OCC_CHILDREN_MASK[256, 8]` 与 `np.nonzero` 逐层重建规范 Morton 编码 `morton_codes [U]` 与整数体素索引 `voxel_indices [U, 3]`，全过程不构建 $2^{3R}$ 稠密网格或 $8^R$ 完整节点树。

### 4.2 确定性 Canonical Huffman 编码

- 输入字节表符号域为 `0..255`（在 Occupancy 字节流中实际出现为 `1..255` 的子集，最多 `255` 个活跃符号）。
- 对频率相同的子树按最小符号索引打破平局，确保给定输入字节流生成的码长序列完全确定。
- 按 `(code_length, symbol)` 升序分配规范前缀码（MSB-first 比特序写入字节流，末尾不足字节部分以 `0` 填充，并在容器头显式保存 `num_valid_bits`）。
- 特殊单符号边界情况 `S == 1` 时分配 `code_length = 1, code = 0`，避免生成 `0` 比特空编码导致死循环或无法区分有效字节数。
- 解码端采用 `10`-bit 查找表（`LUT_SIZE = 1024`）加速短码字，对于超过 `10` 位的长码自动回退至规范 `first_code[length]` 逐位匹配分支，并严格校验 Kraft 不等式、末尾零填充、总有效比特数与字节流长度一致性。

### 4.3 `SMOLGEO1` 二进制容器格式

定长文件头为小端序 `78` 字节（`struct.Struct("<8sHHBB2s3f3fQQQQIH")`）：

| 偏移范围 | 字段 | 类型 | 大小 | 说明 |
| --- | --- | --- | --- | --- |
| `0..8` | `magic` | `char[8]` | `8` B | 固定魔数 `b"SMOLGEO1"` |
| `8..10` | `version` | `uint16` | `2` B | 容器版本号，当前为 `1` |
| `10..12` | `flags` | `uint16` | `2` B | 保留标志位，默认 `0` |
| `12..13` | `octree_depth` | `uint8` | `1` B | 八叉树深度 $R \in [1, 20]$ |
| `13..14` | `child_order_flag` | `uint8` | `1` B | `0` 表示 `child_id = 4*x + 2*y + z`，MSB 层序，LSB 占用位 |
| `14..16` | `reserved` | `bytes[2]` | `2` B | `b"\x00\x00"` |
| `16..28` | `aabb_min` | `float32[3]` | `12` B | 场景包围盒最小角点 `[3]` |
| `28..40` | `aabb_max` | `float32[3]` | `12` B | 场景包围盒最大角点 `[3]` |
| `40..48` | `num_splats` | `uint64` | `8` B | 去重后唯一体素及叶节点数 $U$ |
| `48..56` | `num_occ_bytes` | `uint64` | `8` B | BFS 原始 Occupancy 字节数 |
| `56..64` | `num_valid_bits` | `uint64` | `8` B | Huffman 码流精确有效比特数 |
| `64..72` | `payload_byte_len` | `uint64` | `8` B | Huffman 压缩字节负载长度 |
| `72..76` | `crc32` | `uint32` | `4` B | 除 `crc32` 自身外全部头字段、码本与负载的 CRC32 校验和 |
| `76..78` | `num_huffman_symbols` | `uint16` | `2` B | 码本符号条目数 $S \in [1, 256]$ |
| `78..78+2S` | `huffman_table` | `(uint8, uint8)[S]` | `2S` B | 规范有序 `(symbol, code_length)` 序列 |
| `78+2S..end` | `payload` | `uint8[payload_byte_len]` | 变长 B | MSB-first 位打包 Huffman 负载字节 |

---

## 五、设计决策与精度、安全权衡

1. **为什么保留 `float32` 形式持久化 AABB**：当前 `SmolGaussianModel` 的可学习坐标 `self._xyz` 及渲染前坐标均使用 `float32`，默认 `compute_aabb` 输出也为 `float32`，序列化为 `float32[3]` 只需 `24` 字节且在反量化时与编码端快照的 `float32` 边界逐比特一致；内部体素中心运算仍由 `dequantize_xyz` 自动提升至 `float64` 以防整数偏移精度损失。
2. **为什么自实现稀疏 Octree 与 Canonical Huffman 而非依赖 Kaolin / `bitarray`**：实际检查当前 `HAC++` 环境均未安装这两个扩展包，且 Kaolin SPC 默认编译宏 `KAOLIN_SPC_MAX_LEVELS = 15` 无法支持消融实验所需的 $R = 16, 17, 18$；当前纯 PyTorch + NumPy 稀疏构建支持 $R \in [1, 20]$ 并在真实场景下完整通过验证。
3. **恶意或损坏码流防御**：容器解析与 Octree 解码层分别设置了 `max_leaves = 50_000_000` 与 `max_occ_bytes = 200_000_000` 上限，结合 `CRC32`、零占用字节拦截、截断检查、尾部冗余字节检查与 Kraft 不等式校验，杜绝畸形输入引发的内存爆炸或静默错误。

---

## 六、实际测试命令、真实场景基准数据与结果

### 6.1 全量回归与单元测试

执行命令：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest \
  tests/test_smol_geometry.py \
  tests/test_smol_morton_and_pe.py \
  tests/test_smol_dedup.py \
  tests/test_smol_octree_codec.py \
  tests/test_smol_attribute_decoder.py \
  tests/test_smol_representation.py \
  tests/test_smol_renderer.py -v
```

测试结果：`46` 个测试用例全部通过（耗时 `3.521s`，`0` 失败、`0` 跳过）。其中 `tests/test_smol_octree_codec.py` 的 `6` 项测试涵盖：

- `R=2` 手工参考真值 `q = [[0,0,0], [0,0,1], [3,3,3]]` -> `morton = [0, 1, 63]` -> `bfs_bytes = [129, 3, 128]` 与 `level_node_counts = (1, 2)` 精确一致；
- Canonical Huffman 单符号 `S=1`、非 `8` 倍数有效比特长、大于 `10` 位的深树回退分支、码本序列化与错误填充/Kraft 违例拦截；
- `R ∈ {1, 2, 14, 16, 18}` 合成快照与退化零跨度 AABB 在 CPU 与 CUDA 上 A–E 全项无损回环；
- 独立子进程冷启动读取磁盘 `.smolgeo` 文件并比对所有重建张量的 SHA-256 摘要。

### 6.2 真实场景 `tandt/truck` 多深度压缩与独立解码测试

执行命令（`--eval --resolution 2`，初始 SfM 点数 `136,029`，训练 `10` 步开启 `positional_encoding="octree"`）：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python tests/verify_step4_6_real_scene.py
```

#### 表 1：多深度 $R \in \{14, 15, 16, 17, 18\}$ 码率、开销与无损一致性实测

| 深度 $R$ | 去重后 Splats $U$ | 原始 Float32 XYZ（B） | 理论 $3R$ 量化（B） | `int64` Morton（B） | 原始 BFS 字节（B） | Huffman 负载（B） | 码本（B） | 头+AABB（B） | 实际码流总字节（B） | 总比特率（bits/splat） | 编码耗时（ms） | 解码耗时（ms） | 编码峰值 Py RAM / GPU（MB） | 解码峰值 Py RAM / GPU（MB） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `14` | `113,080` | `1,356,960` | `593,670` | `904,640` | `272,454` | `157,326` | `510` | `78` | `157,914` | `11.172` | `327.19` | `951.60` | `2.65` / `503.91` | `5.27` / `576.45` |
| `15` | `125,797` | `1,509,564` | `707,609` | `1,006,376` | `385,534` | `211,766` | `510` | `78` | `212,354` | `13.505` | `432.30` | `1150.90` | `3.56` / `532.41` | `6.17` / `617.92` |
| `16` | `129,989` | `1,559,868` | `779,934` | `1,039,912` | `511,331` | `265,634` | `510` | `78` | `266,222` | `16.384` | `550.71` | `1477.84` | `4.69` / `541.30` | `6.67` / `634.86` |
| `17` | `131,719` | `1,580,628` | `839,709` | `1,053,752` | `641,320` | `319,574` | `510` | `78` | `320,162` | `19.445` | `682.51` | `1742.14` | `5.88` / `596.75` | `6.98` / `697.04` |
| `18` | `132,713` | `1,592,556` | `895,813` | `1,061,704` | `773,039` | `372,214` | `510` | `78` | `372,802` | `22.473` | `895.39` | `2256.83` | `7.05` / `629.88` | `7.19` / `735.84` |

所有 `5` 个深度下的检查项 A–E（`aabb_exact`、`morton_exact`、`voxel_exact`、`octree_code_exact`、`qxyz_exact`、`requant_exact`）全部返回 `True`，`qxyz_max_diff_vs_snapshot = 0.0`。以默认 `R = 16` 为例，磁盘实测文件大小 `266,222` 字节，每 Gaussian 仅需 `16.384 bits`，相对原始 `float32` 坐标压缩约 `5.86x`（`96.0 -> 16.384 bits/splat`），相对定长 `48`-bit 量化坐标压缩约 `2.93x`。

#### `R=16` 独立子进程冷启动解码与渲染等价性实测

- 独立子进程仅接收磁盘路径 [truck_R16.smolgeo](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step4_6_verify/truck_R16.smolgeo)，成功重建 `129,989` 个体素节点及 `16` 层节点计数 `[1, 8, 28, 87, 207, 575, 1657, 4606, 11010, 21622, 34234, 46993, 63394, 88032, 113080, 125797]`，其 BFS 字节流、`morton_codes`、`voxel_indices`、`quantized_xyz` 与 `octree_code` 的 SHA-256 均与编码侧严格相等。
- 前 `5` 个评估视角下，编码快照渲染与从磁盘独立解码重建后的渲染结果逐像素最大绝对误差 `render_max_diff_across_eval_views = 0.0`（共同评估指标 `PSNR = 13.5808`、`SSIM = 0.3770`、`LPIPS = 0.6473`；注意该数值仅为 `10` 步微调连通性检查产物，不用于衡量收敛后重建质量）。
- 编码与多深度快照构建前后，在线模型参数 `_xyz`、`_feature`、`_scaling_controller` 与原始点云张量均保持完全不可变。

---

## 七、工程假设、已知限制与待决问题

1. **纯 Python 循环导致的 CPU Huffman 编解码延迟**：当前在 `R=16`、约 `51.1 万` BFS 字节输入下，编码耗时 `550.71 ms`、解码耗时 `1477.84 ms`。该开销在导出阶段完全可接受，但若未来需要高频在线压缩评估，可将 Huffman 位打包/查找表解压循环替换为 C++/Cython 扩展或 `uint64` 分块向量化实现。
2. **Huffman 符号长度上限**：为配合无符号 `64`-bit 移位缓冲，当前限定单符号最大 Huffman 码长 `MAX_HUFFMAN_CODE_LEN = 63`（实际场景 `R=14..18` 最大码长仅 `15..17`）。
3. **仅完成几何坐标与八叉树结构压缩**：`abstract_feature [U, 8]`、`scaling_controller_raw [U, 3]` 与 `SmolAttributeDecoder` 权重尚未纳入压缩码流；当前验证中快照与解码重建共用内存中的特征张量及解码网络，独立部署时需等待属性与网络量化压缩完成。

---

## 八、下一阶段依赖条件

1. 实现属性预测特征 `abstract_feature`、尺度参数 `scaling_controller` 及 `SmolAttributeDecoder` 参数的量化与熵编码，并将几何字节流与属性码流按体素去重后的规范 Morton 顺序（`[U]` 行序）对齐封装至完整场景压缩包。
2. 在训练主流程 `train.py` 中明确接入连续坐标训练期、坐标量化稳态微调期以及最终导出期的调度切换，确保训练期和评估期均调用与码流一致的 AABB 与 $R$ 配置。
