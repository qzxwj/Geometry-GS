# Step 6.6：Feature 与 Scaling Controller Arithmetic Codec 实现与验证报告

本文记录 Smol-GS Step 6.6 真实属性算术编解码器的设计、实现、单元测试、真实 20k 快照验证、独立进程解码、码率核对与性能基准结果。核心代码实现于 [smol_attribute_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_attribute_codec.py)，自动化测试与实景脚本位于 [test_smol_attribute_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_attribute_codec.py) 与 [verify_step6_6_arithmetic_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step6_6_arithmetic_codec.py)。

## 1. 复用的 HAC/HAC++ 编解码模块

经只读核查 [encodings_cuda.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py) 与已编译 CUDA 扩展 `arithmetic`（源码归档于 [arithmetic.zip](file:///home/lsh/Data/xwj/Geometry-GS/submodules/arithmetic.zip) 中的 `arithmetic_kernel.cu` 与 `arithmetic.cpp`），Step 6.6 直接复用底层已编译通用 CUDA 算子，不重写或重编 CUDA 内核，同时彻底剥离 HAC/HAC++ 的 Anchor-Offset、Offset Mask、Feature Bank、Channel_CTX_fea 与双分量 GMM 分支：

| 组件 / 接口 | 数据类型与张量规格 | 精度与范围约束 | 依赖与隔离状态 |
| :--- | :--- | :--- | :--- |
| `arithmetic.calculate_cdf(mean, scale, Q, min_val, max_val)` | 输入一维连续 CUDA `float32`，输出二维 `float32` `[L, K+1]` | 左尾至右尾节点按 `(min + i - 0.5) * Q` 采样，内部强制 `scale >= 1e-9` | 仅需 CUDA；Python 侧补充 `lower[:, 0] = 0.0` 与 `lower[:, -1] = 1.0` |
| `arithmetic.arithmetic_encode(sym, cdf, eff_chunk, N, Lp)` | `sym` 为相对偏移 CUDA `int16`；返回 `uint8` 字节流与 `int32` 块字节计数 | 16-bit range coder，`precision = 16`，要求 `Lp - 1 <= 32768` | 外层新增 `span <= 32767` 与 64 MiB 自适应拆块及 CRC32 头校验 |
| `arithmetic.arithmetic_decode(cdf, payload_u8, cnt_i32, eff_chunk, N, Lp)` | 输出相对偏移 CUDA `int16` | 使用完全对称的 `binsearch` 与 `__float2int_rn` | 解码调用 CUDA 前执行全量包头、计数非负、总和及边界检查 |
| Step 6.3 / 6.4 / 4 已建基础设施 | `export_binary_hash` / `load_binary_hash`、`SmolEntropyContextModel`、`build_geometry_compression_snapshot` / `decode_geometry_bytes` | 复用 `SMOLBH01` 位打包二值 Hash 与 `SMOLGEO1` 规范 Morton 几何码流 | 不修改任何原有核心模块与 20k Checkpoint |

## 2. 符号及 CDF 数学规范

对任意属性矩阵 $A \in \mathbb{R}^{N \times D}$（`abstract_feature` 为 $D = 8$，对数空间 `_scaling_controller` 为 $D = 3$）及广播步长 $Q \in \mathbb{R}_{>0}^{N \times D}$：

1. **符号生成与反量化**：编码前执行 $k = \operatorname{round}(A / Q)$ 生成 `torch.int32` 符号，显式校验步长严格大于 0 且所有符号满足 $|k| \le 2^{23} - 1 = 8388607$，拒绝 HAC++ 式的静默钳位，从而保障 CUDA `calculate_cdf` 中 `(k_min + i - 0.5) * Q` 的 `float32` 半整数尾数无损表示。反量化固定执行 $\hat{A} = k \cdot Q$；对于对数尺度，解码后仅通过 `activate_quantized_scaling_controller` 执行单次 `torch.exp`。
2. **向量化贪心自适应分块**：`plan_arithmetic_blocks` 按 C-contiguous row-major 展开后的一维符号序列划分连续分块 `[elem_offset, elem_offset + elem_len)`，同时满足跨度上限 $k_{\max} - k_{\min} \le 32767$ 与单块稠密 CDF 显存预算 $4 \cdot L \cdot (k_{\max} - k_{\min} + 2) \le 64\,\text{MiB}$。若出现极端跳变符号，分块宽度可合法退化为单元素常量块 $K = 1$ 而不丢弃符号。
3. **尾部合并与合法归一化**：调用 `arithmetic.calculate_cdf` 后显式覆写 `lower[:, 0] = 0.0` 与 `lower[:, -1] = 1.0`，将左尾 $(-\infty, (k_{\min}+0.5)Q]$ 并入 `sym = 0`、右尾并入 `sym = K - 1`，随后严格检验 `lower` 有限性、位于 `[0.0, 1.0]` 且沿末维单调不减。
4. **16-bit 整数 CDF 量化**：`float_cdf_to_int16_cdf` 精确复现 `arithmetic_kernel.cu` 整数变换：对于 $K = k_{\max} - k_{\min} + 1$ 个离散符号，令 $M_{\text{new}} = 65536 - K$，则 $F_{:, j} = \operatorname{round}(\text{CDF}_{:, j} \cdot M_{\text{new}}) + j$ 对 $j \in [0, K-1]$ 成立且 $F_{:, K} = 65536$，数学上强制保证 $F_{:, 0} = 0$、$F_{:, K} = 65536$、总频率严格等于 `65536` 且每个离散符号最小频率至少为 `1`。

## 3. 属性排序方式

1. **最终模型规范顺序**：直接采用 Step 4 `build_geometry_compression_snapshot` 生成的 **Morton 升序**排列 `[0 .. U-1]`。该顺序由去重后的 `unique_morton_codes` 唯一确定，完全脱离训练阶段临时高斯下标；解码端只需通过 `decode_geometry_bytes` 解包 `geometry.smolgeo` 即可独立重构同序体素中心 `quantized_xyz`，实现与 `feature`、`_scaling_controller` 的严格逐行对齐。
2. **连续几何临时诊断顺序**：在未执行 30k 体素去重前的诊断对比中，提供 `canonicalize_continuous_attributes` 对 `(x, y, z)` 执行确定性字典序重排 `np.lexsort((z, y, x))` 并以相同置换同步索引特征与对数尺度；测试证实随机打乱训练行序后重排结果与编码字节流完全一致。
3. **展平与两级分块边界**：二维 `[N, D]` 符号统一按 C-contiguous row-major 展平为 `[N * D]`。上下文预测固定按 `context_batch_size = 4096` 分块执行，与 `.smolac` 内部基于 `[N * D]` 符号极值规划的算术分块完全正交解耦；算术块内再按 `eff_chunk = min(cuda_chunk_size, elem_len)` 切分为独立 CUDA 并行子块，编码与解码读取同一全局头 `cuda_chunk_size` 与块头 `elem_len` 精确恢复全部子块边界。

## 4. 文件格式

Stepped 属性算术码流 `.smolac` 采用自定义紧凑小端二进制容器 `SMOLAC01`，并搭配序列化权重与元数据组成独立属性包：

```text
features.smolac / scales.smolac (Magic = b"SMOLAC01", Version = 1)
├── Global Header (36 bytes, <8sHHQIIII):
│     magic(8B), version(u16=1), flags(u16=0), num_rows(u64),
│     num_cols(u32), cuda_chunk_size(u32), num_blocks(u32), crc32(u32)
└── Body (num_blocks contiguous adaptive blocks):
      ├── Block Header (36 bytes, <QQiiIQ):
      │     elem_offset(u64), elem_len(u64), k_min(i32), k_max(i32),
      │     num_cuda_chunks(u32), payload_len(u64)
      ├── Chunk Byte Counts: int32[num_cuda_chunks] (<{num_cuda_chunks}i)
      └── Arithmetic Payload: uint8[payload_len]
```

独立解码所需完整文件集合如下，严禁写入任何训练 Checkpoint、优化器动量或原始连续属性：

- `geometry.smolgeo`：Step 4 规范 Morton 八叉树及 Huffman 几何码流。
- `hash.smolhash`：Step 6.3 `SMOLBH01` 位打包二值 Hash 表与冻结 `SmolHashBound`。
- `mlp_h.pt`：`serialize_mlp_h_weights` 输出的 `MLP_h` 权重及配置，支持 `float32` 与 `float16` 存储。
- `features.smolac` 与 `scales.smolac`：两条各自独立封装、互不依赖的特征与对数尺度算术比特流。
- `codec_meta.json`：记录 `num_gaussians`、`feat_dim`、`scaling_dim`、`scale_domain = "log"`、`order_mode`、`mlp_dtype`、`context_batch_size`、`cuda_chunk_size`、`max_cdf_bytes`、`context_config` 及各流精确字节长度。

## 5. 合成数据 Round-trip

在 [test_smol_attribute_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_attribute_codec.py) 中验证了全部 11 项合成边界场景，所有用例均实现 `decode(encode(symbols)) == symbols` 逐元素无损还原：

- **分布与数值极值**：全零 `[64, 8]`、全正 `[64, 8]`、正负混合 `[128, 8]`、单符号常量块 $K=1$ 取值 `0` / `7` / `-13`、超大跳变混合符号 `[-200000, 200000, ±8000000]` 触发多块自适应拆分、空张量 `N = 0`，以及超限符号 $|k| > 2^{23} - 1$ 拒绝保护。
- **分布参数覆盖**：极小到较大标准差 $\sigma \in \{10^{-6}, 10^{-3}, 1.0, 100.0\}$ 与步长 $Q \in \{10^{-4}, 0.1, 0.5, 5.0\}$ 正交组合全部通过。
- **分块与残缺尾部**：在 `[13, 8]`、`[17, 3]`、`[503, 8]` 等维度及 `cuda_chunk_size` 取 `1`、`7`、`16`、`10000` 与 `max_cdf_bytes = 64 KiB` 强分块条件下，所有完整块与末尾不完整块均无损解码。
- **损坏码流拒绝**：截断字节流、篡改魔数、单比特翻转触发 CRC32 校验失败、伪造合法 CRC32 但注入负 `cnt`、以及输入尺寸不匹配均在进入任何 CUDA 核前由 Python 验证层拦截并抛出 `ValueError`。

## 6. 真实模型 Round-trip

通过 [verify_step6_6_arithmetic_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step6_6_arithmetic_codec.py) 在真实 20k Checkpoint [stage_ckpt_step20000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth) 上完成四组实景验证，结果汇总于 [step6_6_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step6_6_verify/step6_6_summary.json)：

| 验证场景 | Morton 有效高斯数 | 权重存储精度 | 特征 / 尺度整数符号一致 | 特征 / 对数尺度 / 物理尺度最大浮点偏差 |
| :--- | :--- | :--- | :--- | :--- |
| Scenario A：16384 子集未拟合上下文 | `16384` | `float32` | `True` / `True` | `0.0` / `0.0` / `0.0` |
| Scenario B：16384 子集 80 步拟合后 | `16384` | `float32` | `True` / `True` | `0.0` / `0.0` / `0.0` |
| Scenario C：Scenario B 重编码对比 | `16384` | `float16` | `True` / `True` | `0.0` / `0.0` / `0.0` |
| Scenario D：完整 20k 快照（原 563413 点去重后） | `556025` | `float32` | `True` / `True` | `0.0` / `0.0` / `0.0` |

在 Scenario B 中进一步将编码端与解码端还原得到的 `(xyz, quantized_feature, effective_scaling_controller)` 输入从 20k 模型迁移的 `SmolAttributeDecoder`，解码出的下游渲染属性 `color`、`opacity`、`rotation` 与 `scaling` 最大逐元素绝对误差全部为 `0.0`。

## 7. 整数 CDF 一致性

为消除 FP32/FP16 存储误差及 Tensor Core 与混精度漂移导致编解码端概率表错位，[smol_attribute_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_attribute_codec.py) 强制执行以下一致性链条：

1. **先序列化后预测**：`encode_model_attributes_bundle` 在构建 CDF 前先调用 `export_binary_hash` 与 `serialize_mlp_h_weights`，再从二进制字节反序列化回载真实二值 Hash 权重与目标精度 `MLP_h` 权重，随后才计算 `(mu, sigma, step)`。因此即便启用 `mlp_dtype="float16"` 将 `mlp_h.pt` 从 `130568 B` 压缩至 `66504 B`，编解码两端仍保持严格同源权重。
2. **禁用混精度与 TF32**：复用了 Step 6.4 `SmolEntropyContextModel.predict_entropy_parameters` 的 `mode="encode"` 与 `mode="decode"` 分支，全程关闭 `autocast`、`allow_tf32`，并固定 `context_batch_size = 4096`。
3. **哈希校验实证**：在全部 A–D 四组真实快照及独立子进程测试中，`return_int_cdf_hashes=True` 对每个自适应分块计算 16-bit 整数 CDF 张量的 SHA-256 摘要，编码端与解码端特征流全部 `1` 至 `13` 块及尺度流全部 `1` 至 `16` 块的整数 CDF 摘要均 100% 逐字节一致。

## 8. 独立进程解码测试

在 `test_independent_subprocess_decode_with_morton_geometry` 与 `verify_step6_6_arithmetic_codec.py` Scenario B 中，仅向临时目录写入 `geometry.smolgeo`、`hash.smolhash`、`mlp_h.pt`、`features.smolac`、`scales.smolac` 与 `codec_meta.json`，随后启动全新子进程执行：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m utils.smol_attribute_codec --bundle-dir <tmpdir> --out-pt <out.pt> --device cuda --return-int-cdf-hashes
```

实测结果：

- 子进程返回码为 `0`，在完全不加载任何 `.pth` 训练 Checkpoint 与原始特征张量的前提下，完成从几何体素解码、Hash 回写、FP32 上下文重建到两路算术解码与单次 `exp()` 激活的全流程，总墙钟耗时 `3695.45 ms`，核心解码耗时 `955.98 ms`。
- 还原出的 `feature_symbols`、`scaling_symbols` 以及全部分块 16-bit 整数 CDF 摘要与编码端完全一致，特征张量与有效物理尺度最大绝对偏差均为 `0.0`。

## 9. 理论码率与实际码率

| 指标 | Scenario A：16384 未拟合 FP32 | Scenario B：16384 已拟合 FP32 | Scenario C：16384 已拟合 FP16 | Scenario D：556025 全量未拟合 FP32 |
| :--- | :--- | :--- | :--- | :--- |
| Feature NLL 估计码长 `bits` | `706648.50` | `241475.47` | `241476.19` | `24471936.00` |
| Scaling NLL 估计码长 `bits` | `648716.88` | `240489.73` | `240489.98` | `21340132.00` |
| NLL 理论平均码率 `bits/splat` | `82.7249` | `29.4168` | `29.4169` | `82.3921` |
| Feature 净负载 / 含头块总字节 | `84346 B` / `84474 B` | `30196 B` / `30324 B` | `30196 B` / `30324 B` | `2914384 B` / `2916692 B` |
| Scaling 净负载 / 含头块总字节 | `70392 B` / `70484 B` | `30055 B` / `30147 B` | `30054 B` / `30146 B` | `2331614 B` / `2332918 B` |
| `.smolac` 头与 `cnt` 计数表开销 | `220 B` | `220 B` | `220 B` | `3612 B` |
| 实际属性流总比特 `file_bytes * 8` | `1239664 bits` | `483768 bits` | `483760 bits` | `41996880 bits` |
| 实际属性码率 `bits/splat` | `75.6631` | `29.5269` | `29.5264` | `75.5306` |
| 实际码率 / NLL 估计值比值 | `0.9146` | `1.0037` | `1.0037` | `0.9167` |
| 附属元数据开销 `Hash / MLP_h / Meta / Geo` | `220960 / 130568 / 1447 / 54211 B` | `220960 / 130568 / 1447 / 54211 B` | `220960 / 66504 / 1446 / 54211 B` | `220960 / 130568 / 1452 / 1139711 B` |

理论码率与实际码流差异来源分析：

1. **已拟合场景仅 `0.37%` 额外开销**：在 Scenario B 与 C 中，实际属性总比特分别为 `483768 bits` 与 `483760 bits`，相对于 NLL 理论估计值 `481965.20` 与 `481966.17 bits` 仅高出 `0.374%` 与 `0.372%`。该微弱差值源于 `.smolac` 的 `220 B` 容器头与 `cnt` 数组开销、16-bit 整数 CDF 量化舍入损失以及各 CUDA 子块末尾 `32-bit` 刷新对齐。
2. **未拟合极端长尾场景实际码流更小的数学机理**：Scenario A 与 D 的实际码流与 NLL 比值为 `0.9146` 与 `0.9167`（低于 `1.0`）。其根本原因在于未拟合网络面对 `-12.0` 等极端对数尺度时产生大量 `p_raw << 1e-6` 的长尾离群符号，NLL 损失受 `p_min = 1e-6` 截断按 `-log2(1e-6) = 19.93 bits/symbol` 计价；而在算术编码端，所有极值尾概率被合并至端符号 `sym = 0` 与 `sym = K - 1` 且受 16-bit 量化最小频率 `1/65536` 封顶（单符号上界约为 `16 bits`），同时每块边界区间严格覆盖极值，从而使长尾离群点实际耗费的比特低于下限钳位后的 NLL 估计。

## 10. 编码及解码性能

全量 8 组单元测试回归命令执行如下，共 61 项测试全部通过：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_attribute_codec.py tests/test_smol_quantization_and_nll.py tests/test_smol_entropy_model.py tests/test_smol_hash_grid.py tests/test_smol_octree_codec.py tests/test_smol_renderer.py tests/test_smol_stage_scheduler.py tests/test_smol_stage_entry.py -v
```

- 回归测试结果：`Ran 61 tests in 48.184s — OK`。
- 实景性能指标：
  - Scenario B（`16384` 点、`14 + 5` 个 CUDA 块）：总编码 `842.50 ms`（其中特征与尺度算术核各耗时 `121.56 ms` 与 `104.88 ms`），总解码 `779.01 ms`（特征与尺度算术解码各耗时 `134.82 ms` 与 `132.37 ms`）。
  - Scenario D（`556025` 点、特征 `13` 块 `451` 个 CUDA 子块、尺度 `16` 块 `173` 个 CUDA 子块）：总编码 `15903.40 ms`（特征/尺度算术部分 `3574.58 ms` / `4326.56 ms`），总解码 `16036.04 ms`（特征/尺度算术部分 `3497.69 ms` / `4674.40 ms`），CUDA 峰值显存仅 `973.84 MB`。
  - 耗时主要受限于全量分块时的 `return_int_cdf_hashes=True` 整数 CDF 生成与 `context_batch_size = 4096` 上下文前向，以及 `arithmetic.calculate_cdf` / `arithmetic_encode` 内部的 `cudaDeviceSynchronize()` 阻塞。

## 11. 当前支持范围及剩余风险

1. **硬件与浮点确定性范围**：当前编解码验证基于同台 Linux CUDA 主机、禁用 `autocast` 与 TF32 的固定 `context_batch_size` 环境下执行。不同 GPU 架构、CUDA 小版本或驱动之间的 `erfc` / 矩阵乘最后一比特差异仍可能导致个别边界 CDF 舍入跳变，跨异构 GPU 解码的一致性尚未实测验证。
2. **CUDA 依赖与无 CPU Fallback**：复用的 `arithmetic` 算子是纯 CUDA 扩展，当前独立编码与独立解码流程均强制要求可见 CUDA GPU，尚未实现纯 CPU 算术编码 fallback。
3. **符号跨度极端跳变下的容器效率**：当符号序列在极大正负值间高频震荡时，`plan_arithmetic_blocks` 会自动退化为多个小跨度或单元素块以严守 `span <= 32767` 与 `64 MiB` 内存上限，此时每块 `36 B + 4*chunks B` 头部开销会明显升高；正常连续优化收敛后的场景仅需少量分块（如 `16384` 点仅 `1` 块、`556025` 点仅 `13` 至 `16` 块）。
4. **工程里程碑边界**：Step 6.6 尚未接入 20k–30k 与 30k–35k 完整训练循环，亦未将完整 `.zip` 六件套打包入口集成至 `train.py`，该部分将在后续 Step 6.7 及最终打包验收阶段完成。
