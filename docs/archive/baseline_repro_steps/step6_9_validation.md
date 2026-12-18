# Step 6.9：完整 Smol-GS 模型导出、独立解码及第六步最终验收报告

本报告记录 Smol-GS（`arXiv:2512.00850v3`）第六步最终阶段验收：基于 Step 6.8 产出的 35k Checkpoint，完成 `smol_gs_compressed_model` 自包含 `.zip` 模型打包、严格隔离独立进程冷启动解码与测试集渲染验收，并汇总 20k–35k 全流程量化指标、码率拆分、工程假设以及 Step 7 率失真实验接口。

---

## 1. 完整 Smol-GS 复现架构

Smol-GS 全流程由表示与解码模块、5 阶段训练调度器及双域熵压缩编解码管线构成，核心数据流如下：

- **表示层与属性预测网络**：以独立无锚点的 Abstract Gaussian 为基元，持久化参数为几何中心 `_xyz`（Shape `[N, 3]`）、抽象特征 `_feature`（Shape `[N, 8]`）及对数空间尺度控制器 `_scaling_controller`（Shape `[N, 3]`）。渲染时对可见高斯通过全局 `SmolAABB` 获取 `3*R = 48` 维二进制 Morton 位置编码并经 `mlp_oct`（`48 -> 64 -> 64 -> 8`）映射为 8 维局部结构特征，与观察方向、归一化视角距离拼接成 20 维增广特征 `f*`，分别送入 `mlp_opacity`、`mlp_color`、`mlp_rotation`、`mlp_scaling` 完成 1-to-1 解码并送入 CUDA 栅格化器。
- **5 阶段训练管线（[smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py)）**：
  1. `0–1.5k` Warm-up：基础几何与属性预热，关闭 ADC。
  2. `1.5k–15k` Densification：开启梯度自适应加密与不透明度/边界剪枝。
  3. `15k–20k` Compaction：停止加密，启用稀疏不透明度正则与剪枝至稳定点数 `N = 563,413`。
  4. `20k–30k` Feature Compression（[smol_feature_compression.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_feature_compression.py)）：挂载 Binary Hash Grid 与 `MLP_h`，训练期向属性注入加性均匀噪声并以 Gaussian NLL 联合优化码率与画质。
  5. `30k–35k` Coordinate Compression（[smol_coordinate_compression.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_coordinate_compression.py)）：在 `30000` 步执行单次原子 `R=16` 体素量化、`"first"` 冲突去重与 `morton_ascending` 重排，高斯点数收敛至 `U = 555,457` 并冻结 `_xyz`，继续微调属性、解码 MLP 与熵上下文至 `35000` 步。
- **最终封装与独立解码（[smol_package_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_package_codec.py)）**：按规范顺序打包 `manifest.json`、`geometry.smolgeo`、`hash.smolhash`、`mlp_h.pt`、`decoder_mlps.pt`、`features.smolac`、`scales.smolac`；解码端仅凭 `.zip` 即可完整还原推理态 `SmolGaussianModel` 并执行渲染。

---

## 2. 数学定义及论文依据

1. **尺度正值约束（Sec. 3.3 Eq. 3）**：对数尺度控制器经单一 `exp()` 激活映射为物理上界：

$$s_{\text{eff}} = \exp(\tilde{\ell}), \quad s_{\text{final}} = s_{\text{eff}} \odot \sigma\bigl(\mathrm{MLP}_s(f^*)\bigr)$$

2. **Hybrid 2D/3D Binary Hash Grid 与 `MLP_h`（Appendix A.4 Table A6）**：3D 分辨率 `12` 层 `[18..514]`、`log2_hashmap_size = 13`；2D 平面按 `("xy", "xz", "yz")` 顺序各自 `4` 层 `[130, 258, 514, 1026]`、`log2_hashmap_size = 15`，每层 `4` 维特征拼接为 `96` 维上下文向量。权重前向经 STE 二值化至 `{-1, +1}`；总潜在参数量为 `441,568 × 4 = 1,766,272`。`MLP_h` 结构为 `96 -> 128 -> 128 -> 24`（`32,024` 参数），输出拆分为 `feature_mean [N,8]`、`feature_std [N,8]`、`scaling_mean [N,3]`、`scaling_std [N,3]` 及逐点量化步长调制项 `feature_quant_adjustment [N,1]`、`scaling_quant_adjustment [N,1]`。

3. **自适应步长与量化规则（Sec. 3.4）**：训练期采用加性均匀噪声近似量化误差，推理与最终编码采用确定性硬舍入：

$$q_a = q_{\min} + q_{\text{base},a} \cdot (1 + \tanh(\text{adj}_a)), \quad \hat{k}_a = \mathrm{round}\!\left(\frac{a}{q_a}\right), \quad \hat{a} = \hat{k}_a \cdot q_a$$

其中 `q_min = 1e-6`，`q_base_feature = 0.5`，`q_base_scaling = 0.1`。

4. **Gaussian NLL 率损失（互斥积分区间）**：率损失使用 `p_min = 1e-6` 与互斥区间 `[a - 0.5*q, a + 0.5*q]` 的高斯 CDF 差值计算：

$$p(\hat{a}) = \mathrm{clamp}\!\left(\Phi\!\left(\frac{\hat{a} + 0.5\,q_a - \mu_a}{\sigma_a}\right) - \Phi\!\left(\frac{\hat{a} - 0.5\,q_a - \mu_a}{\sigma_a}\right),\ p_{\min},\ 1.0\right), \quad R_a = -\frac{1}{N}\sum_{i,d}\log_2 p(\hat{a}_{i,d})$$

训练总损失为 `(1 - 0.2) * L1 + 0.2 * (1 - SSIM) + 0.0005 * (R_f + R_s)`。

---

## 3. HAC/HAC++ 代码复用范围

仓库对原有 HAC/HAC++ 底层实现保持严格边界：仅直接复用已编译并验证的 CUDA 算子与底层数据接口，未改写原有 CUDA Kernel，亦未带入 Anchor-Offset 专属剪枝或位流逻辑。

- **直接复用的原始算子与函数**：
  - `submodules/gridencoder` 编译扩展 `_gridencoder` 及 `GridEncoder`（被 [smol_hash_grid.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py) 封装为 12 层 3D + 三向 2D 混合二值编码器）。
  - `arithmetic` CUDA 算术编码扩展（被 [smol_attribute_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_attribute_codec.py) 调用 `arithmetic.calculate_cdf`、`arithmetic.arithmetic_encode` 与 `arithmetic.arithmetic_decode`）。
  - `diff_gaussian_rasterization` CUDA 光栅化器（被 [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) 调用执行 1-to-1 渲染及保守包围球 prefilter）。
  - `simple_knn._C.distCUDA2`（被 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) 用于点云初始化尺度估算）。
- **未复用逻辑**：不复用原有 Anchor-Offset 层级结构、负不透明度与 Offset 剪枝分支，不复用原项目特有文件头及基于 Anchor 的属性编码顺序。

---

## 4. 所有新增和修改文件

基于 `git status --short` 核查仓库相对提交 `a1a040e` 的全部变更文件如下：

- **已有文件修改**：[train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py)、[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py)、[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py)、[smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py)、[smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py)、[step5_7_training_scheduler.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step5_7_training_scheduler.md)。上述 Stage 1–6.8 受保护核心代码在 Step 6.9 中保持完全只读。
- **Step 6.1–6.9 新增核心源码与入口**：[smol_stage_entry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_stage_entry.py)、[smol_hash_grid.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py)、[smol_entropy_model.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_entropy_model.py)、[smol_quantization.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_quantization.py)、[smol_attribute_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_attribute_codec.py)、[smol_feature_compression.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_feature_compression.py)、[smol_coordinate_compression.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_coordinate_compression.py)、[smol_package_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_package_codec.py)。
- **新增测试与运行脚本**：[test_smol_hash_grid.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_hash_grid.py)、[test_smol_entropy_model.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_entropy_model.py)、[test_smol_quantization_and_nll.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_quantization_and_nll.py)、[test_smol_attribute_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_attribute_codec.py)、[test_smol_feature_compression_training.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_feature_compression_training.py)、[test_smol_coordinate_compression_training.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_coordinate_compression_training.py)、[test_smol_package_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_package_codec.py)、[test_smol_stage_entry.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_stage_entry.py)、[run_step6_7_feature_compression.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/run_step6_7_feature_compression.py)、[run_step6_8_coordinate_compression.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/run_step6_8_coordinate_compression.py)、[run_step6_9_validation.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/run_step6_9_validation.py)，以及各阶段核验与性能脚本。
- **阶段技术文档**：[step6_1_compression_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step6_1_compression_audit.md) 至 [step6_9_validation.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step6_9_validation.md)。

---

## 5. 20k–30k 训练结果

基于 20k 预压缩 Checkpoint 在 `tandt/truck`（`--resolution 2 --eval`，`219` 训练视角、`32` 测试视角，`N = 563,413` 恒定不变）完成 10,000 步属性压缩训练，详情见 [step6_7_feature_compression_training.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step6_7_feature_compression_training.md)：

- 训练硬件与耗时：单张 RTX 4090 GPU 总耗时 `766.48 s`，日志净步时 `72.62 ms/step`，CUDA 峰值显存 `3774.38 MB`。
- 质量与码率收敛：
  - `20k` 初始硬量化 `eval_hard`：`PSNR = 26.4409 dB`，`SSIM = 0.9121`，`LPIPS = 0.1282`，NLL 估码率 `80.1133 bits/splat`，真实属性 `.smolac` 为 `5,198,506 B`（`73.8145 bits/splat`）。
  - `25k` 中点硬量化：`PSNR = 26.8989 dB`，`SSIM = 0.9211`，`LPIPS = 0.1128`，NLL 估码率 `25.2260 bits/splat`，真实属性为 `1,777,847 B`。
  - `30k` 结束硬量化：`PSNR = 27.0208 dB`，`SSIM = 0.9222`，`LPIPS = 0.1108`（超越 20k 未量化参考 `26.8358 dB` 达 `0.1850 dB`），NLL 估码率 `23.0199 bits/splat`，真实属性降为 `1,621,071 B`（`23.0179 bits/splat`），累计压缩属性体积 `68.82%`。

---

## 6. 30k–35k 训练结果

在 `30000` 步从 [stage_ckpt_step30000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage4_truck_r2/checkpoints/stage_ckpt_step30000.pth) 提交 `R=16` 体素量化与 `"first"` 去重，详情见 [step6_8_coordinate_compression_training.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step6_8_coordinate_compression_training.md)：

- **去重与重排**：点数由 `563,413` 合并 `7,956` 个重复占用体素（冲突比例 `1.4121%`），定格为 `U = 555,457`，坐标重构 `coord_l2_mae = 0.001961`，并按 `morton_ascending` 同步切片迁移 Adam 动量与训练缓冲区。
- **边界冲击与恢复**：30k 进入合法 Stage 5 起点 D 时，因体素离散化 `-0.1011 dB` 与冲突去重 `-0.0439 dB`，硬量化指标降至 `PSNR = 26.8732 dB`、`SSIM = 0.9176`、`LPIPS = 0.1149`、`rate = 23.0357 bits/splat`。随后在冻结 `_xyz`（`_xyz.requires_grad = False`、`lr_xyz = 0.0`）下微调 5,000 步（`383.242 s`，平均 `76.648 ms/step`，峰值显存 `3977.155 MB`），32.5k 升至 `PSNR = 26.9499 dB`、`rate = 22.5891 bits/splat`，35k 收敛至 `PSNR = 26.9283 dB`、`SSIM = 0.9208`、`LPIPS = 0.1117`、`rate = 22.0291 bits/splat`。期间 Binary Hash 符号共翻转 `35,288 / 1,766,272` 位，占比 `1.9979%`。

---

## 7. 完整模型文件格式

通过 `export_smol_package()` 导出的 `.zip` 档案采用 `ZIP_DEFLATED` 压缩并固定包含 `7` 个文件，严格禁止存在多余文件或外部依赖；[manifest.json](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_package_codec.py) 完整记录格式版本号 `model_format_version = 1`、字节序 `little`、高斯总数 `555,457`、`feat_dim = 8`、`octree_depth = 16`、`scale_domain = "log"`、全部子编解码器魔数与版本（`SMOLGEO1` v1、`SMOLAC01` v1、`SMOLBH01` v1）、全局 `SmolAABB` 与独立 `SmolHashBound`、6 个 MLP 架构及精度配置、分块参数（`context_batch_size = 4096`、`cuda_chunk_size = 10000`、`max_cdf_bytes = 268435456`），以及所有 6 个二进制成员的精确字节数、CRC32 与 SHA-256 校验值。

| 归档成员 | 底层格式与编码机制 | 核心持久化内容 |
| :--- | :--- | :--- |
| `manifest.json` | UTF-8 JSON | 顶层格式与架构元数据、量化超参、规范排序、块配置及完整性 SHA-256 表 |
| `geometry.smolgeo` | `SMOLGEO1` v1 | `78 B` 头（含 `SmolAABB` 与 `depth=16`）、`510 B` Canonical Huffman 码表及稀疏 BFS Octree 占用比特流 |
| `hash.smolhash` | `SMOLBH01` v1 | 二值权重 `{-1, +1}` 1-bit 小端位打包负载（`220,784 B` 权重 + 头与冻结 `SmolHashBound`），不含 FP32 影子参数 |
| `mlp_h.pt` | `smol_mlp_h_weights` v1 | `MLP_h` 权重、网络配置及存储精度标签（`float32` 或 `float16`） |
| `decoder_mlps.pt` | `smol_decoder_mlps_weights` v1 | `mlp_opacity`、`mlp_color`、`mlp_rotation`、`mlp_scaling`、`mlp_oct` 权重、架构配置及存储精度 |
| `features.smolac` | `SMOLAC01` v1 | Morton 升序展开的 `[555457, 8]` Abstract Feature CUDA 算术编码字节流与块头 |
| `scales.smolac` | `SMOLAC01` v1 | Morton 升序展开的 `[555457, 3]` log-space Scaling Controller CUDA 算术编码字节流与块头 |

---

## 8. 各组件实际码率

针对 35k Checkpoint（磁盘大小 `160,446,738 B` / `160.447 MB` / `153.014 MiB`；对应等价 FP32 推理参数及二值哈希表原始大小 `38,642,916 B` / `38.643 MB` / `36.853 MiB`），同时评估导出 FP32 与 FP16 权重两种 `.zip` 包的精确分项大小（`U = 555,457`）：

### FP32 权重包：[smol_truck_35k_float32.zip](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/smol_truck_35k_float32.zip)

| 统计组件 | 未压缩字节 Bytes | 未压缩 MB 十进制 | 未压缩 MiB 二进制 | ZIP 内压缩后 Bytes | 占每高斯比特数 bits/splat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `geometry.smolgeo` | `1,138,771` | `1.138771` | `1.086017` | `1,124,085` | `16.4012`（ZIP 前） |
| `features.smolac` | `935,869` | `0.935869` | `0.892514` | `936,134` | `13.4789` |
| `scales.smolac` | `591,429` | `0.591429` | `0.564031` | `591,614` | `8.5181` |
| `hash.smolhash` | `220,960` | `0.220960` | `0.210724` | `219,961` | `3.1824` |
| `mlp_h.pt` | `130,568` | `0.130568` | `0.124519` | `120,733` | `1.8805` |
| `decoder_mlps.pt`（5 个渲染 MLP） | `353,020` | `0.353020` | `0.336666` | `324,419` | `5.0844` |
| `manifest.json` | `5,713` | `0.005713` | `0.005448` | `1,977` | `0.0823` |
| 未压缩模型包总计 | `3,376,330` | `3.376330` | `3.219919` | — | `48.6278` |
| **最终 ZIP 文件** | — | — | — | **`3,319,663`** | **`47.8116`**（`3.319663 MB` / `3.165877 MiB`） |

### FP16 权重包：[smol_truck_35k_float16.zip](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/smol_truck_35k_float16.zip)

| 统计组件 | 未压缩字节 Bytes | 未压缩 MB 十进制 | 未压缩 MiB 二进制 | ZIP 内压缩后 Bytes | 占每高斯比特数 bits/splat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `geometry.smolgeo` | `1,138,771` | `1.138771` | `1.086017` | `1,124,085` | `16.4012` |
| `features.smolac` | `935,850` | `0.935850` | `0.892496` | `936,115` | `13.4786` |
| `scales.smolac` | `591,433` | `0.591433` | `0.564034` | `591,618` | `8.5181` |
| `hash.smolhash` | `220,960` | `0.220960` | `0.210724` | `219,961` | `3.1824` |
| `mlp_h.pt` | `66,504` | `0.066504` | `0.063423` | `61,049` | `0.9578` |
| `decoder_mlps.pt`（5 个渲染 MLP） | `180,988` | `0.180988` | `0.172604` | `164,244` | `2.6067` |
| `manifest.json` | `5,712` | `0.005712` | `0.005447` | `1,982` | `0.0823` |
| 未压缩模型包总计 | `3,140,218` | `3.140218` | `2.994745` | — | `45.2272` |
| **最终 ZIP 文件** | — | — | — | **`3,099,794`** | **`44.6450`**（`3.099794 MB` / `2.956194 MiB`） |

相对 35k Checkpoint（`160.447 MB`）压缩倍率约为 `51.8×`（FP16 ZIP），相对推理等价 FP32 参数（`38.643 MB`）压缩倍率为 `12.47×`（FP16 ZIP）与 `11.64×`（FP32 ZIP）。

---

## 9. 理论码率与实际码率比较

严格区分仅覆盖硬量化属性符号的 NLL 估计码率与算术编码真实字节（不得将含几何/Hash/MLP 的整包 `.zip` 大小直接充当属性码率对比分母），以下为 [step6_9_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/step6_9_summary.json) 中的精确统计（FP32 包与 FP16 包误差均在千分之一内）：

| 对比口径（FP32 包，`U = 555,457`） | Feature bits | Scaling bits | 合计 bits | 合计 bits/splat | 相对 NLL 估计比值 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 理论估计：属性符号 NLL 之和 | `7,465,324.5` | `4,770,892.5` | `12,236,217.0` | `22.0291` | `1.00000` |
| 实际纯算术 payload（不含头与分块表） | `7,462,952.0` | `4,718,472.0` | `12,181,424.0` | `21.9305` | `0.99552` |
| 实际 `.smolac` 文件（含全局头与块长度表） | `7,486,952.0` | `4,731,432.0` | `12,218,384.0` | `21.9970` | `0.99854` |
| 经 ZIP DEFLATE 后包内压缩长度 | `7,489,072.0` | `4,732,912.0` | `12,221,984.0` | `22.0035` | `0.99884` |

多维偏差成因剖析：

1. **概率下界与尾部编码**：`p_min = 1e-6` 触发比例极低（特征通道仅 `0.0649%`、尺度通道 `0.8487%`），算术编码支持域外尾部通过整数范围覆盖而不依赖逃逸码序列。
2. **16-bit 整数 CDF 量化重归一化**：CUDA `arithmetic.calculate_cdf` 将连续双边高斯 CDF 离散至 `uint16`（最大计数 `65536`）并保证非零最小步宽，实测使得高密度主区实际分配比特甚至略低于浮点 NLL，纯 payload 比值为 `0.99552`。
3. **有限精度序列化的 FP16 检查**：`mlp_dtype = "float16"` 下，`MLP_h` 参数偏移导致特征/尺度均值 MAE 约 `2.09e-4`、`2.55e-4`，仅 `321 / 4,443,656` 特征元素与 `186 / 1,666,371` 尺度元素跨过半整数舍入边界；由于编码器显式先序列化并重载 FP16 `mlp_h.pt` 再构建 CDF，编码与解码端的 16-bit 整数 CDF 完全一致。
4. **头部及 Chunk 终止开销**：`features.smolac` 含 `24,000 bits`（`3,000 B`）全局/块头及 chunk 字节数表，`scales.smolac` 含 `12,960 bits`（`1,620 B`），合计额外封装开销仅占 `0.30%`。
5. **ZIP DEFLATE 对算术流的几乎零冗余**：高质量算术码流接近白噪声，DEFLATE 在 `features.smolac` 与 `scales.smolac` 上无法继续压缩，反增 `450 B` deflate 帧头；ZIP 净体积缩减全额来自 `decoder_mlps.pt`（省 `28,601 B` / FP16 下省 `16,744 B`）、`geometry.smolgeo`（省 `14,686 B`）、`mlp_h.pt`（省 `9,835 B` / FP16 下省 `5,455 B`）与 `manifest.json`（省 `3,736 B`）。

---

## 10. 完整 Round-trip 结果

使用 `compare_encoder_snapshot_vs_decoded_model()` 在全部 `32` 个测试视角上逐项比对编码端与 `.zip` 独立解码模型，并在 [step6_9_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/step6_9_summary.json) 留下完整审计记录：

- **FP32 包与 FP16 包各自匹配精度下的 Round-trip 全量 13 项指标**：
  - 整数体素坐标：`exact_match = true`（`max_abs_diff = 0.0`）
  - Morton Codes：`exact_match = true`
  - Binary Hash Grid 权重：`exact_match = true`
  - Feature 整数符号：`exact_match = true`；Scaling Controller 整数符号：`exact_match = true`
  - 16-bit 整数 CDF 哈希：`feature_int_cdf_exact = true`、`scaling_int_cdf_exact = true`
  - 反量化 `quantized_xyz`、`quantized_feature`、`quantized_log_scaling`、`effective_scaling_controller` 与 `octree_embedding`：`max_abs_diff = 0.0`
  - 32 测试视角下逐点预测属性：`predicted_color_max_abs_diff = 0.0`、`predicted_opacity_max_abs_diff = 0.0`、`predicted_scale_max_abs_diff = 0.0`、`predicted_rotation_max_abs_diff = 0.0`
  - 32 测试视角渲染图像：`rendered_image_max_abs_diff = 0.0`、`rendered_image_mean_mae = 0.0`
- **FP16 相对原始 FP32 模型额外精度核验**：解码端测试指标差值分别为 `ΔPSNR = +0.0000497 dB`、`ΔSSIM = +0.0000031`、`ΔLPIPS = -0.0000063`，证明 FP16 权重存储可稳定节省约 `219.9 KB` ZIP 空间且对概率分布和最终渲染画质影响可以忽略。
- **源 Checkpoint 不可变性证明**：导出前后计算 35k Checkpoint 的 SHA-256 均为 `90c6297a963431991f061c90ad43b0b03174087e93c6f08881031e85126c85b9`，无任何就地改动。

---

## 11. 独立进程解码结果

在全新临时隔离工作目录 `/tmp/smol_step6_9_iso_*`（目录内仅放置 `.zip` 文件副本，与原始训练输出目录 `outputs/smol_stage5_truck_r2` 完全隔离，仅借助测试数据集目录读取测试相机外参与 Ground Truth 评估图像）通过子进程运行：

```bash
python -m utils.smol_package_codec eval-zip \
  --zip-path /tmp/smol_step6_9_iso_*/smol_truck_35k_float16.zip \
  --source-path /home/lsh/Data/xwj/data/tandt/truck \
  --resolution 2 --eval --fps-repeats 5 --save-render-count 4
```

- 独立子进程返回码均为 `0`（FP32 与 FP16 均通过）。
- 同进程解码评估与独立子进程解码评估之间：`psnr_abs_diff = 0.0`、`ssim_abs_diff = 0.0`、`lpips_abs_diff = 0.0`，整数 CDF SHA-256 哈希全等。

---

## 12. 解码模型渲染图像

由独立进程从 `smol_truck_35k_float32.zip` 与 `smol_truck_35k_float16.zip` 解码后直接渲染生成并保存 `4` 个均匀间隔测试视角的预测图及 GT 并排对比图（分辨率 `490 × 273`），文件已真实落盘于 [decoded_renders_float32](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/decoded_renders_float32) 与 [decoded_renders_float16](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/decoded_renders_float16)：

| 测试视角文件（FP16 独立解码渲染） | PSNR dB | SSIM | LPIPS |
| :--- | :---: | :---: | :---: |
| [view000_000001_gt_vs_pred.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/decoded_renders_float16/view000_000001_gt_vs_pred.png) | `28.3028` | `0.9404` | `0.0837` |
| [view008_000065_gt_vs_pred.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/decoded_renders_float16/view008_000065_gt_vs_pred.png) | `24.9130` | `0.9108` | `0.1214` |
| [view016_000129_gt_vs_pred.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/decoded_renders_float16/view016_000129_gt_vs_pred.png) | `27.6299` | `0.9113` | `0.1280` |
| [view024_000193_gt_vs_pred.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage6_9_export/decoded_renders_float16/view024_000193_gt_vs_pred.png) | `29.6014` | `0.9297` | `0.1396` |

经直接查看生成的 `GT vs Pred` 对比图确认：车身木栏纹理、褪色漆面与锈迹细节、轮胎轮毂结构及地面铺装接缝重建清晰一致，无色偏、浮影或块状撕裂伪影。

---

## 13. 最终质量指标

以下最终质量与码率口径严格来自各自真实 `.zip` 独立解码模型在 `tandt/truck`（`--resolution 2 --eval`，`32` 测试视角，`490 × 273`）上的实测结果（`fps_repeats = 5`，共 `160` 帧）：

| 解码模型包 | 高斯数 `N` | PSNR dB | SSIM | LPIPS | 渲染帧率 FPS | ZIP 大小 MB / MiB | 总整包 Bits per Splat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `smol_truck_35k_float32.zip` | `555,457` | `26.9283` | `0.9208` | `0.1117` | `101.59`（同进程 `107.10`） | `3.3197 MB` / `3.1659 MiB` | `47.8116` |
| `smol_truck_35k_float16.zip` | `555,457` | `26.9283` | `0.9208` | `0.1117` | `107.04` | `3.0998 MB` / `2.9562 MiB` | `44.6450` |

---

## 14. 编解码性能

全部 GPU 阶段均在调用前后执行显式 `torch.cuda.synchronize()` 计时；以下列出各子步骤实测时间及内存峰值（单位 ms 与 MB；单张 NVIDIA GeForce RTX 4090）：

### 编码性能（`export_smol_package`，含 `zip_write_ms` 与文件 I/O 标注）

- **`float32` 导出**：`geometry_encode_ms = 555.39 ms`，`hash_and_mlp_export_ms = 7.71 ms`，`context_predict_ms = 308.29 ms`，`feature_encode_ms = 4,597.32 ms`，`scaling_encode_ms = 3,431.55 ms`，纯核心编码合计 `total_core_encode_ms = 8,900.25 ms`（`8.90 s`）；加上 `zip_write_ms = 97.96 ms` 及校验解码参考构造后总耗时 `total_encode_with_io_ms = 10,455.66 ms`（`10.46 s`）。
- **`float16` 导出**：`geometry_encode_ms = 844.79 ms`，`hash_and_mlp_export_ms = 8.52 ms`，`context_predict_ms = 339.92 ms`，`feature_encode_ms = 125,693.16 ms`，`scaling_encode_ms = 3,438.07 ms`，`zip_write_ms = 88.67 ms`，`total_encode_with_io_ms = 132,620.86 ms`。其中本次 FP16 运行期间 `feature_encode_ms` 明显长于 FP32，工程原因尚未单独剖析，但在 `Step 7` 中不影响最终部署解码速度与码流无损性。

### 独立进程冷启动解码性能（`isolated_subprocess_eval`，仅读入 `.zip` 至构建完成推理模型）

| 指标 | FP32 独立进程 | FP16 独立进程 | 口径说明 |
| :--- | :---: | :---: | :--- |
| `zip_read_and_verify_ms` | `16.76` ms | `18.99` ms | 含读取 `.zip` 与全部 SHA-256 校验 |
| `geometry_decode_ms` | `1,537.66` ms | `1,503.24` ms | Canonical Huffman + BFS Octree 解码与反量化 |
| `context_reconstruct_ms` | `398.12` ms | `556.18` ms | 解包 `SMOLBH01`、加载 `MLP_h` 并全量预测分布 |
| `attribute_decode_ms` | `9,192.81` ms | `9,168.44` ms | 双路 CUDA 算术解码与单次 `exp()` 激活 |
| `model_load_ms` | `13.30` ms | `11.16` ms | 加载 5 个渲染 MLP 并装配推理态模型 |
| `total_decode_ms`（含全部文件读取与校验） | `11,282.50` ms（`11.28 s`） | `11,436.74` ms（`11.44 s`） | 核心解码 `11.14 s` / `11.24 s` |
| 解码阶段峰值 CPU RSS | `1,356.77 MB` | `1,393.82 MB` | 通过 `resource.getrusage` 统计 |
| 解码阶段峰值 GPU 显存 | `578.98 MB` | `578.98 MB` | 含 32 视角测试集渲染评测峰值后为 `932.23 MB` |

---

## 15. 与论文原始结果的差距

根据 [step6_1_compression_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step6_1_compression_audit.md) 记录的 Smol-GS-base 原论文附录 Table A11 / A13 / A15 `tandt/truck` 基准值对照如下：

- **原论文 `tandt/truck` 报告指标**（标准评测分辨率下，约 `979 × 546`）：`PSNR = 25.889`，`SSIM = 0.879`，`LPIPS = 0.157`，`Size = 5.369 MB`，编码时间 `1.794 s`，解码时间 `2.752 s`，`Others = 0.012 MB`。
- **本阶段复现结果（`--resolution 2 --eval`，`490 × 273`，FP16 `.zip`）**：`PSNR = 26.928`，`SSIM = 0.921`，`LPIPS = 0.112`，`Size = 3.100 MB`（`2.956 MiB`），解码时间 `11.44 s`。
- **客观差距与原因**：
  1. **实验分辨率不匹配（不可宣称优于论文指标）**：本阶段为了快速闭环验证与对齐 Stage 1–5 既有 20k Checkpoint，全程采用 `--resolution 2` 下采样分辨率（`490 × 273`）；不同图像分辨率与随之变化的高斯密度直接改变了几何占用复杂度与视图误差尺度，因此在同一基准分辨率 `--resolution 1` 完整重跑训练并评测前，**不得宣称已超越或等价达到论文最终复现性能**。
  2. **Binary Hash Grid 编码开销差距**：当前 `hash.smolhash` 采用无损失 1-bit 位打包，占用 `220,960 B`（`0.221 MB`），而论文 `Others` 仅 `0.012 MB`，说明原论文对二值 Hash 表进一步使用了高稀疏度或算术熵编码，此项存在约 `0.21 MB` 的压缩方案差距。
  3. **编解码耗时差距**：当前冷启动解压 `~11.3 s` 显著长于论文报告的 `2.75 s`，主要由于 `decode_attributes` 仍串行对 `4.44M + 1.67M` 元素分 `chunk_size=10000` 循环构建浮点与 16-bit 整数 CDF 并在 Python 层调用 Huffman / 八叉树解码所致。

---

## 16. 所有论文歧义及工程假设

本复现完整冻结并记录以下全部已审查的工程假设，均不隐瞒或混淆为原论文公开细节：

1. **MLP 层数语义**：Table A6 所写 `Layers = 3` 实现为 `3` 层 `nn.Linear`（含 `2` 个隐藏层，ReLU 激活），最后一层仅 `mlp_opacity` 接 `Tanh`、`mlp_color` 接 `Sigmoid`。
2. **坐标缩放与衰减细节**：`_scaling_controller` 统一存储于 log-space 并裁剪至 `[-12.0, 5.0]`，解码端经一次 `exp()` 恢复；对 `_xyz` 采用与主场景尺度解耦或不绑定默认配置，Stage 4/5 分别采用以 `20000` 为零点的局部指数衰减时钟学习率（`0.005 -> 1e-5`，周期 `30,000`）驱动 `hash` 与 `mlp_h`。
3. **24 维 `MLP_h` 输出与步长参数化**：`96 -> 128 -> 128 -> 24` 拆分为 `8 + 8 + 3 + 3 + 1 + 1`，标准差用正值下界截断平滑正化，步长通过 `q_min + q_base * (1 + tanh(adj))` 映射（`q_base_f = 0.5`、`q_base_s = 0.1`、`q_min = 1e-6`），率损失基于互斥区间 `±0.5*Q` 按 `log2` 通道求和并按 `N` 平均。
4. **Binary Hash 边界管理**：采用与 Step 4 `SmolAABB` 解耦的独立 `SmolHashBound`（在 20k 基于 `_xyz` 外扩 `10%` 后永久冻结），前向查询严格传入 `xyz.detach()` 以规避 CUDA Kernel `dy_dx` 未对齐二值权重规范化的梯度误差和显存额外开销。
5. **Stage 5 坐标冻结假设**：在 `30000` 步执行单次确定性 `R=16` 坐标量化与 `"first"` 同体素冲突消解、Morton 升序重排后完全冻结 `_xyz`（`requires_grad = False`、`lr_xyz = 0.0`），不采用 STE 移动体素中心。
6. **MLP 权重序列化精度选择**：默认提供标准 `float32` 与推荐紧凑态 `float16`，且要求编码端先序列化再加载同等精度参数预测 CDF，确保整数 CDF 摘要与符号 `100%` 对齐。

---

## 17. Step 7 RD 实验所需接口和命令

已就绪可直接复用于 Step 7 多码率 RD 实验（扫描 `lambda_q`、分辨率与 `mlp_dtype`）的脚本接口与验收回归命令如下：

1. **全量 11 套单元测试回归命令（Step 6.9 验收运行结果：`Ran 67 tests in 22.893s — OK`，0 失败 0 错误）**：

```bash
CUDA_VISIBLE_DEVICES=3 /home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest \
  tests/test_smol_package_codec.py \
  tests/test_smol_coordinate_compression_training.py \
  tests/test_smol_feature_compression_training.py \
  tests/test_smol_attribute_codec.py \
  tests/test_smol_quantization_and_nll.py \
  tests/test_smol_entropy_model.py \
  tests/test_smol_hash_grid.py \
  tests/test_smol_octree_codec.py \
  tests/test_smol_renderer.py \
  tests/test_smol_stage_scheduler.py \
  tests/test_smol_stage_entry.py -v
```

2. **Stage 4（`20k -> 30k`）与 Stage 5（`30k -> 35k`）参数化训练入口**：
   - Stage 4 训练：`tests/run_step6_7_feature_compression.py`（支持指定 `--ckpt-20k`、`--source-path`、`--out-dir`、`--resolution` 等）；配置类 `SmolStageScheduleConfig(lambda_q=...)` 可直接切换率失真权衡因子 `lambda_q`。
   - Stage 5 训练：`tests/run_step6_8_coordinate_compression.py`（支持 `--ckpt-30k`、`--source-path`、`--out-dir`、`--resolution`、`--target-steps`）。
3. **模型打包与独立子进程 RD 评测标准命令**：

```bash
# 1. 从任意 Stage 5 35k Checkpoint 一键打包并执行端到端 FP32/FP16 与独立进程验收
CUDA_VISIBLE_DEVICES=3 /home/lsh/Documents/miniconda3/envs/HAC++/bin/python tests/run_step6_9_validation.py \
  --ckpt-35k <path/to/stage_ckpt_step35000.pth> \
  --source-path <path/to/scene> \
  --resolution 1 \
  --out-dir <path/to/rd_export_dir>

# 2. 对已有 .zip 包执行纯冷启动独立解压与测试集评测（支持 RD 曲线批量评测）
CUDA_VISIBLE_DEVICES=3 /home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m utils.smol_package_codec eval-zip \
  --zip-path <path/to/model.zip> \
  --source-path <path/to/scene> \
  --resolution 1 --eval \
  --out-json <path/to/rd_eval.json>
```

> 阶段边界声明：至此 Step 6（Smol-GS 第六步压缩架构设计、上下文建模、双域编解码、Stage 4–5 训练与完整模型打包独立解码验收）全部结束，工作流已按指令停止，等待 Step 7 正式 RD 实验指令。
