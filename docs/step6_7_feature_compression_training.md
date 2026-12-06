# Step 6.7：20k–30k Feature Compression Training 实现与验证报告

本文记录 Smol-GS 第四阶段（`global_step` `20000` 至 `30000`）属性压缩训练的工程接入、完整 `10000` 步真实训练结果、周期性硬量化评估、非破坏性真实算术编码码率核对与 30k Checkpoint 验收情况。核心代码修改位于 [smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py)，新增模块与脚本位于 [smol_feature_compression.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_feature_compression.py)、[test_smol_feature_compression_training.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_feature_compression_training.py) 与 [run_step6_7_feature_compression.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/run_step6_7_feature_compression.py)。

## 1. 20k Checkpoint 恢复结果

基于 Step 5 已验收的预压缩检查点 [stage_ckpt_step20000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth) 执行完整恢复（场景为 `/home/lsh/Data/xwj/data/tandt/truck`，`--resolution 2`，219 个训练视角，32 个测试视角，`seed = 0`）：

- 恢复状态包括全部 `N = 563413` 个 Abstract Gaussian 的 `_xyz`、`_feature`、`log` 空间 `_scaling_controller`、`mlp_opacity`、`mlp_color`、`mlp_rotation`、`mlp_scaling`、`mlp_oct`、8 组 Adam 状态（全部组 `step = 20000` 完整保留，无重置）、`global_step = 20000`、动态 AABB、`octree_code` 位置编码配置、相机采样器进度及 CPU/CUDA RNG 状态。
- 挂载新压缩模块前的 32 视角未量化测试集基准评估为 `PSNR = 26.8358`、`SSIM = 0.9212`、`LPIPS = 0.1180`，与 Step 5 原始报告完全吻合。

## 2. 压缩阶段启用状态

在首次进入 `FEATURE_COMPRESSION` 阶段时通过 `ensure_feature_compression_initialized` 挂载 `SmolEntropyContextModel`（`1766272` 潜在 Hash 参数与 `32024` `MLP_h` 参数），并基于当前 `_xyz` 冻结 `hash_bound`（外扩 `10%`，`bound_min = [-209.3665, -70.1125, -225.8696]`，`bound_max = [185.1981, 85.2725, 144.4381]`）。同时以 `add_param_group` 注册新组，原有 8 个参数组 Adam 状态完全不动。

20k–30k 阶段各功能真实开关状态如下：

- **已启用**：连续 `_xyz` 优化、Binary Hash Grid（`xyz.detach()` 输入、前向二值权重 `{-1, +1}`）、`MLP_h` 概率及步长预测、加性均匀噪声 `training_quantization`、对数空间 `_scaling_controller` 单次 `exp()` 激活、与 NLL 共享同一量化代理张量的 `render_smol` 前向、Gaussian NLL 率损失以及真实 Morton `octree_code` 位置编码。
- **已关闭**：Densification、常规 Pruning、Opacity Regularization（`lambda_opacity = 0.0`）、最终体素坐标量化及最终体素冲突去重。

## 3. 学习率策略

全部 10 个优化器参数组同时受管于 `SmolGaussianModel.update_learning_rate(global_step)`：

| 参数组类别 | 调度时钟 | `lr_init` | `lr_final` | `step 20000` 实测 | `step 25000` 实测 | `step 30000` 实测 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `xyz` | 全局 `30000` | `2.0e-4` | `1.0e-5` | `2.7144e-5` | `1.648e-5` | `1.000e-5` |
| `feature` | 全局 `30000` | `7.5e-3` | `7.5e-3` | `7.5000e-3` | `7.500e-3` | `7.500e-3` |
| `scaling_controller` | 全局 `30000` | `1.0e-2` | `2.0e-3` | `3.4200e-3` | `~2.615e-3` | `2.000e-3` |
| `mlp_opacity` | 全局 `30000` | `2.0e-3` | `2.0e-5` | `9.2832e-5` | `~4.31e-5` | `2.000e-5` |
| `mlp_color` | 全局 `30000` | `8.0e-3` | `5.0e-5` | `2.7144e-4` | `~1.16e-4` | `5.000e-5` |
| `mlp_rotation` / `mlp_scaling` / `mlp_oct` | 全局 `30000` | `4e-3` / `4e-3` / `8e-3` | 恒定 | `4e-3` / `4e-3` / `8e-3` | 同左 | 同左 |
| `hash` 与 `mlp_h` | 局部时钟 `max(0, g - 20000)`，周期 `30000` | `5.0e-3` | `1.0e-5` | `5.0000e-3` | `1.7751e-3` | `6.3009e-4` |

工程选择说明：原有 8 个参数组严格延续论文 Eq. 9 全局步调度，不在 20k 重置学习率曲线；而新初始化的 `hash` 与 `mlp_h` 依据 Step 6.2 与 Step 6.4 审定规范启用以 `20000` 为原点的局部时钟从 `0.005` 起跑，防止若直接套用全局 `step = 20000` 导致新模块起步骤降 63 倍至 `7.94e-5` 而无法收敛。

## 4. 完整损失定义

20k–30k 训练损失严格定义为：

$$\mathcal{L}_{\text{total}} = (1 - \lambda_{\text{ssim}})\,\mathcal{L}_1 + \lambda_{\text{ssim}}\,(1 - \mathrm{SSIM}) + \lambda_q \cdot (R_f + R_s)$$

其中 $\lambda_{\text{ssim}} = 0.2$，$\lambda_q = 5 \times 10^{-4}$，$\lambda_{\text{opacity}} = 0$。

工程口径与论文差异说明：主 NLL 率损失 $R_f + R_s$ 使用以 2 为底的 `-log2(p)`，沿特征 8 维与对数尺度 3 维求和后再按活跃高斯总数 $N = 563413$ 平均，单位为 `bits/splat`，而非自然对数 `nats` 或按元素平均；且积分区间采用互斥划分 `±0.5*Q`（而非论文 Eq. 7 重叠区间 `±Q`，后者在 30k 只读对比中为 `14.2653 bits/splat`，相对真值 `23.0199 bits/splat` 比值为 `0.6197`）。在 `bits/splat` 逐高斯求和尺度下，$\lambda_q = 5 \times 10^{-4}$ 在前期对 `rate_loss` 施加约 `0.0401 -> 0.0115` 的适度正则力度，使重建保真与熵模型同步收敛。

## 5. 训练曲线

正式 10000 步训练全程于单张空闲 NVIDIA GeForce RTX 4090 上执行，检查点跨度墙钟总耗时 `766.48 s`（约 `12.8 min`，含周期评测与存盘均摊 `76.65 ms/step`，日志采样单步净耗时均值 `72.62 ms/step`），CUDA 峰值显存 `3774.38 MB`，记录于 [stage4_log.jsonl](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage4_truck_r2/stage4_log.jsonl) 与 [step6_7_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage4_truck_r2/step6_7_summary.json)：

| `global_step` | `recon_loss` | `rate_f` | `rate_s` | `weighted_rate` | `total_loss` | `train_psnr` | `ssim` | `hash_grad_norm` | `mlp_h_grad_norm` | `t (ms)` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `20001` | `0.03669` | `42.687` | `37.431` | `0.04006` | `0.07675` | `27.429` | `0.9237` | `4.949e-5` | `1.011e-2` | `168.2` |
| `20010` | `0.03807` | `28.814` | `16.986` | `0.02290` | `0.06097` | `26.514` | `0.9182` | `6.318e-5` | `8.638e-3` | `76.0` |
| `20100` | `0.04152` | `23.291` | `14.802` | `0.01905` | `0.06057` | `25.247` | `0.9051` | `7.263e-5` | `4.306e-3` | `74.6` |
| `21000` | `0.03051` | `18.873` | `11.772` | `0.01532` | `0.04583` | `28.331` | `0.9355` | `1.225e-4` | `7.866e-3` | `72.2` |
| `22500` | `0.05349` | `17.438` | `11.011` | `0.01422` | `0.06772` | `23.847` | `0.8831` | `1.279e-4` | `6.021e-3` | `73.5` |
| `25000` | `0.03077` | `15.043` | `10.114` | `0.01258` | `0.04335` | `26.932` | `0.9371` | `1.233e-4` | `6.385e-3` | `70.5` |
| `27500` | `0.02591` | `14.520` | `9.676` | `0.01210` | `0.03801` | `30.400` | `0.9414` | `2.034e-4` | `1.977e-2` | `70.4` |
| `29000` | `0.03720` | `14.232` | `9.266` | `0.01175` | `0.04895` | `27.266` | `0.9145` | `8.979e-5` | `4.496e-3` | `73.8` |
| `30000` | `0.02713` | `13.914` | `9.088` | `0.01150` | `0.03864` | `29.719` | `0.9419` | `1.608e-4` | `5.531e-3` | `71.3` |

## 6. 硬量化质量变化

在 32 个真实测试视角上切换至 `mode="eval_hard"` 执行真实硬量化渲染评估，并与未量化前向对照：

| 评估节点 | 评估模式 | PSNR | SSIM | LPIPS | 硬量化总 NLL `bits/splat` | Feature MAE / MaxAbs | Log-Scale MAE / MaxAbs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `20000` 切换前 | 未量化基准 | `26.8358` | `0.9212` | `0.1180` | — | — | — |
| `20000` 初始态 | 硬量化 `eval_hard` | `26.4409` | `0.9121` | `0.1282` | `80.1133` | `0.1250` / `0.2500` | `0.0250` / `0.0500` |
| `22500` | 硬量化 `eval_hard` | `26.8095` | `0.9204` | `0.1141` | `28.4697` | — | — |
| `25000` | 硬量化 `eval_hard` | `26.8989` | `0.9211` | `0.1128` | `25.2260` | `0.2048` / `0.5000` | `0.0495` / `0.1000` |
| `25000` | 未量化参考 | `27.1048` | `0.9255` | `0.1081` | — | — | — |
| `27500` | 硬量化 `eval_hard` | `26.9055` | `0.9215` | `0.1117` | `24.1251` | — | — |
| `30000` | 硬量化 `eval_hard` | `27.0208` | `0.9222` | `0.1108` | `23.0199` | `0.2029` / `0.5000` | `0.0495` / `0.1000` |
| `30000` | 未量化参考 | `27.2160` | `0.9262` | `0.1065` | — | — | — |

关键结论：在 `20k` 初始切入未经训练的步长 `Q_f = 0.5, Q_s = 0.1` 硬量化时，PSNR 瞬时下降 `0.3949 dB`、LPIPS 上升 `0.0102`；联合训练 2500 步后基本追平 20k 未量化基线，到 `30000` 步时硬量化测试质量达到 `PSNR = 27.0208`、`SSIM = 0.9222`、`LPIPS = 0.1108`，全面超越 20k 未量化起点 `0.1850 dB`。

## 7. 实际属性码率变化

在 `20000`、`25000`、`30000` 三个关键检查点上基于 `continuous_xyz_lexsort` 诊断几何顺序执行非破坏性真实算术编解码，验证整数符号 `100%` 无损还原且 16-bit 整数 CDF 摘要全等。该统计仅代表属性流与熵上下文网络字节数，不含最终几何压缩体积，不得视作完整 Smol-GS 模型总大小：

| 指标 | `20000` 初始态 | `25000` 中间态 | `30000` 结束态 |
| :--- | :--- | :--- | :--- |
| Feature NLL 估计总比特 | `24048088` bits | `8503740` bits | `7844512` bits |
| Scaling NLL 估计总比特 | `21088760` bits | `5708936` bits | `5125180` bits |
| NLL 理论总码率 `bits/splat` | `80.1133` | `25.2260` | `23.0199` |
| Feature 真实 `.smolac` 大小 | `2879179 B` | `1065045 B` | `982960 B` |
| Scaling 真实 `.smolac` 大小 | `2319327 B` | `712802 B` | `638111 B` |
| 纯属性真实总字节 / 实际 `bits/splat` | `5198506 B` / `73.8145` | `1777847 B` / `25.2440` | `1621071 B` / `23.0179` |
| 实际比特 / NLL 估计值比值 | `0.9214` | `1.0007` | `0.9999` |
| Hash Grid `SMOLBH01` 真实字节 | `220960 B` | `220960 B` | `220960 B` |
| `MLP_h` FP32 权重 + `codec_meta` | `130568 + 1458 B` | `130568 + 1457 B` | `130568 + 1456 B` |
| 属性 + 上下文网络合计字节 | `5551492 B` | `2130832 B` | `1974055 B` |

从 `20000` 至 `30000`，真实双路算术属性负载由 `5198506 B`（`4.96 MiB`）下降至 `1621071 B`（`1.55 MiB`），压缩降幅达 `68.82%`；在 `25000` 与 `30000` 处实际码流与 NLL 理论估计误差分别仅为 `+0.07%` 与 `-0.01%`。

## 8. 量化步长和概率分布分析

从 `eval_snapshots` 提取 `563413` 个高斯的参数分布演化如下：

1. **`feature_step` 呈现显著空间自适应分化**：`20k` 初始为常数 `0.5`，到 `30k` 分化至 `min = 0.0056`、`p05 = 0.3005`、`median = 1.0000`、`mean = 0.8164`、`std = 0.2764`，高频细节区域步长自适应收敛至小步长以保真，冗余高斯放宽至接近上界 `1.0` 降低码率。
2. **`scaling_step` 多数贴近 `0.2` 上界**：由 `0.1` 演化为 `25k` 时的 `min = 0.0067`、`p05 = 0.1980`、`median = 0.2000`、`mean = 0.1983`，以及 `30k` 时的 `min = 0.0034`、`p05 = 0.1990`、`median = 0.2000`、`mean = 0.1986`。
3. **标准差锐化与尾部触发大幅收敛**：`feature_std` 中位数从 `0.7111` 降至 `0.5947`、`p05` 从 `0.6557` 降至 `0.0601`；`scaling_std` 中位数从 `0.7425` 降至 `0.5457`、`p05` 从 `0.6894` 降至 `0.0142`。高斯似然 `p_min = 1e-6` 下界触发比例，特征分支从初始 `4.1780%` 降至 `30k` 的 `0.0611%`，对数尺度分支从 `33.4678%` 降至 `0.6878%`。

## 9. Gaussian 数量变化

在 `20000` 至 `30000` 全程 `10000` 次迭代中，活跃高斯数量严格保持 `563413` 不变，任何迭代均未触发 Densification 或 Pruning。

## 10. 30k Checkpoint

阶段训练产出的全部可恢复检查点存放于 `/home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage4_truck_r2/checkpoints/`：

- 初始挂载态：[stage_ckpt_step20000_init.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage4_truck_r2/checkpoints/stage_ckpt_step20000_init.pth)
- 中间检查点：[stage_ckpt_step25000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage4_truck_r2/checkpoints/stage_ckpt_step25000.pth)
- 30k 结束态：[stage_ckpt_step30000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage4_truck_r2/checkpoints/stage_ckpt_step30000.pth)

`stage_ckpt_step30000.pth` 完整持久化了全部模型连续参数、5 个解码 MLP、潜在与二值 Hash Grid 状态及冻结 `hash_bound`、`MLP_h` 权重、10 组优化器及 Adam 状态、全局与局部 LR 调度器、相机采样器状态、`SmolFeatureCompressionConfig`（`quant_config` + `entropy_context_config`）、AABB、`quant_generator` 与 `global_step = 30000`。重新创建全新 `SmolStageTrainer` 加载 `stage_ckpt_step30000.pth` 后核验全部张量逐比特全等，且在 `global_step = 30000` 时仍严格拒绝隐式跨入未实施的 Stage 5 坐标压缩。

同时执行全套回归测试确认对 Step 1–6.6 零破坏，全部 62 项单元测试通过：

```bash
CUDA_VISIBLE_DEVICES=3 /home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_feature_compression_training.py tests/test_smol_attribute_codec.py tests/test_smol_quantization_and_nll.py tests/test_smol_entropy_model.py tests/test_smol_hash_grid.py tests/test_smol_octree_codec.py tests/test_smol_renderer.py tests/test_smol_stage_scheduler.py tests/test_smol_stage_entry.py -v
```

测试输出：`Ran 62 tests in 9.691s — OK`。

## 11. 当前质量及码率差距

1. **几何压缩与最终总体积尚未进入 Stage 5**：当前 `1621071 B` 仅包含特征与对数尺度两条属性流（外加未转 FP16 时的 `hash` `220960 B`、`MLP_h` `130568 B`）。最终 Stage 5（`30k–35k`）尚需执行 16-bit 八叉树坐标量化、体素冲突去重（预期从 `563413` 合并少量共体素高斯）、冻结 `_xyz` 下的 5k 步属性微调以及将全部 6 个 MLP 与八叉树几何码流打包为单一 `.zip` 容器。
2. **硬量化与未量化之间仍有约 `0.195 dB` 残留差距**：30k 时 `eval_hard` 为 `27.0208 dB`、未量化前向为 `27.2160 dB`，这体现训练期加性均匀噪声近似与推理端固定整数网格舍入之间的固有间隙，待 Stage 5 固定坐标后的联合属性微调与最终整包测试进一步确认真实渲染指标。
3. **`Q_base_log_s` 上界饱和特征**：`scaling_step` 在 30k 时仍以 `median = 0.2000` 贴近 `2 * Q_base_log_s = 0.2` 上限，说明当前对数尺度可承受更大的量化宽容度；后续在完成复现基线对照后可作为独立消融实验项检查增大 `Q_base_log_s` 是否能进一步压缩 `scales.smolac` 而不损伤画质。
