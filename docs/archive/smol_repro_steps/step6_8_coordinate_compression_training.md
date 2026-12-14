# Step 6.8：Smol-GS 30k–35k Coordinate Compression Training 验证报告

本报告基于 Step 6.7 产出的 30k Checkpoint 与 Step 4 已审计几何编解码模块，记录 Smol-GS Stage 5（30,000–35,000 步 Coordinate Compression Training）在 `tandt/truck`（`--resolution 2 --eval`）上的实现、边界隔离评估、完整 5,000 步微调轨迹、最终真实双域码流导出与独立解码验证结果。

> [!IMPORTANT]
> 本实现严格采用 Step 6.2 审定通过的工程基线：在 `global_step == 30000` 执行单次原子坐标量化、体素冲突去重、Morton 规范升序重排，并将 `_xyz` 冻结在体素中心、设置 `requires_grad=False` 与 `lr=0.0`，不使用 STE 微调坐标。该策略属于明确声明的工程基线假设，不宣称为原论文未公开官方细则。

---

## 1. 30k 模型恢复结果

通过 `tests/run_step6_8_coordinate_compression.py` 从 [stage_ckpt_step30000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage4_truck_r2/checkpoints/stage_ckpt_step30000.pth) 恢复训练器与完整模型状态，加载时验证通过以下一致性检查：

- 训练步数与阶段：`global_step = 30000`，处于 `COORDINATE_COMPRESSION` 入口边界；`geometry_committed = false`、`xyz_frozen = false`。
- 高斯点数与优化器：`num_gaussians = 563,413`，共恢复 `10` 组 Adam 参数组（`xyz`、`feature`、`scaling_controller`、`mlp_opacity`、`mlp_color`、`mlp_rotation`、`mlp_scaling`、`mlp_oct`、`hash`、`mlp_h`），`verify_optimizer_registration()` 通过。
- 压缩上下文与边界：已冻结 Step 4 `SmolAABB` 与独立 `SmolHashBound`（`padding_ratio = 0.1`），`hash` 与 `mlp_h` 的局部调度器步数为 `10,000`（`lr = 0.00062996`），基础参数步数为 `30,000`。
- 30k 原始 Hard Quantization 评估（状态 A，`32` 测试视角，`use_prefilter = true`）：
  - `PSNR = 27.0208 dB`，`SSIM = 0.9222`，`LPIPS = 0.1108`；未量化参考渲染 `PSNR = 27.2160 dB`，`SSIM = 0.9262`，`LPIPS = 0.1065`。
  - 属性 NLL 估码率 `23.0199 bits/splat`，其中 Abstract Feature 占 `13.9232 bits/splat`，Scaling Controller 占 `9.0967 bits/splat`。

---

## 2. 最终坐标量化方案

坐标量化严格复用 Step 4 的 [smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py) 与 [smol_octree_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py)，未重实现任何 Octree 或 Huffman 逻辑：

- 空间边界与复用：`depth = 16`（`R = 16`，每轴 `65,536` 级离散体素），直接使用随 30k Checkpoint 冻结保存的全局 `SmolAABB`，未基于相机视角重新估计：
  - `xyz_min = [-176.485092, -57.163998, -195.007416]`（IEEE-754 hex `2f7c30c3efa764c2e60143c3`）
  - `xyz_max = [152.316895, 72.323723, 113.582558]`（IEEE-754 hex `20511843bfa59042452ae342`）
  - 体素尺寸 `voxel_size = [0.00501712, 0.00197583, 0.00470871]`
- Hash 归一化边界解耦：独立保留 20k 冻结的 `SmolHashBound`，即 `bound_min = [-209.366470, -70.112488, -225.869614]` 与 `bound_max = [185.198120, 85.272499, 144.438126]`，保证 Hash 查询规则在训练和解码端完全一致。
- 量化与体素中心重建误差（`563,413` 个高斯与 `quantize_xyz` -> `dequantize_xyz` 对比）：
  - `coord_l2_mae = 0.001961`
  - `coord_l2_rmse = 0.002067`
  - `coord_l2_max = 0.003577`
- Morton 位序约定：`x_msb_y_mid_z_lsb_per_level`，重建 `xyz` 严格落于各体素几何中心。

---

## 3. 体素去重结果

调用 Step 4 的 [smol_dedup.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_dedup.py) 中 `deduplicate_voxels(..., policy="first")` 在 `30000` 步边界执行确定性同体素去重：

- 去重前高斯数：`num_original = 563,413`
- 唯一占用了体素数：`num_unique = 555,457`
- 移除冲突高斯数：`num_removed = 7,956`
- 冲突比例：`collision_ratio = 0.014121`，即 `1.4121%`
- 冲突消解策略：确定性保留同 Morton Code 下首次出现的高斯索引，不采用属性均值融合或训练态临时随机顺序。

---

## 4. Morton 排序及索引一致性

提交坐标量化与去重时，在 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) 的 `commit_coordinate_quantization()` 原子事务中按 `unique_morton_codes` 升序重排全部逐点状态：

- 规范顺序：`canonical_order = morton_ascending`，唯一索引 `idx` 同时作用于 `_xyz`、`_feature`、`_scaling_controller`。
- 位置编码缓存同步更新：将重建后的 `unique_voxel_indices`、`unique_morton_codes` 与 `morton_to_binary` 写入模型 committed 缓存，后续 30k–35k 训练中 `compute_octree_positional_code()` 直接复用缓存而不反复重算，缓存版本号递增。
- 训练统计缓冲区与 ID 映射同步切片：`max_radii2D`、`xyz_gradient_accum`、`denom`、`visible_mask_count`、`opacity_ema`、`gaussian_ids` 按相同 `idx` 切片迁移，保证点索引一对一对齐，无错位风险。

---

## 5. Optimizer State 迁移

在 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) 的 `_migrate_adam_state_entry(..., mode="gather")` 中完成全量 Adam 状态迁移并调用 `verify_optimizer_registration()` 校验：

- 参数维度收缩与保留：
  - `feature`：参数与 `exp_avg` / `exp_avg_sq` 由 `[563413, 8]` 切片迁移至 `[555457, 8]`，保留 `step = 30000`。
  - `scaling_controller`：参数与 `exp_avg` / `exp_avg_sq` 由 `[563413, 3]` 切片迁移至 `[555457, 3]`，保留 `step = 30000`。
  - `xyz`：参数重整为 `[555457, 3]` 并设为 `requires_grad = false`、学习率 `lr = 0.0`，其原有 Adam state 条目从 `optimizer.state` 清除，避免无效动量残留或越界引用。
- 共享网络参数：5 个解码 MLP（`mlp_opacity`、`mlp_color`、`mlp_rotation`、`mlp_scaling`、`mlp_oct`）保持 `step = 30000`；`hash` 与 `mlp_h` 保持 `step = 10000`；所有参数组保持 `10` 组结构完整。

---

## 6. 坐标冻结或 STE 工程假设

- 几何锁定边界：Stage 5 从第 `30001` 步到第 `35000` 步全过程维持 `geometry_committed = true`、`xyz_frozen = true`、`xyz.requires_grad = false`、`lr_xyz = 0.0`。
- 不使用 STE 微调坐标的原因：单次量化与体素去重后每个唯一体素中心即对应最终 Octree 解码坐标，若通过 STE 移动浮点原始坐标却改变体素归属会破坏 `1:1` 唯一占用前提；因此固定体素中心并微调 `feature`、`scaling_controller`、5 个解码 MLP、`hash` 与 `mlp_h` 以吸收几何离散化误差。
- 硬不变式验证：正式训练中每 `50` 步日志采样及首步均验证 `torch.equal(model._xyz.detach(), committed_xyz_ref)` 为 `true`、`model._xyz.grad is None` 且 `num_gaussians == 555,457` 恒定不变；同时 `densification_enabled = false`、`pruning_enabled = false`、`opacity_reg_enabled = false`。

---

## 7. Hash Context 更新逻辑

Stage 5 期间 Binary Hash Grid 与 `mlp_h` 保持可微更新，使局部空间上下文重新对齐离散体素中心：

- 边界初始化与查询：输入坐标来自已冻结的唯一体素中心 `committed_xyz`（共 `555,457` 点），通过未更新的全局 `SmolHashBound` 归一化。
- 30k 状态 A 到去重后状态 D 的零微调上下文漂移：
  - `hash_feature`：`MAE = 0.001361`，`max_abs = 0.025409`
  - `feature_mean`：`MAE = 0.002397`，`max_abs = 0.087579`
  - `scaling_mean`：`MAE = 0.002874`，`max_abs = 0.075288`
  - `feature_step`：`MAE = 0.000357`，`max_abs = 0.038499`
  - `scaling_step`：`MAE = 0.0000116`，`max_abs = 0.006693`
- 30k Committed 到 35k 训练完成后的上下文演化（局部学习率指数衰减范围 `lr_hash = 0.0006300 -> 0.0002237`，周期 `30,000` 步自 20k 起算）：
  - Binary Hash 权重总数：`1,766,272`；二值符号翻转数：`35,288`；翻转比例：`0.019979`，即 `1.9979%`。
  - 实数影子权重 `L2` 变化量：`71.8393`；`mlp_h` 参数 `L2` 变化量：`5.4948`。
  - 同一体素中心下 `hash_feature` 变化：`MAE = 0.118684`，`max_abs = 2.000000`。

---

## 8. 量化前后质量变化

在真正提交变更前，使用 `evaluate_stage5_boundary_abcd()` 对 30k Checkpoint 执行非破坏性 5 态边界评估（`32` 测试视角，`use_prefilter = true`）：

| 评估状态 | 高斯数 | 合法码流 | PSNR_hard dB | SSIM | LPIPS | 估码率 bits/splat | 说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| A（原始 30k 连续坐标） | `563,413` | 基准 | `27.0208` | `0.9222` | `0.1108` | `23.0199` | 未量化参考 PSNR `27.2160` |
| B1（量化 XYZ、无去重、旧属性） | `563,413` | 否 | `26.9197` | `0.9188` | `0.1140` | `23.0199` | 仅隔离坐标离散化 `-0.1011 dB` |
| B2（量化 XYZ、无去重、重查上下文） | `563,413` | 是 | `26.9173` | `0.9188` | `0.1140` | `23.0203` | 重查 Hash+MLP_h 并重量化 |
| C1（量化+去重、旧属性切片） | `555,457` | 否 | `26.8758` | `0.9176` | `0.1149` | — | 仅隔离去重 `-0.0439 dB` |
| D（合法 Stage 5 起点：量化+去重+重查） | `555,457` | 是 | `26.8732` | `0.9176` | `0.1149` | `23.0357` | 未量化参考 PSNR `27.0694` |

可见进入 Stage 5 时的总质量下降主要来源于体素坐标离散化（`-0.1011 dB`）与冲突去重（`-0.0439 dB`），合共 `-0.1476 dB`；Hash+MLP_h 随体素中心重查询导致的即时偏移对画质影响不足 `0.003 dB`。

---

## 9. 30k–35k 微调曲线

使用 [run_step6_8_coordinate_compression.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/run_step6_8_coordinate_compression.py) 在单张空闲 RTX 4090 GPU 上跑完 `30000 -> 35000` 全量 `5,000` 步（`lambda_ssim = 0.2`，`lambda_q = 0.0005`，`lambda_opacity = 0.0`），总训练耗时 `383.242 s`，平均步时 `76.648 ms/step`，整流程墙钟时间 `427.572 s`，CUDA 峰值显存 `3977.155 MB`。详细日志见 [stage5_log.jsonl](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/stage5_log.jsonl) 与汇总文件 [step6_8_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/step6_8_summary.json)。

### 关键微调节点（训练中单视角日志 + 测试集全视角评估）

| 步数 / 阶段 | PSNR_hard dB | SSIM | LPIPS | 估码率 bits/splat | rate_f / rate_s bits/splat | `lr_hash` & `lr_mlp_h` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `30000` 状态 D 起点 | `26.8732` | `0.9176` | `0.1149` | `23.0357` | `13.9200` / `9.1157` | `0.0006300` |
| `32500` Stage 5 中点 | `26.9499` | `0.9211` | `0.1122` | `22.5891` | `13.7714` / `8.8176` | `0.0003754` |
| `35000` Stage 5 终点 | `26.9283` | `0.9208` | `0.1117` | `22.0291` | `13.4400` / `8.5891` | `0.0002237` |

训练日志关键采样趋势（`total_loss`、`recon_loss` 与批内 `bpp_splat` 随步数演化，`xyz_bit_exact` 全程为 `true`）：

- Step `30001`：`total_loss = 0.04208`，`recon_loss = 0.03055`，`bpp_splat = 23.0636`（`feature = 13.9456`，`scaling = 9.1180`）
- Step `31000`：`total_loss = 0.03921`，`recon_loss = 0.02769`，`bpp_splat = 23.0312`（`feature = 14.0512`，`scaling = 8.9801`）
- Step `32000`：`total_loss = 0.03841`，`recon_loss = 0.02707`，`bpp_splat = 22.6792`（`feature = 13.7892`，`scaling = 8.8900`）
- Step `33000`：`total_loss = 0.04462`，`recon_loss = 0.03341`，`bpp_splat = 22.4353`（`feature = 13.6393`，`scaling = 8.7960`）
- Step `34000`：`total_loss = 0.04616`，`recon_loss = 0.03500`，`bpp_splat = 22.3191`（`feature = 13.6132`，`scaling = 8.7058`）
- Step `35000`：`total_loss = 0.04547`，`recon_loss = 0.03440`，`bpp_splat = 22.1335`（`feature = 13.5263`，`scaling = 8.6072`）

相对 Stage 5 起点 D，5,000 步微调使全测试集硬量化渲染恢复 `+0.0550 dB` PSNR、提升 `+0.0032` SSIM、降低 `-0.0032` LPIPS，同时属性 NLL 估码率显著下降 `1.0066 bits/splat`（降幅 `4.37%`），最终与连续坐标 30k 基准 A 的差距收敛至 `-0.0926 dB`。

---

## 10. 最终真实几何及属性码率

从 `35000` 步正式模型通过 `export_stage5_bitstreams()` 在 [final_bitstreams](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/final_bitstreams) 生成全部真实磁盘文件并完成双路径无损解码校验（`555,457` 个唯一高斯点，`mlp_dtype = float32`）：

| 产物文件 | 真实磁盘字节数 Bytes | 占每高斯真实码率 bits/splat | 备注 |
| :--- | :---: | :---: | :--- |
| [geometry.smolgeo](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/final_bitstreams/geometry.smolgeo) | `1,138,771` | `16.4012` | Octree+Huffman（含 `78 B` 头与 `510 B` 码表；较 FP32 XYZ `6,665,484 B` 压缩约 `5.85x`） |
| [features.smolac](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/final_bitstreams/features.smolac) | `935,869` | `13.4789` | CUDA Arithmetic Coding，符号范围 `[-198, 176]` |
| [scales.smolac](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/final_bitstreams/scales.smolac) | `591,429` | `8.5181` | CUDA Arithmetic Coding，符号范围 `[-178, 909]` |
| 属性小计 `features + scales` | `1,527,298` | `21.9970` | 对 NLL 估码率 `22.0291 bits/splat` 的比值为 `0.99854` |
| [hash.smolhash](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/final_bitstreams/hash.smolhash) | `220,960` | — | `1,766,272` 个二值权重位打包（+ `208 B` 头信息） |
| [mlp_h.pt](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/final_bitstreams/mlp_h.pt) | `130,568` | — | FP32 状态权重 |
| [codec_meta.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/final_bitstreams/codec_meta.json) | `1,450` | — | 编解码器与对称量化裁剪边界元数据 |
| 已编码双域与上下文总计（不含 5 个解码 MLP） | `3,019,047` | — | 约 `2.88 MiB`（另有 5 个解码 MLP 原始 FP32 参数 `344,140 B`，最终打包在下一任务进行） |

真实解码验收结果（同进程校验 + 独立新鲜子进程 `python -m utils.smol_attribute_codec`）：

- 几何坐标 `geometry_xyz_max_abs_diff = 0.0`，八叉树编码 `geometry_octree_code_max_abs_diff = 0.0`
- Feature 与 Scaling Controller：`feature_symbols_exact_match = true`、`scaling_symbols_exact_match = true`、`feature_int_cdf_exact_match = true`、`scaling_int_cdf_exact_match = true`
- 反量化浮点还原精度：`quantized_feature_max_abs_diff = 0.0`、`effective_scaling_max_abs_diff = 0.0`；独立子进程返回码 `0` 且各项 `max_abs_diff = 0.0`

---

## 11. 35k Checkpoint

训练共保存并验证 `3` 个 Checkpoint 文件：

- [stage_ckpt_step30000_committed.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/checkpoints/stage_ckpt_step30000_committed.pth)（`160,448,866 B`）
- [stage_ckpt_step32500.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/checkpoints/stage_ckpt_step32500.pth)（`160,446,738 B`）
- [stage_ckpt_step35000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/checkpoints/stage_ckpt_step35000.pth)（`160,446,738 B`）

将 [stage_ckpt_step35000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage5_truck_r2/checkpoints/stage_ckpt_step35000.pth) 重新载入全新的 `SmolStageTrainer` 实例，验证通过：

- `loaded_global_step = 35000`，`schedule_current_stage = COMPLETED`
- `geometry_committed = true`，`xyz_frozen = true`，`xyz_requires_grad = false`
- `xyz_bit_exact = true`，`morton_bit_exact = true`
- 重新评估 Hard Quantized PSNR 与 NLL 估码率差值：`hard_psnr_abs_diff = 0.0`，`rate_abs_diff = 0.0`

---

## 12. 当前复现差异

1. **坐标更新策略工程假设**：论文未明确公开 30k–35k 阶段是否允许通过 STE 继续迁移离散格点及冲突合并机制；本阶段遵循 Step 6.2 §9.3 审定基线，在 `30000` 步执行单次确定性坐标量化、`"first"` 去重与 Morton 排序后彻底冻结 `_xyz`，后续阶段仅优化属性、解码网络与空间熵上下文。
2. **数据与分辨率设置**：当前全量训练与评估基于 `tandt/truck` 的 `--resolution 2 --eval` 划分（`219` 训练视角、`32` 测试视角），未在该步骤包含完整 `.zip` 模型打包归档或其它全场景多分辨率均值基准；完整 `.zip` 封装与端到端解压推理留待下一步最终打包验收任务完成。
3. **回归测试覆盖**：全量 10 套单元测试（`test_smol_coordinate_compression_training`、`test_smol_feature_compression_training`、`test_smol_attribute_codec`、`test_smol_quantization_and_nll`、`test_smol_entropy_model`、`test_smol_hash_grid`、`test_smol_octree_codec`、`test_smol_renderer`、`test_smol_stage_scheduler`、`test_smol_stage_entry`）全部通过，共 `Ran 64 tests in 13.488s — OK`。
