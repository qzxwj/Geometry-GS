# Step 5.7：Smol-GS Stage-wise Training Scheduler 实现与验证报告

> 后续设计补充：[Step 6.2](step6_2_compression_design.md) 已确定新加入的 Hash/MLP_h 使用从 20k 起算的局部 30k 学习率周期，Stage 5 的 xyz 量化去重后冻结。这两项尚待实现；本文关于现有 8 组全局调度及 Stage 1–3 验证的结论保持有效。压缩钩子当前仅预留接口，训练器还需接入量化前向和率损失调用。

## 1. 五阶段训练定义

在 [utils/smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L30-L122) 中定义了 `SmolTrainingStage` 枚举与 `SmolStageScheduleConfig` 配置类，严格采用统一 `global_step`（已完成的优化迭代次数）左闭右开 `[start, end)` 区间语义映射下一次待执行迭代 `step_idx = global_step` 所属阶段：

| 阶段 ID | 枚举名称 | 默认 `global_step` 区间 | 对应 1-based 迭代范围 | 当前 Step 5.7 状态 |
| --- | --- | --- | --- | --- |
| 1 | `WARMUP` | `[0, 500)` | 1 – 500 | 完整实现与启用 |
| 2 | `DENSIFICATION` | `[500, 15000)` | 501 – 15,000 | 完整实现与启用 |
| 3 | `COMPACTION` | `[15000, 20000)` | 15,001 – 20,000 | 完整实现与启用 |
| 4 | `FEATURE_COMPRESSION` | `[20000, 30000)` | 20,001 – 30,000 | 预留接口，无真实压缩钩子时显式阻断 |
| 5 | `COORDINATE_COMPRESSION` | `[30000, 35000)` | 30,001 – 35,000 | 预留接口，无真实压缩钩子时显式阻断 |
| — | `COMPLETED` | `[35000, +∞)` | 已完成 | 停止继续调度并抛出 `RuntimeError` |

边界校验严格满足 `0 < warmup_end < densification_end < compaction_end < feature_compression_end < coordinate_compression_end`，不会将前一阶段末尾（例如 `499`、`14999`、`19999`）误判为下一阶段。

## 2. 训练功能启停表

`SmolStageScheduler.get_stage_info(global_step)`（[utils/smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L220-L363)）返回不可变决策快照 `SmolStageDecision`，各阶段功能开关严格对齐论文 Section 3.6 与 Figure 5：

| 阶段 | 图像重建损失 | 真实 Morton PE | `retain_grad` & 梯度统计 | 透明度 & 可见性统计 | Densification | Pruning | Opacity Reg ($\lambda_o$) | Feature / Coordinate Comp ($\lambda_q$) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `WARMUP` | 开启 | 开启 | 关闭 | 关闭 | 关闭 | 关闭 | 关闭 / `0.0` | 关闭 / `0.0` |
| `DENSIFICATION` | 开启 | 开启 | 开启 | 开启 | 开启 | 开启 | 关闭 / `0.0` | 关闭 / `0.0` |
| `COMPACTION` | 开启 | 开启 | 关闭 | 开启 | 关闭 | 开启 | 开启 / `3e-7` | 关闭 / `0.0` |
| `FEATURE_COMPRESSION` | 开启 | 开启 | 关闭 | 关闭 | 关闭 | 关闭 | 关闭 / `0.0` | Feature 开启 / `5e-4` |
| `COORDINATE_COMPRESSION` | 开启 | 开启 | 关闭 | 关闭 | 关闭 | 关闭 | 关闭 / `0.0` | Coordinate 开启 / `5e-4` |

在 `SmolStageTrainer`（[utils/smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L579-L653)）初始化时默认强制校验 `require_octree_pe=True`，确保 Warm-up 即使用真实八叉树位置编码而非零占位符。每次真实训练迭代均记录包含 `global_step`、`current_stage`、`num_gaussians`、5 项功能开关实际生效状态、实际 `lambda_opacity` 与 `lambda_q`、8 组学习率、`stat_window` 以及 `adc_event` 的结构化日志。

## 3. 完整训练迭代顺序

`SmolStageTrainer.run_single_iteration()`（[utils/smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L654-L873)）严格按如下安全顺序 `A → L` 执行每步迭代，彻底杜绝旧计算图仍持有旧 `nn.Parameter` 时被替换的问题：
- **A**：调用 `scheduler.validate_step_runnable(step_idx)` 解析当前阶段并在首次跨阶段时执行一次窗口衔接处理。
- **B**：调用 `model.update_learning_rate(step_idx)` 更新全部 8 个优化器参数组的学习率。
- **C**：通过可序列化的 `SmolCameraSampler.next_index()` 抽取本步训练相机。
- **D**：调用 `render_smol(...)` 执行前向渲染；仅当 `decision.retain_grad` 为真时保留 `viewspace_points` 梯度，仅当开启透明度正则化且为 `octree_code` 模式时置 `return_octree_code=True` 复用编码。
- **E**：按阶段决定启用纯重建损失或叠加全量透明度正则化。
- **F**：执行 `total_loss.backward()`。
- **G**：在 `decision.collect_grad` 或 `decision.collect_opacity` 为真时调用 `model.update_gaussian_statistics(...)` 累加真实梯度与可见性/透明度统计。
- **H**：调用 `model.optimizer.step()`。
- **I**：调用 `model.optimizer.zero_grad(set_to_none=True)`，提取标量日志并显式释放 `loss_dict` 与 `render_pkg` 计算图引用。
- **J**：令 `completed_step = step_idx + 1`，评估并按需执行增密/剪枝事件与统计窗口重置。
- **K**：读取同步更新后的 `model.geometry_cache_version`（紧跟在 `append_gaussians` / `prune_gaussians` 原子刷新 AABB 之后）。
- **L**：推进 `self.global_step = completed_step` 并写入包含完整开关、学习率、窗口与事件明细的日志条目。

## 4. Loss 调度

- **Warm-up 与 Densification**：调用 `compute_smol_training_loss` 时设 `enable_opacity_reg=False`，优化目标为 $(1 - \lambda_{\text{ssim}})\,\mathcal{L}_1 + \lambda_{\text{ssim}}\,(1 - \mathrm{SSIM})$，默认 $\lambda_{\text{ssim}} = 0.2$。
- **Compaction**：设 `enable_opacity_reg=True` 与 $\lambda_o = 3 \times 10^{-7}$，通过全量 $N$ 点补算与切片编码复用优化 $\mathcal{L}_{\text{recon}} + \lambda_o \sum_{i=1}^{N} |\mathrm{MLP}_o(\mathbf{f}_i^*)|$。
- **第 4 / 5 阶段保护**：无真实 `SmolCompressionHooks` 时 `validate_step_runnable` 与 `validate_runnable_range` 直接抛出 `NotImplementedError`，绝不使用空 NLL Tensor 或恒零伪损失冒充正式实现。

## 5. Learning Rate 调度

经核查 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L470-L515) 与 [general_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/general_utils.py#L47-L62)，所有 8 个 Table A5 参数组均通过 `get_expon_lr_func(..., max_steps=30_000)` 实现 Equation (9) 连续对数线性衰减：
$$t = \operatorname{clip}\left(\frac{\text{global\_step}}{30000},\, 0,\, 1\right), \qquad \operatorname{lr} = \exp\Big((1 - t)\ln(\operatorname{lr}_{\text{init}}) + t \ln(\operatorname{lr}_{\text{end}})\Big)$$
关键保证如下：前 20,000 步 Stage 1–3 训练仍采用 `max_steps = 30,000` 衰减周期而不按当前阶段或 20k 单独重置；每次 `append_gaussians` / `prune_gaussians` 仅更新参数张量与 Adam 动量而保留调度器与 `param_group`；Checkpoint 恢复时以 `training_args=None` 从 `lr_configs` 原样恢复 `max_steps = 30,000` 并按 `restored_iter` 无缝延续学习率。

## 6. ADC 事件调度

在 `SmolStageScheduler.evaluate_adc_events`（[utils/smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L414-L478)）中严格区分训练迭代、统计累计、阶段切换与结构变更事件：
- **Warm-up**：不累计任何 ADC 窗口统计，不触发增密与剪枝。
- **进入 Densification 边界**：首次进入 `DENSIFICATION` 时重置全部窗口统计以丢弃任何陈旧累积；每 `densify_interval` / `prune_interval` 步（默认 `100`）若两者同时命中，统一调用 `densify_and_prune_gaussians` 按 Step 5.6 约定顺序在同一变更前状态排除被剪枝父节点并先剪后增，随后重置梯度、透明度与窗口可见性累计并更新 `last_densify_completed_step` / `last_prune_completed_step`。
- **进入 Compaction 边界**：首次进入 `COMPACTION` 时仅清零梯度累计器，保留跨阶段累积的 `opacity_accum/count` 与持久生命周期可见性统计，随后仅执行周期性剪枝并永久停止增密。
- **防重复触发**：由于条件同时校验 `completed_step > last_densify_completed_step` 与 `completed_step > last_prune_completed_step`，从阶段或事件边界保存并恢复 Checkpoint 时不会重放已执行事件。

## 7. 阶段边界测试

在 [tests/test_smol_stage_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_stage_scheduler.py) 中验证了全部 4 项单元测试（全部通过）：
- 检查 `global_step` ∈ `{0, 1, 499, 500, 501, 14999, 15000, 15001, 19999, 20000, 29999, 30000, 34999, 35000}` 的阶段归属、区间端点、全部开关与权重。
- 验证 Warm-up 零触发、Densification 边界 `599/14999` 双触发、Compaction `15099` 仅剪枝且 `last_*_completed_step` 防重放保护。
- 验证 `validate_runnable_range(0, 20000)` 通过，而 `validate_runnable_range(0, 20001)`、第 4/5 阶段步进及 `SmolCompressionHooks` 默认方法均严格抛出 `NotImplementedError`。
- 在真实 `SmolGaussianModel` 上核对全部 8 个参数组在各阶段边界、20k 时点、`append_gaussians` 与 `restore` 后的 Eq. (9) 数值严格吻合 `30,000` 衰减曲线。

## 8. 缩短版集成测试

在 [tests/test_smol_stage_training_integration.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_stage_training_integration.py) 中使用**仅供测试验证的缩短阶段配置**（`Warm-up [0, 10)`、`Densification [10, 50)`、`Compaction [50, 80)`，间隔 `10` 步，`octree` 编码、`dynamic` AABB）完成了从 0 到 80 步的完整闭环验证（非论文正式实验配置）：
- `[0, 10)` Warm-up 阶段 Gaussian 数量保持 `24` 不变、无 ADC 事件、无透明度正则项、`octree_code` 真实生效。
- `[10, 50)` Densification 阶段在完成步 `20, 30, 40, 50` 真实执行 4 次增密与剪枝，Gaussian 数量动态增长并同步刷新全局 AABB 与 Morton 缓存版本号，`opacity_reg_enabled=False`。
- `[50, 80)` Compaction 阶段彻底停止增密，在完成步 `60, 70, 80` 执行 3 次纯剪枝，同时激活 $\lambda_o = 3 \times 10^{-7}$ 产生正值 `opacity_loss`；学习率跨越 10 与 50 边界连续单调下降且始终基于 30k 衰减周期。

## 9. Checkpoint 跨阶段恢复测试

在 `test_cross_stage_and_mid_window_checkpoint_resume_parity` 中对比了连续运行 `0 → 80` 与在阶段边界（`global_step = 10, 50`）及统计窗口中途（`global_step = 25, 65`）冷启动加载恢复并延续训练至 `80` 步的轨迹：
- 在 4 个恢复点校验 `global_step`、`scheduler_state`（含 `entered_stages`、`stage_transitions`、`last_*_completed_step`、`window_start_step`）、`camera_sampler_state`（顺序、游标、epoch、RNG）、`gaussian_id`、参数张量、全部 9 个 ADC Buffer、Adam `exp_avg`/`exp_avg_sq`/`step` 及 `densify_generator` 状态均逐比特一致。
- 全程 80 步的相机序列、阶段切换记录、ADC 事件触发时刻（4 次增密 / 7 次剪枝）与 8 组学习率曲线与连续运行基线完全一致，阶段边界未发生任何重复增密或剪枝。
- 实测同时确认：`diff-gaussian-rasterization` 的 CUDA backward 核函数在向 `viewspace_points.grad` 累加像素梯度时使用非确定性 `atomicAdd`，因此在阈值附近的边界点会导致多轮增密后点云数量在两个同构 CUDA 运行间出现 1%–5% 的微小浮点顺序漂移；恢复后模型 `validate_dynamic_state(check_optimizer=True)` 均严格通过，损失全程有限收敛。

全量回归测试覆盖全部 14 个 Smol-GS 模块共计 **83 项单元测试**（`Ran 83 tests in 29.162s — OK`），全部通过，无跳过或失败。经 `git status -sb` 与 `git diff --stat` 确认未修改 `scene/smol_gaussian_model.py`、`train.py`、`arguments/__init__.py` 或任何受保护目录。

## 10. 后续压缩阶段接口

`SmolCompressionHooks`（[utils/smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L151-L198)）为第六步预留了清晰的阶段扩展契约：
- **Stage 4（`FEATURE_COMPRESSION`, `20000–30000`）**：子类化实现 `supports_feature_compression() -> True` 与 `compute_feature_rate_loss(...)`，对接可微特征量化、熵估计与 $\lambda_q \mathcal{L}_{\mathrm{NLL}}$。
- **Stage 5（`COORDINATE_COMPRESSION`, `30000–35000`）**：子类化实现 `supports_coordinate_compression() -> True`、`prepare_coordinate_compression(...)` 与 `compute_coordinate_rate_loss(...)`，在第六步直接集成 Step 4 已实现的 [smol_dedup.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_dedup.py) 与 [smol_octree_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py)，无需重复实现八叉树编解码器。
