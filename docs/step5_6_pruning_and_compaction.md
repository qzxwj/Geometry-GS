# Step 5.6：Smol-GS Pruning 与 Opacity Regularization 实现与验证报告

## 1. 剪枝判定规则

在 [utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L437-L578) 中通过 `SmolPruningConfig`、`select_pruning_candidates` 与 `prune_gaussians_by_criteria` 实现了基于平均预测透明度与持续不可见的双条件逻辑 OR 剪枝机制：

- **平均透明度剪枝条件**：
  - 默认阈值 `opacity_threshold = 0.005`，最小有效观察次数 `min_opacity_observations = 5`，最小年龄 `min_age_for_opacity_pruning = 0`。
  - 调用 `SmolGaussianModel.compute_average_opacity(min_opacity_observations)`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L968-L988)），以每次前向光栅化真实观察（`radii > 0`）累计的 `Abs(Tanh)` 预测透明度 `opacity_accum / opacity_count` 为准，严格满足分母与有效观察范围一致。
  - 仅在 `valid_mask & (observation_steps >= min_age_for_opacity_pruning) & (average_opacity < 0.005)` 时判为低透明度候选；边界 `average_opacity == 0.005` 保留，零有效观察样本（`opacity_count == 0`, `average_opacity = NaN`）的 `valid_mask` 为 `False`，绝不视为零透明度，也不读取已删除的静态透明度或 Anchor-Offset 负掩码。
- **双条件逻辑 OR 合并与统计**：
  - `prune_mask = low_opacity_mask | consistently_invisible_mask`，`keep_mask = ~prune_mask`。
  - 通过互斥掩码单独统计 `low_opacity_only_count`（仅低透明度）、`invisible_only_count`（仅持续不可见）、`both_conditions_count`（同时满足两者）与 `unique_prune_count`（去重后总删除数量），同一 Gaussian 只删除一次。
- **增密与剪枝同步触发执行顺序（工程约定）**：
  - 在 `densify_and_prune_gaussians`（[utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L582-L715)）中：首先基于变更前的同一份 `[0..N-1]` 状态同时计算 `prune_mask` 与原始梯度候选掩码；将 `prune_mask` 作为 `exclude_mask` 传入 `select_densification_parents`，防止已判废点繁殖子节点，并记录重叠排除计数 `overlap_excluded_count`；在变更前完成保留父节点的属性解码与子中心采样；随后先执行 `model.prune_gaussians(...)`，再执行 `model.append_gaussians(...)`，确保新生子 Gaussian 获得清零的 ADC 统计并免受当步剪枝波及。

## 2. 持续不可见实现

- **可见性统计语义**：`SmolGaussianModel.update_gaussian_statistics` 以光栅化器返回的 `radii > 0`（经 `rendered_to_abstract_idx` 映射回全局抽象索引）作为真实可见事件（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L755-L925)）。每次全局统计步中，所有既有 Gaussian 的 `observation_steps += 1`；不可见 Gaussian 的 `consecutive_invisible_steps += 1`，可见 Gaussian 的 `consecutive_invisible_steps` 清零并更新 `last_visible_iter`。
- **判断窗口与保护策略**：
  - 工程辅助函数 `resolve_invisible_steps_threshold(num_train_cameras, epoch_factor=2, min_steps=500)`（[utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L422-L434)）将阈值设为 $\max(2 N_{\text{cam}}, 500)$；在 `tandt/truck`（$N_{\text{cam}} = 219$）上解析值为 `500` 步。
  - 判定式为 `(observation_steps >= invisible_steps_threshold) & (consecutive_invisible_steps >= invisible_steps_threshold)`。由于新生 Gaussian 从 `observation_steps = 0`、`consecutive_invisible_steps = 0` 起步，不仅单次不可见不会触发删除，新生节点在至少经历 `invisible_steps_threshold` 步前也完全受保护。
- **动态参数同步与保护边界**：剪枝调用 Step 5.3 的 `model.prune_gaussians(...)` 同步裁剪 `_xyz`、`_feature`、`_scaling_controller`、Adam 状态（`exp_avg`、`exp_avg_sq`、`step`）、全部 9 个逐 Gaussian ADC Buffer 与 `gaussian_id`，并刷新 `dynamic` 模式下的 AABB 缓存，共享的 5 个 MLP 参数及优化器状态保持不动；剪枝后仅重置窗口化 `opacity_accum/count` 与 `visibility_count`，保留 `observation_steps`、`consecutive_invisible_steps` 与 `created_iter` 的生命周期连续性。

## 3. 透明度正则化数学定义

依据 Smol-GS v3 Section 3.5 及 Equation (8)，在 [utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L718-L951) 实现 `SmolOpacityRegularizationConfig`、`compute_opacity_regularization_from_tensor` 与 `compute_opacity_regularization`：
$$\mathcal{L}_o = \sum_{i=1}^{N} \left|\mathrm{MLP}_o(\mathbf{f}_i^*)\right|, \qquad \lambda_o \mathcal{L}_o = 3 \times 10^{-7} \cdot \mathcal{L}_o$$

关键实现约束如下：
- **严格求和规约**：使用 `.sum()` 而非 `.mean()`，且系数 $\lambda_o = 3\times 10^{-7}$ 在外部仅乘一次。
- **全量 $N$ 点与可微梯度传播**：不采用 `detach()` 或历史平均透明度替代。当 `use_prefilter=True` 导致 `render_pkg["opacity"]` 仅覆盖可见子集 `active_mask`（$M < N$）时，默认 `mode="full"` 先复用 `render_pkg["opacity"]` 上的可微求和，再通过 `_eval_opacity_sum_chunked` 对不可见集合 `~active_mask` 的真实叶参数 `model._xyz[unseen_mask]` 与 `model._feature[unseen_mask]` 计算视线信息、切片全局八叉树位置编码并经过 `mlp_oct` 与 `mlp_opacity` 补算求和，完全跳过 `mlp_color`、`mlp_rotation`、`mlp_scaling` 及光栅化器。
- **Morton 编码复用与分批优化**：在 [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L180-L426) 的 `decode_abstract_gaussians` 与 `render_smol` 中新增默认关闭的 `return_octree_code: bool = False` 参数，开启后 `compute_opacity_regularization` 可直接复用该步全局 `[N, 3R]` 八叉树编码而无需二次编码计算。`_eval_opacity_sum_chunked` 支持可配置 `chunk_size`（默认 `262,144`）与 `use_checkpoint`（`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`）。若用户显式选择非论文近似 `mode="visible_only"`，将触发 `[NON_PAPER_APPROXIMATION]` 警告。

## 4. 损失函数组合

经核查 [utils/loss_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/loss_utils.py#L33-L64)，仓库现有 `ssim(img1, img2)` 返回原始结构相似性相似度而非损失值，故 $\mathcal{L}_{\text{SSIM}} = 1 - \mathrm{SSIM}$。`compute_smol_training_loss`（[utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L969-L1020)）实现如下组合：
- 关闭透明度正则化（`enable_opacity_reg=False`）时：
  $$\mathcal{L} = (1 - \lambda_{\text{ssim}})\,\mathcal{L}_1 + \lambda_{\text{ssim}}\,(1 - \mathrm{SSIM}), \qquad \lambda_{\text{ssim}} = 0.2$$
  此时返回 `opacity_loss=None` 与 `weighted_opacity_loss=None`，明确不参与反向传播。
- 开启透明度正则化（`enable_opacity_reg=True`）时：
  $$\mathcal{L} = (1 - \lambda_{\text{ssim}})\,\mathcal{L}_1 + \lambda_{\text{ssim}}\,(1 - \mathrm{SSIM}) + \lambda_o \mathcal{L}_o$$
  当前阶段不包含 $\mathcal{L}_{\text{NLL}}$。

## 5. 索引及 Optimizer State 测试

在 [tests/test_smol_pruning.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_pruning.py) 中验证了全部剪枝核心场景，4 项单元测试全部通过：
1. **4-Gaussian 对照及动态状态测试**（`test_four_gaussian_reference_pruning_state_and_post_train`）：验证 A（平均透明度 `0.003`）因低透明度删除、B（`0.008`）保留、C（`0.02` 但连续不可见 `500` 步）因持续不可见删除、D（未观测且年龄 `10`）保留；验证 `kept_gaussian_ids=[1, 3]`、`removed_gaussian_ids=[0, 2]`、保留点 `_xyz`/`_feature`/`_scaling_controller` 及 Adam `exp_avg`/`exp_avg_sq`/`step` 逐比特保持、5 个 MLP 参数不变、AABB 收缩后 Morton 编码同步更新，以及剪枝后继续前向与优化。
2. **精确阈值边界、重叠条件与 No-op 测试**（`test_exact_threshold_overlap_and_noop_cases`）：验证 `average_opacity == 0.005` 保留、同时满足双条件仅在 `both_conditions_count` 统计并单次删除、无候选时安全 No-op。
3. **全删保底与严格拒绝测试**（`test_all_pruned_fallback_and_strict_rejection`）：验证 `allow_empty_fallback=False` 抛出 `ValueError` 且原子回滚、`allow_empty_fallback=True` 触发告警并按最高平均透明度保底保留 1 个节点。
4. **新点保护与增密-剪枝重叠联合测试**（`test_new_gaussian_protection_and_combined_densify_prune_overlap`）：验证同时满足高梯度与低透明度的节点被排除出父节点并直接删除，健康高梯度父节点生成子点且子点受保护不被同轮误删。

## 6. 正则化梯度测试

在 [tests/test_smol_opacity_regularization.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_opacity_regularization.py) 中完成 Tests A–E（5 项单元测试全部通过）：
- **Test A & B（数值与 Sum/Mean 差异）**：`[0.1, 0.2, 0.3]` 精确得 `opacity_loss = 0.6`、`weighted = 1.8e-7`，验证损失组合公式与 $\lambda_o$ 单次乘法；将 10 个 Gaussian 复制为 40 个后 `opacity_loss` 精确放大 `4.00000x`，确认规约方式为求和而非均值。
- **Test C（梯度传播路径）**：`octree_code` 模式下仅反传 `weighted_opacity_loss`，确认 `_feature`、`_xyz`、`mlp_opacity` 与 `mlp_oct` 均获得有限非零梯度，而 `_scaling_controller`、`mlp_color`、`mlp_rotation`、`mlp_scaling` 梯度为 `None`。
- **Test D（视锥外补算与全量等价性）**：在 4 个视锥内 + 4 个视锥后场景中，对比 `use_prefilter=True`（复用 4 点 + 补算 4 点）与全量参考 `use_prefilter=False`（渲染 8 点），总损失及全部 `N=8` 个节点的 `_xyz.grad`、`_feature.grad`、`mlp_opacity`、`mlp_oct` 梯度在 `1e-5` 容差内严格一致；`mode="visible_only"` 触发 `[NON_PAPER_APPROXIMATION]` 告警且数值严格偏小。
- **Test E（分批与重计算一致性）**：在 `N=20,000` CUDA Gaussian 上对比不分批（`chunk_size=None`）、分批（`chunk_size=4096`）与分批重计算（`chunk_size=4096, use_checkpoint=True`），损失与全量梯度均满足数值一致且显存峰值未超过全量基线。

合并回归测试 `test_smol_pruning.py` 等全部 12 个模块共计 **77 项单元测试**（`Ran 77 tests in 15.820s — OK`）全部通过。

## 7. 三组紧凑化诊断实验

在 `/home/lsh/Data/xwj/data/tandt/truck`（`--eval --resolution 2`，219 训练视角 / 32 测试视角，`octree` 编码，`dynamic` AABB，`use_prefilter=True`）上先训练 700 步（500 步 Warm-up + 第 599/699 步两次增密）得到共享基准 Checkpoint [base_ckpt_step700.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step5_6_verify/base_ckpt_step700.pth)，随后在完全一致的相机序列、学习率进度与随机种子下各自延续训练 600 步（`[700, 1300)`，每 100 步于 `799..1299` 执行剪枝判定）。全部结果记录于 [step5_6_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step5_6_verify/step5_6_summary.json)。

### 7.1 总体定量对比表

| 指标 | Base Checkpoint (Step 700) | 实验 A：基线延续 | 实验 B：仅剪枝 | 实验 C：剪枝 + $\mathcal{L}_o$ ($\lambda_o=3\times 10^{-7}$) |
| --- | ---: | ---: | ---: | ---: |
| 终止 Gaussian 数量 | 179,436 | 179,436 | 175,950 | 166,085 |
| 累计剪枝数量（占比） | — | 0 (0.00%) | 3,486 (-1.94%) | 13,351 (-7.44%) |
| 末 50 步 Recon Loss | — | 0.07156 | 0.07134 | 0.07349 |
| 首 50 / 末 50 原始 $\mathcal{L}_o$ | — | — | — | 31,474.21 → 20,245.86 |
| 首 50 / 末 50 加权 $\lambda_o \mathcal{L}_o$ | — | — | — | 0.00944 → 0.00607 |
| 全量 32 视角 PSNR (dB) | 19.623 | 22.784 | 22.773 (-0.011) | 22.640 (-0.144) |
| 全量 32 视角 SSIM | 0.7448 | 0.8416 | 0.8416 | 0.8354 |
| 全量 32 视角 LPIPS (VGG) | 0.3152 | 0.2215 | 0.2215 | 0.2324 |
| 均值 / P50 预测透明度（视角 0） | 0.2552 / 0.2193 | 0.2304 / 0.1671 | 0.2337 / 0.1722 | 0.1137 / 0.0614 |
| `< 0.005` 透明点占比 | 2.36% | 4.46% | 3.23% | 11.22% |
| GPU 峰值显存 (MB) | — | 1330.84 | 1358.75 | 1427.33 (+96.49 MB) |
| 单步平均耗时 (ms/iter) | — | 83.15 | 82.80 | 101.23 (+18.08 ms) |

### 7.2 透明度直方图（10 区间 `[0.0, 1.0]`，于 `test_cams[0]` 全量评估）

| 透明度区间 | Base (179,436) | 实验 A (179,436) | 实验 B (175,950) | 实验 C (166,085) |
| --- | ---: | ---: | ---: | ---: |
| `[0.0, 0.1)` | 42,668 | 62,377 | 59,396 | 104,790 |
| `[0.1, 0.2)` | 39,654 | 38,187 | 37,805 | 30,666 |
| `[0.2, 0.3)` | 35,257 | 26,019 | 26,220 | 14,036 |
| `[0.3, 0.4)` | 24,392 | 18,067 | 17,941 | 7,692 |
| `[0.4, 0.5)` | 16,159 | 12,474 | 12,575 | 4,103 |
| `[0.5, 0.6)` | 10,387 | 8,753 | 8,737 | 2,312 |
| `[0.6, 0.7)` | 5,748 | 5,903 | 5,877 | 1,263 |
| `[0.7, 0.8)` | 3,248 | 3,807 | 3,673 | 773 |
| `[0.8, 0.9)` | 1,587 | 2,616 | 2,543 | 368 |
| `[0.9, 1.0]` | 336 | 1,233 | 1,183 | 82 |

### 7.3 逐次剪枝明细与崩溃诊断

在实验 B 与实验 C 的 6 次剪枝节点（Step `799, 899, 999, 1099, 1199, 1299`）中：
- **实验 B 逐次删除量**：`3 → 1,412 → 670 → 692 → 587 → 122`（总计 `3,486`，全部来自 `low_opacity_only`）。
- **实验 C 逐次删除量**：`15 → 5,399 → 2,678 → 2,621 → 1,924 → 714`（总计 `13,351`，全部来自 `low_opacity_only`，剪枝数量约为实验 B 的 `3.83` 倍）。
- **崩溃检查**：实验 C 未出现透明度全部塌缩至零或场景消失现象（均值透明度保持在 `0.1137`，`P90 = 0.2998`，`max = 0.9903`，且相比 Base 仍提升 `+3.016 dB`，相比无正则基线 A 仅差 `-0.144 dB`），证明 $\lambda_o = 3 \times 10^{-7}$ 与全量求和在本架构下的梯度尺度合理且安全。

## 8. 当前存在的数值及性能问题

1. **全量 $\mathcal{L}_o$ 的计算开销与显存增幅**：实验 C 需要对视锥外剩余 `unseen_mask` 节点额外执行可微视线计算、`mlp_oct` 与 `mlp_opacity`，导致单步耗时较基线增加 `18.08 ms`（`+21.7%`），峰值显存增加 `96.49 MB`（`+7.25%`）。对于超大规模场景，建议在后续 Stage 3 开启较大 `chunk_size` 或按需激活 `use_checkpoint=True`。
2. **`dynamic` AABB 下的剪枝后包围盒更新**：实验 B 与实验 C 的每次剪枝节点均触发了 `aabb_changed=True`（离群低透明节点被清理导致全局包围盒收缩），意味着在动态 AABB 模式下不仅增密会改变八叉树量化基准，剪枝同样会引起既有节点 Morton 编码重排；这进一步凸显了 Step 5.7 按阶段控制 AABB 冻结时机的重要性。
3. **短程 `tandt/truck` 中持续不可见剪枝未触发的原因**：`truck` 为环绕 360° 拍摄的外向多视角场景，多数节点在 `219` 个训练视角循环中均能进入部分相机视锥，故在 `[700, 1300)` 的 600 步内持续 `500` 步连续不可见计数为零。

## 9. 与论文设计的差异

| 项目 | 论文规范（Smol-GS v3） | 本阶段实现与工程约定 |
| --- | --- | --- |
| 剪枝透明度阈值与 $\mathcal{L}_o$ 公式 | $\tau_o = 0.005$，$\mathcal{L}_o = \sum_{i=1}^{N} \|\mathrm{MLP}_o(\mathbf{f}_i^*)\|$，$\lambda_o = 3 \times 10^{-7}$（base） | **完全一致**，未改成均值，覆盖全量 $N$ 点且默认禁用近似裁剪。 |
| 持续不可见判定窗口 | 论文提及去除持续不可见 Gaussian，未公开具体帧数阈值与最小观察次数 | 工程约定 `min_opacity_observations=5`、`invisible_steps_threshold = max(2*N_cam, 500)` 及新生节点年龄保护，均在配置与报告中显式声明。 |
| 增密与剪枝同步顺序 | 论文未规定两者在同一 ADC 步的重叠顺序 | 工程约定：先基于同状态将剪枝候选从增密父节点中排除，再先剪后增。 |
| 阶段调度与压缩项 | 论文第 3/4/5 阶段依次开关 $\mathcal{L}_o$ 与 $\mathcal{L}_{\mathrm{NLL}}$ | 本阶段按计划仅实现独立的 Pruning 与 Opacity Regularization，未提前实现五阶段调度与 NLL。 |
