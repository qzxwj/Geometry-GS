# Step 5.5：Smol-GS Gradient-based Densification 实现与验证报告

## 1. 任务目标与论文边界

本阶段在已通过验证的 Step 5.3 动态参数管理与 Step 5.4 ADC 统计模块基础上，实现《Smol-GS: Compact Representations for Abstract 3D Gaussian Splatting》(arXiv:2512.00850v3) Section 3.5 及 Appendix A.3 定义的基于梯度的增密机制（Gradient-based Densification）。

严格边界约束如下：
- **已实现**：基于平均坐标梯度分数 `gradient_score > 2e-4` 选取父 Gaussian、依据触发视角下属性解码网络真实输出的旋转与尺度执行 $\mathcal{N}(\mu, R \operatorname{diag}(s^{*2}) R^\top)$ 采样、直接继承父 Gaussian 的 `abstract_feature` 与 `scaling_controller`、通过 `SmolGaussianModel.append_gaussians` 扩展参数与 Adam 状态、统计采样距离及动态 AABB / Morton 编码联动。
- **未启用且禁止混入**：真实 Pruning（平均透明度与持续不可见剪枝）、Opacity Regularization ($\mathcal{L}_o$)、Vanilla 3DGS Split、父/子尺度缩小、Opacity Reset、Anchor-Offset 结构、隐式 Top-K 或候选比例截断，以及任何永久坐标量化或体素去重。

## 2. 模块结构与接口设计

新增核心模块 [utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L1-L407)，包含 1 个配置数据类与 5 个主要接口：

| 符号名 | 行号范围 | 职责说明 |
| --- | --- | --- |
| `SmolDensificationConfig` | [L15-L37](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L15-L37) | 增密配置：`gradient_threshold=2e-4`、`min_grad_observations=1`、`max_new_gaussians_per_step=None` |
| `quaternion_to_rotation_matrix` | [L39-L78](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L39-L78) | 设备无关的四元数 `(w, x, y, z)` 到 `[..., 3, 3]` 旋转矩阵转换，调用 `normalize_quaternions_safe` |
| `sample_new_centers_from_covariance` | [L81-L135](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L81-L135) | 按父 Gaussian 协方差 $\mathcal{N}(\mu, R \operatorname{diag}(s^{*2}) R^\top)$ 采样新中心及世界空间偏移 |
| `select_densification_parents` | [L138-L198](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L138-L198) | 过滤无效/未观测样本并选出满足 `gradient_score > gradient_threshold` 的候选父索引 |
| `decode_parent_render_attributes` | [L201-L280](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L201-L280) | 在当前触发视角下为任意父 Gaussian（含视锥外父点）解码真实视角相关渲染属性 |
| `densify_gaussians` | [L289-L407](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L289-L407) | 编排选点、解码、采样、特征与控制器继承、`append_gaussians` 及梯度统计窗口重置 |

## 3. 增密候选父 Gaussian 选择规则

`select_densification_parents` ([utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L138-L198)) 调用 `model.compute_gradient_scores(min_grad_observations=min_grad_observations)` 获取 `gradient_score`、`valid_mask`、`unobserved_mask` 和 `grad_count`：
- 仅当 `valid_mask & (gradient_score > gradient_threshold)` 时成为候选，未观测样本 (`grad_count == 0`, `gradient_score == NaN`) 或观测次数不足样本被自动排除。
- 支持可选布尔屏蔽掩码 `exclude_mask` 以配合后续阶段调度需要。
- 默认 `max_new_gaussians_per_step = None`，不施加隐式 Top-K 或比例限制，忠实复现论文阈值判定；仅当用户显式设置 `max_new_gaussians` 且候选数超出上限时，才发出 `RuntimeWarning` 并按 `gradient_score` 截取 top-k 索引作为显存安全保护。

## 4. 父 Gaussian 视角相关属性获取

由于 Smol-GS 中尺度 $s^*$ 与旋转 $R$ 均通过属性预测 MLP 随视角变化，父 Gaussian 属性必须来自真实属性预测网络，而不能读取未定义的静态尺度或 log 空间 `_scaling_controller`。此外，候选父 Gaussian 可能在某个更早视角积累了高梯度，而在当前触发增密的 `viewpoint_camera` 下位于视锥外（未进入 `prefilter` 可见子集）。

`decode_parent_render_attributes` ([utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L201-L280)) 直接按 `parent_indices` 从模型参数读取 `xyz_parent`、`feature_parent` 与 `torch.exp(_scaling_controller[parent_indices])` 并调用 `model.attribute_decoder.decode_attributes(...)`：
- 在 `zero_placeholder` 模式下直接传入 `octree_code=None`。
- 在 `octree_code` 模式下，先在全量 `N` 个 Gaussian 上调用 `model.compute_octree_positional_code()` 计算全局 AABB 下的八叉树编码，再按 `parent_indices` 切片（[utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L248-L253)），彻底避免仅对 `K` 个父 Gaussian 计算局部 AABB 导致位置编码失真的问题。

## 5. 协方差驱动三维中心采样与四元数约定

结合 `submodules/diff-gaussian-rasterization.zip` 中 `computeCov3D` 与 [utils/general_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/general_utils.py#L78-L99) `build_rotation` 的源码核查，本仓库采用 `(w, x, y, z)` 四元数顺序，世界空间协方差为 $\Sigma = R \operatorname{diag}(s^{*2}) R^\top$。因原有 `build_rotation` 硬编码 `device='cuda'`，[quaternion_to_rotation_matrix](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L39-L78) 在保持数值公式完全一致的前提下支持 CPU 与 CUDA 张量。

`sample_new_centers_from_covariance` ([utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L81-L135)) 在 `@torch.no_grad()` 下严格实现：
$$
\epsilon \sim \mathcal{N}(0, I), \quad \text{offset\_local} = s^* \odot \epsilon, \quad \text{offset\_world} = R \, \text{offset\_local}, \quad \text{xyz}_{\text{new}} = \text{xyz}_{\text{parent}} + \text{offset\_world}
$$
所有输入均验证有限性，且 `predicted_scale` 必须严格大于 0；采样结果脱离 autograd 计算图。

## 6. 参数继承与动态 Optimizer / AABB / Morton PE 联动

在 `densify_gaussians` ([utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py#L355-L374)) 中：
- **子 Gaussian 初始化**：直接克隆父 Gaussian 的 `abstract_feature` 与 log 空间 `_scaling_controller`，不执行尺度缩小。
- **父 Gaussian 保持**：父 Gaussian 的 `_xyz`、`_feature`、`_scaling_controller` 及其预测尺度均保持原样，不发生 split 或缩减。
- **动态状态管理**：全部增密扩展交由 Step 5.3 的 `model.append_gaussians(...)` 完成，确保已有 Gaussian 与 MLP 的 Adam `exp_avg`、`exp_avg_sq`、`step` 完全保留，新 Gaussian 动量零初始化并分配单调递增的唯一 `gaussian_id`。
- **统计窗口重置**：当 `reset_grad_stats=True`（默认）时，调用 `model.reset_adc_window_statistics(reset_grad=True, reset_opacity=False, reset_visibility_window=False)`，仅清空梯度统计窗口而保留透明度与可见性窗口。
- **AABB 与 Morton PE 兼容性**：若采样出的子中心超出当前全局 AABB 且 `aabb_update_mode="dynamic"`，`append_gaussians` 会刷新全局 AABB，模型保持连续浮点坐标而不触发永久量化或体素去重。

## 7. 单元测试与协方差统计验证

新增测试文件 [tests/test_smol_densification.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_densification.py#L1-L423)，覆盖：
- **Sampling Tests A–F**：
  - Test A：各向同性尺度 `[0.3, 0.3, 0.3]` 60,000 次采样经验均值与协方差 $\operatorname{diag}(0.09, 0.09, 0.09)$ 收敛验证。
  - Test B：各向异性尺度 `[0.1, 0.4, 0.9]` 协方差对角矩阵及轴向方差比验证。
  - Test C：非平凡未归一化四元数 `[0.7, -0.3, 0.5, 0.4]` 与尺度 `[0.15, 0.45, 0.85]` 的旋转矩阵正交性、`build_rotation` CUDA 等价性、世界协方差 $R \operatorname{diag}(s^{*2}) R^\top$ 匹配及局部对角化验证。
  - Test D：固定 `torch.Generator` 种子的比特级可复现性。
  - Test E & F：空张量退化路径与非正尺度非法输入校验。
- **Integration Tests**：
  - 构造 5 个受控 Gaussian（A=`1e-4`、B=`3e-4`、C=`5e-4`、未观测 D `grad_count=0`、视锥外 E=`4e-4`），验证精确选中 `{B, C, E}`、`min_grad_observations` 过滤、`max_new_gaussians_per_step` 显式上限告警、视锥外父点 E 的全局八叉树位置编码与解码正确性、Adam 动量与共享 MLP 参数不变性、动态 AABB 扩张后既有 Gaussian 八叉树编码同步更新，以及增密后继续 `render_smol -> backward -> step` 的梯度流动与收敛，同时覆盖 `zero_placeholder` 与 `octree_code` 双模式。

运行全量单元测试与回归测试命令及实测结果：
- `tests/test_smol_densification.py`：`Ran 7 tests in 3.179s — OK`。
- 全量 10 个测试模块合并回归：`Ran 68 tests in 33.109s — OK`（7 项新增 + 61 项既有测试全部通过，无跳过或放宽断言）。

## 8. 真实场景短程增密诊断实验

在 `/home/lsh/Data/xwj/data/tandt/truck`（`--eval --resolution 2`，219 个训练视角、32 个测试视角、`octree` 位置编码、`dynamic` AABB、`use_prefilter=True`、关闭剪枝与 $\mathcal{L}_o$）上运行 [tests/verify_step5_5_densification.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step5_5_densification.py)，执行 500 步 Warm-up `[0, 500)` 及 `[500, 900)` 内每 100 步一次共 4 次周期性增密（第 599、699、799、899 步），输出保存在 [outputs/step5_5_verify/step5_5_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step5_5_verify/step5_5_summary.json)。

| 增密步骤 | 增密前 $N$ | 增密后 $N$ | 新增数量（比例） | 平均偏移 / 最大偏移 | 平均预测尺度 / 最大预测尺度 | AABB $\Delta \min / \Delta \max$ | 既有 Gaussian Morton 编码变化比例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 599 | 136,029 | 156,647 | +20,618 (15.16%) | 0.25521 / 75.54613 | 0.15079 / 93.04083 | 37.65 / 50.22 | 100.00% (136,029 / 136,029) |
| Step 699 | 156,647 | 179,991 | +23,344 (14.90%) | 0.28987 / 129.11722 | 0.16166 / 72.94234 | 17.97 / 0.00 | 99.9994% (156,646 / 156,647) |
| Step 799 | 179,991 | 205,455 | +25,464 (14.15%) | 0.29010 / 123.92332 | 0.16284 / 52.50426 | 67.17 / 28.07 | 100.00% (179,991 / 179,991) |
| Step 899 | 205,455 | 230,024 | +24,569 (11.96%) | 0.33887 / 121.43798 | 0.18304 / 89.04994 | 8.45 / 22.96 | 100.00% (205,455 / 205,455) |

训练与显存实测摘要：
- **训练 Loss**：Warm-up 末 50 步 `[450, 500)` 平均 Loss 为 `0.09981`，后段 `[850, 900)` 平均 Loss 降至 `0.08493`。
- **测试集前 5 视角 PSNR**：Step 499 为 `21.154 dB`，Step 899 第 4 次增密前升至 `22.142 dB`（`+0.988 dB`），第 4 次增密后瞬间读数为 `20.762 dB`（新生成大尺度子点尚未经后续优化步骤调整导致的瞬时扰动）。
- **资源开销**：900 步总耗时 `114.61 s`（均值 `127.34 ms/iter`），GPU 峰值显存 `1417.83 MB`。

## 9. 隔离性与变更核查

经 `git status -sb` 与 `git diff --stat` 核查：
- `scene/smol_gaussian_model.py` 与受保护文件均未在 Step 5.5 发生任何改动（仅保留 Step 5.3/5.4 已审查修改）。
- Step 5.5 仅新增 [utils/smol_adc.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_adc.py)、[tests/test_smol_densification.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_densification.py)、[tests/verify_step5_5_densification.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step5_5_densification.py)、[docs/step5_5_densification.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step5_5_densification.md) 及诊断结果目录 `outputs/step5_5_verify/`。

## 10. 关键现象剖析与后续衔接建议

`tandt/truck` 诊断实验揭示了一个关键几何机制现象：在未启用 Pruning 与透明度正则化 $\mathcal{L}_o$ 时，部分远景或低约束大尺度 Gaussian（`predicted_scale_max` 达到 `52.5–93.0`）会产生超过 75–129 单位的采样偏移并持续向外撑大全局 AABB（从最初场景半径 ~5.85 扩张至 `[-201.97, 167.02]` 级别）；在 `dynamic` AABB 模式下，边界外扩会改变量化网格原点与尺度，导致几乎 `100%` 既有 Gaussian 的 16-bit Morton 位置编码在每次增密时整体跳变。这一实测现象直接支撑后续两步设计：
1. **Step 5.6（Pruning & Opacity Regularization）**：通过平均透明度剪枝与持续不可见剪枝配合 $\mathcal{L}_o$，清理冗大透明漂浮点以抑制离群采样对 AABB 的过度扩张。
2. **Step 5.7（Stage-wise Training）**：严格对齐论文五阶段调度（Stage 1 自由生长并重估动态 AABB，Stage 2 及以后在需要编码/体素稳定时按阶段策略锁定或冻结几何包围盒），避免无约束的既有 Morton 编码全量漂移。
