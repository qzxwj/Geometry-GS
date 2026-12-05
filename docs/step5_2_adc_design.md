# Step 5.2：Smol-GS Adaptive Density Control（ADC）与分阶段训练架构设计

> **设计约束声明**：本阶段仅输出架构设计方案，**禁止修改任何业务源码**。所有数学定义与算法规则严格基于 Smol-GS v3（`arXiv:2512.00850v3`）论文及 [step5_1_adc_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step5_1_adc_audit.md) 源码审计结论；凡论文未公开细节均明确标注为**待审查工程假设**或**工程安全护栏**，绝不冒充官方算法或套用 Vanilla 3DGS / HAC++ 默认启发式（如 Split、Opacity Reset、Anchor Growing、`scales[:, 3:]` 截断或 `anchor_demon > 80`）。

---

## 1. 完整 ADC 数据流

### 1.1 单步迭代与 ADC 触发全局时序图

采用 **0-based `global_step`**（$0 \le \text{global\_step} < I_{\text{total}}$，左闭右开区间），将梯度/透明度/可见性统计安排在 `loss.backward()` 之后、`optimizer.zero_grad(set_to_none=True)` 之前；将参数结构变更（Pruning + Densification）安排在 `optimizer.step()` 与 `optimizer.zero_grad(set_to_none=True)` **之后**。

```mermaid
flowchart TD
    S0["global_step 调度: stage = scheduler.get_stage(global_step)"] --> S1["model.update_learning_rate(global_step) — Eq. (9)"]
    S1 --> S2["render_smol(cam, model, retain_grad=stage.collect_grad_stats, return_octree_code=...)"]
    S2 --> S3["计算光度损失: (1 - lambda_s)*L1 + lambda_s*(1 - SSIM)"]
    S3 --> S4{"stage.use_opacity_reg ? (仅 Stage 3)"}
    S4 -- "是" --> S5["compute_full_opacity_regularization(model, cam, render_pkg) -> sum_N(|MLP_o(f*)|)"]
    S4 -- "否" --> S6["loss = loss_photo"]
    S5 --> S6b["loss = loss_photo + lambda_o * L_o"]
    S6 & S6b --> S7["loss.backward()"]
    S7 --> S8{"stage.collect_adc_stats ? (Stage 2 & 3)"}
    S8 -- "是 (no_grad, zero_grad 前)" --> S9["model.update_gaussian_statistics(render_pkg, collect_grad=stage.collect_grad_stats)"]
    S8 -- "否" --> S10["model.optimizer.step() -> model.optimizer.zero_grad(set_to_none=True)"]
    S9 --> S10
    S10 --> S11{"scheduler.should_run_adc(global_step) ?"}
    S11 -- "否" --> S12{"是否到达阶段切换边界 (15000 / 20000) ?"}
    S11 -- "是 (no_grad, step 后)" --> ADC1["1. 判定 prune_mask [N] (Stage 2 & 3)"]
    ADC1 --> ADC2{"stage.enable_densification ? (仅 Stage 2)"}
    ADC2 -- "是" --> ADC3["2. 选中 effective_parent_mask = parent_mask & (~prune_mask), 解码当前相机 (R, s*) 并采样新点"]
    ADC2 -- "否" --> ADC4["3. prune_gaussians(keep_mask=~prune_mask)"]
    ADC3 --> ADC4
    ADC4 --> ADC5["4. [若 K_new > 0] append_gaussians(new_xyz, new_feature, new_scaling_ctrl)"]
    ADC5 --> ADC6["5. reset_adc_window_statistics() + invalidate_geometry_cache(refresh_aabb=True)"]
    ADC6 --> S12
    S12 -- "是" --> S13["阶段切换清理 / 重置窗口统计"]
    S12 -- "否" --> S14["进入下一步或 Checkpoint 保存"]
    S13 --> S14
```

### 1.2 关键调用顺序理由（结合现有源码核查）

1. **统计在 `backward()` 后、`zero_grad()` 前**：`viewspace_points.grad` 与 `_xyz.grad` 仅在 `loss.backward()` 完成后可用，若放到 `zero_grad(set_to_none=True)` 之后将被置 `None`。
2. **结构变更在 `optimizer.step()` 与 `zero_grad()` 之后（修正 HAC++ 隐患）**：
   - 如 [step5_1_adc_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step5_1_adc_audit.md) 第 5.2 节指出，原版 HAC++（[train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L218-L227)）在 `optimizer.step()` **之前**执行 `adjust_anchor`。在 `SmolGaussianModel._update_optimizer_tensor`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L652-L670)）中替换生成的 `new_param = nn.Parameter(...)` 的 `.grad` 为 `None`，会导致该步 `optimizer.step()` **跳过全部 $N$ 个 Gaussian 参数更新，而 5 个共享 MLP 仍正常更新**。
   - 将结构变更移至 `optimizer.step()` + `zero_grad` 之后，可保证当步全部现有参数完整完成该步优化，且不再依赖旧计算图，同时释放了反向传播激活显存后再执行参数重分配，峰值显存更低。
3. **先剪枝后增密（且废点不克隆）**：若某父 Gaussian 同时满足高梯度与剪枝条件，通过 `effective_parent_mask = parent_mask & (~prune_mask)` 在采样阶段提前排除废点（先在原参数张量上依据原索引完成新点属性解码与采样），随后先 `prune_gaussians` 释放内存再 `append_gaussians` 追加新点，使全过程逻辑清晰且峰值显存最低。

---

## 2. 逐 Gaussian 状态与统计量定义

设当前模型活跃 Gaussian 数量为 $N \ge 1$，全部逐 Gaussian 状态张量第 0 维严格同为 `N` 且处于同一设备（`self.device`，默认 `cuda`）。

### 2.1 完整逐 Gaussian 状态总表

| 变量名 | Shape | Dtype / Device | 需梯度 | 初始化方式 | 更新时机 | 重置时机 | 增密扩展规则（+$K$） | 剪枝过滤规则（`keep_mask`） | 存入 Ckpt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `_xyz` | `[N, 3]` | `float32` / model | **是** | SfM 点云坐标 | 每步 `optimizer.step()` | 不重置 | `cat` 父分布采样新坐标 | `[keep_mask]` | **是** |
| `_feature` | `[N, C]` ($C=8$) | `float32` / model | **是** | $\mathcal{N}(0, 0.01^2)$（工程假设） | 每步 `optimizer.step()` | 不重置 | `cat` 父节点 `_feature` 拷贝 | `[keep_mask]` | **是** |
| `_scaling_controller` | `[N, 3]` | `float32` / model | **是** | `log(sqrt(distCUDA2))`（log-space） | 每步 `optimizer.step()` | 不重置 | `cat` 父节点 `_scaling_controller` 拷贝（待审查） | `[keep_mask]` | **是** |
| `grad_accum` | `[N, 1]` | `float32` / model | 否 | `zeros` | Stage 2 每步可见点累加梯度范数 | 窗口结束 / 离开 Stage 2 清零 | `cat` `zeros(K, 1)` | `[keep_mask]`（若随窗口清零则置零） | **是** |
| `grad_count` | `[N, 1]` | `int64` / model | 否 | `zeros` | Stage 2 每步可见点 `+1` | 与 `grad_accum` 同步清零 | `cat` `zeros(K, 1)` | `[keep_mask]` | **是** |
| `opacity_accum` | `[N, 1]` | `float32` / model | 否 | `zeros` | Stage 2 & 3 每步可见点累加 $o_i$ | 窗口结束 / 离开 Stage 3 清零 | `cat` `zeros(K, 1)` | `[keep_mask]` | **是** |
| `opacity_count` | `[N, 1]` | `int64` / model | 否 | `zeros` | Stage 2 & 3 每步可见点 `+1` | 与 `opacity_accum` 同步清零 | `cat` `zeros(K, 1)` | `[keep_mask]` | **是** |
| `visibility_count` | `[N, 1]` | `int64` / model | 否 | `zeros` | Stage 2 & 3 每步可见点 `+1` | 窗口结束清零（诊断计数） | `cat` `zeros(K, 1)` | `[keep_mask]` | **是** |
| `consecutive_invisible_steps` | `[N, 1]` | `int64` / model | 否 | `zeros` | Stage 2 & 3 每步全员 `+1`，随后 `vis_idx` 置 `0` | **跨窗口不重置**（仅当该点再次可见时归零） | `cat` `zeros(K, 1)` | `[keep_mask]` | **是** |
| `observation_steps` | `[N, 1]` | `int64` / model | 否 | `zeros` | Stage 2 & 3 每步全员 `+1`（记录存活步龄） | **跨窗口不重置** | `cat` `zeros(K, 1)`（新点年龄从 0 起） | `[keep_mask]` | **是** |
| `gaussian_id` | `[N]` | `int64` / model | 否 | `arange(N)` | 仅增密/剪枝变更 | 永不重置，永不复用 | `cat` `arange(next_id, next_id + K)` 并更新标量 | `[keep_mask]` | **是** |

> 补充标量元数据：`next_gaussian_id: int`（初始为 `N`），随 `gaussian_id` 一并持久化于 Checkpoint。不使用无意义冗余张量（如原始 HAC++ 中未使用的 `max_radii2D`）。

### 2.2 梯度统计设计（`grad_accum` / `grad_count`）

1. **梯度空间选择（待审查工程选择，非论文明文规定）**：
   - **默认选定**：`viewspace_points.grad[:, :2]`（NDC 2D 投影空间均值梯度，需要 `render_smol(..., retain_grad=True)`）。
   - **依据与实证分析**：
     - 论文 Sec. 4 / App. A.1 明确基于 Inria 3DGS [1] 构建，Sec. 3.5 引用 Scaffold-GS [21]，且 App. A.3 设定 $\tau_g = 2 \times 10^{-4}$。
     - 核查已有 Step 4.4 真实场景实测（[step4_4_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step4_4_verify/step4_4_summary.json)，`tandt/truck` $N = 136{,}029$）：`_xyz.grad` 全局 Frobenius 范数在 Step 1–10 为 `0.0062–0.0093`，折算至约 $10^5$ 个可见点，单点 RMS 世界空间梯度仅约 $2.6 \times 10^{-5}$（比 $2\times 10^{-4}$ 小近一个数量级），且会随场景 `cameras_extent`、相机距离 $1/z$ 剧烈波动，同时混入 `compute_viewing_information`（[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L62-L108)）经 4 个 MLP 反传的多余梯度。
     - 相比之下，`viewspace_points.grad[:, :2]`（`backward.cu:L460-461, L545-546`）对等比例图像分辨率变化近似尺度不变、与场景绝对缩放解耦、不受 $\mathcal{L}_o$ 影响，且与 $\tau_g = 2 \times 10^{-4}$ 位于同一经验数值域。
   - **配置留口**：配置类中保留 `grad_space: Literal["viewspace", "world"] = "viewspace"`；同时明确约束——**若切换为 `"world"`，必须先在实际场景打印 `_xyz.grad` 分位数分布并校准阈值，不得未经实测直接沿用 $2\times 10^{-4}$**。
2. **仅统计可见 Gaussian**：只针对当前帧被光栅化器投影命中的全局索引 `vis_idx = render_pkg["visible_abstract_idx"]`（即 `radii > 0` 的点）累加梯度。理由：不可见点的 `.grad` 恒为 0，若将不可见步计入分母会人为稀释活跃区域梯度，使本应增密的区域无法跨越 $\tau_g$。
3. **梯度范数与平均得分公式**：
   - 设 `vis_local_mask = render_pkg["visibility_filter"]`（Shape `[M]`），提取当前帧可见点 NDC 2D 梯度范数：
     $$g_{i}^{(t)} = \left\| \nabla_{\bm{\mu}_{\text{ndc}, i}^{(t)}} \mathcal{L} \right\|_2 = \sqrt{\left(\frac{\partial \mathcal{L}}{\partial \mu_{\text{ndc}, i, x}^{(t)}}\right)^2 + \left(\frac{\partial \mathcal{L}}{\partial \mu_{\text{ndc}, i, y}^{(t)}}\right)^2}, \qquad i \in \mathcal{V}_{\text{vis}}^{(t)}$$
     代码对应：`grad_norm = torch.linalg.norm(viewspace_points.grad[vis_local_mask, :2].detach(), dim=-1, keepdim=True)`。
   - 对全局 `vis_idx` 累加：`grad_accum[vis_idx] += grad_norm`，`grad_count[vis_idx] += 1`。
   - 窗口结算得分（**工程平均公式**）：
     $$\text{gradient\_score}_i = \begin{cases} \dfrac{\text{grad\_accum}_i}{\text{grad\_count}_i}, & \text{if } \text{grad\_count}_i \ge m_{\text{grad}} \\ 0.0, & \text{otherwise} \end{cases}$$
     其中默认最小梯度样本数 $m_{\text{grad}} = 1$（或可配置为更大值以防单次离群相机噪声，如 $m_{\text{grad}} = 5$）。样本数不足时不置 `NaN`，安全记为 `0.0`（不触发增密）。
4. **统计窗口与重置规则**：
   - 默认统计窗口长度为 `adc_interval = 100` iterations（待审查工程配置）。
   - 每次执行 ADC 结算后，**将 `grad_accum` 与 `grad_count` 全部清零**，确保下一窗口反映最新几何优化后的真实局部梯度需求。

### 2.3 透明度统计设计（`opacity_accum` / `opacity_count`）

1. **激活状态确认**：[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L539-L540) 中 `raw_opacity = self.mlp_opacity(augmented_feature)`（末层 `nn.Tanh`）后已执行 `opacity = torch.abs(raw_opacity)`，因此 `render_pkg["opacity"]`（Shape `[M, 1]`）**已经完成 $|\tanh(\cdot)|$**，严格位于 $[0, 1)$。
2. **参与统计的 Gaussian 与分母口径**：
   - **统一口径（对齐 `use_prefilter=True/False`）**：仅将当前训练帧中被 Rasterizer 实际投影可见的点 `vis_idx = rendered_to_abstract_idx[visibility_filter]` 计入分子与分母：
     $$\text{opacity\_accum}[\text{vis\_idx}] \mathrel{+}= o_{\text{vis}}. \mathrm{detach}(), \qquad \text{opacity\_count}[\text{vis\_idx}] \mathrel{+}= 1$$
   - **禁止直接将未观测 Gaussian 透明度视为零**：未进入当前视锥或 `radii == 0` 的点不更新 `opacity_accum` 也不增加 `opacity_count`；在窗口结算时，只有当 $\text{opacity\_count}_i \ge m_{\text{opa}}$（默认 $m_{\text{opa}} = 5$，且满足最低存活观察期）时才计算 $\bar{o}_i = \text{opacity\_accum}_i / \text{opacity\_count}_i$ 并用于低透明度剪枝判断。从未获得有效观察或观测次数 $< m_{\text{opa}}$ 的点，交由第 2.4 节“持续不可见规则”处理，绝不误当作 $\bar{o}_i = 0$ 错杀。
   - **计算图分离**：累加时强制使用 `.detach()` 与 `@torch.no_grad()`，彻底避免将多步计算图串联导致显存泄漏。

### 2.4 持续不可见判定设计（`consecutive_invisible_steps` / `observation_steps`）

论文 Sec. 3.5 仅规定 "remains consistently invisible" 即剪枝，未公开窗口长度与可见性代理定义。设计可配置、与数据集相机数 $N_{\text{cam}}$ 解耦的工程规则如下：

1. **可见性代理指标**：采用 Rasterizer 输出的 `radii > 0`（对应 `render_pkg["visible_abstract_idx"]`），该指标基于真实视角条件 `(scales, rotations)` 投影并检验是否重叠至少 1 个屏幕 tile，比保守球 `prefilter` 更精确且不修改 CUDA Rasterizer。
2. **相机采样策略适配**：依据 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L141-L143)，训练循环使用无放回随机出栈（`viewpoint_stack.pop(...)`），即每 $N_{\text{cam}} = |\mathcal{C}_{\text{train}}|$ 步恰好覆盖全部训练相机一次。若 $N_{\text{cam}} = 250$，一个 100 步的常规 ADC 窗口连一轮相机都未遍历完，**绝不能在单相机或单一短窗口不可见时就剪枝**。
3. **可配置持续不可见阈值公式（工程选择）**：
   $$T_{\text{invis}} = \begin{cases} \text{invisible\_prune\_steps}, & \text{if 显式指定正整数} \\ \max\left(\text{invisible\_epoch\_factor} \times N_{\text{cam}},\; \text{min\_invisible\_steps}\right), & \text{otherwise} \end{cases}$$
   - 默认参数：`invisible_epoch_factor = 2`（至少完整遍历全部训练视角 2 轮）、`min_invisible_steps = 500`（对于少视角数据集如 50 张图也保证至少 500 步观察窗）。例如 Mip-NeRF 360 / TandT 常见 $N_{\text{cam}} \approx 220\text{--}270$，则 $T_{\text{invis}} \approx 440\text{--}540$ 步。
4. **更新与保护期规则**：
   - 在 ADC 统计活跃期（Stage 2 & 3）的每一步迭代：
     1. 全员 `observation_steps += 1`，全员 `consecutive_invisible_steps += 1`；
     2. 对当前帧可见点 `consecutive_invisible_steps[vis_idx] = 0`，同时 `visibility_count[vis_idx] += 1`。
   - **剪枝条件**：
     $$\text{invisible\_mask}_i = \left(\text{observation\_steps}_i \ge T_{\text{invis}}\right) \;\land\; \left(\text{consecutive\_invisible\_steps}_i \ge T_{\text{invis}}\right)$$
   - 新克隆的 Gaussian（以及刚刚经历长尾视角切换的初始点）拥有完整 $T_{\text{invis}}$ 步的**初始观察保护期**；一旦任何点在至少经历 $T_{\text{invis}}$ 步后，连续超过 $T_{\text{invis}}$ 步（跨 2+ 轮全场景相机遍历）从未被任何相机渲染到，即判定为持续不可见并剪枝。

---

## 3. 增密（Densification）数学公式与算法设计

### 3.1 父 Gaussian 选择条件（仅 Stage 2）

论文 App. A.3 设定阈值 $\tau_g = 2 \times 10^{-4}$。在触发增密步上，选中满足梯度条件且**未同时被标记剪枝**的活跃父点：
$$\text{parent\_mask}_i = \left(\text{grad\_count}_i \ge m_{\text{grad}}\right) \;\land\; \left(\frac{\text{grad\_accum}_i}{\max(\text{grad\_count}_i, 1)} > \tau_g\right) \;\land\; (\neg\,\text{prune\_mask}_i)$$
令被选中父索引集合为 $\mathcal{P} = \{i \mid \text{parent\_mask}_i = \text{True}\}$，数量 $K = |\mathcal{P}|$。

### 3.2 采样协方差视角选择（方案 A vs B vs C 对比）

由于 $\mathbf{R} = \mathrm{Norm}(\mathrm{MLP}_r(\mathbf{f}^*))$ 与 $\mathbf{s}^* = \mathbf{s} \odot \sigma(\mathrm{MLP}_s(\mathbf{f}^*))$ 依赖相机中心 $\mathbf{x}_c$，对比三种协方差来源方案：

| 候选方案 | 描述 | 计算与显存开销 | 数学清晰度与一致性 | 结论 |
| --- | --- | --- | --- | --- |
| **方案 A：使用当前触发增密步的相机视角** | 仅对选中 $K$ 个父点，以当前步训练相机 $\mathbf{x}_c$（`no_grad`）调用 `attribute_decoder.decode_attributes` 得到 $(\mathbf{R}, \mathbf{s}^*)$ | 仅对 $K$ 个选中父点前向一次，**零常驻缓存开销**；且当 `use_prefilter=True` 时也保证 100% 解码全部选中父点 | **简单、明确、与 Eq. (3)–(4) 单视角物理协方差严格一致**；当触发步恰好为多视角之一，该局部视线尺度最能反映实际渲染椭圆 | **推荐采用（工程选择）** |
| **方案 B：窗口内代表性相机（如最大梯度步）** | 缓存每个点在窗口内获得最大单步梯度时的相机中心或 $(\mathbf{R}, \mathbf{s}^*)$ | 需每步维护 `[N, 7]` 缓存并在最大值刷新时回写 | 略微提升极端遮挡视角一致性，但增加缓冲体积与同步复杂度 | 备选（暂不优先） |
| **方案 C：跨视角平均协方差 $\bar{\mathbf{\Sigma}}$** | 累加对称矩阵 `[N, 6]` 后求平均再做 Cholesky / 特征分解 | 需 `[N, 6]` 持久显存与每步矩阵构造及批量特征分解，易遇病态矩阵非正定 | 平均对称矩阵的几何意义模糊（旋转平均会导致过膨胀） | **不推荐** |

### 3.3 基于父协方差的新中心采样与属性初始化公式

**严禁直接将 `_scaling_controller` 及其激活值 $\mathbf{s}$ 当作协方差尺度**，必须使用经 $\mathrm{MLP}_s$ 调制后的实际渲染尺度 $\mathbf{s}^*$。

1. **解码选中父点实际尺度与旋转**（`torch.no_grad()` 下）：
   - 对 $\mathcal{P}$ 取出 `_xyz[parent_idx]`、`_feature[parent_idx]`、`get_scaling_controller[parent_idx]`，若 `pos_encoding_mode == "octree_code"` 则从全场景最新 `compute_octree_positional_code()` 切片 `octree_code[parent_idx]`。
   - 调用 `attribute_decoder.decode_attributes(...)` 得单位四元数 $\mathbf{r}_{\text{parent}} \in \mathbb{R}^{K \times 4}$ 与实际渲染尺度 $\mathbf{s}^*_{\text{parent}} \in \mathbb{R}_+^{K \times 3}$。
2. **构建旋转矩阵并采样（数值稳定且无 Cholesky 退化风险）**：
   - 使用与 CUDA Rasterizer（`auxiliary.h` / `general_utils.py:build_rotation`）完全一致的四元数顺序 $(w, x, y, z)$（注意编写设备无关版本，不硬编码 `device='cuda'`）构造 $\mathbf{R}_{\text{parent}} \in SO(3)^{K \times 3 \times 3}$。
   - 独立采样标准正态噪声 $\bm{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_3)$（Shape `[K, 3]`，`float32`），按如下等价变换生成新中心：
     $$\mathbf{x}_{\text{new}} = \mathbf{x}_{\text{parent}} + \mathbf{R}_{\text{parent}}\,(\mathbf{s}^*_{\text{parent}} \odot \bm{\epsilon})$$
   - **数学等价性证明**：因 $\mathbb{E}[\bm{\epsilon}] = \mathbf{0}$ 且 $\mathrm{Cov}(\bm{\epsilon}) = \mathbf{I}_3$，令 $\mathbf{S} = \mathrm{diag}(\mathbf{s}^*_{\text{parent}})$，则：
     $$\mathbb{E}[\mathbf{x}_{\text{new}}] = \mathbf{x}_{\text{parent}}, \qquad \mathrm{Cov}(\mathbf{x}_{\text{new}}) = (\mathbf{R}\mathbf{S})\,\mathbf{I}_3\,(\mathbf{R}\mathbf{S})^\top = \mathbf{R}\mathbf{S}\mathbf{S}^\top\mathbf{R}^\top = \mathbf{\Sigma}$$
     精确服从 $\mathcal{N}(\mathbf{x}_{\text{parent}}, \mathbf{\Sigma})$（Sec. 3.5 & Eq. 4）。
3. **子 Gaussian 其余属性与父节点策略**：
   - **Abstract Feature（论文 Sec. 3.5 明确规定）**：$\mathbf{f}_{\text{new}} = \mathbf{f}_{\text{parent}}$（`detach().clone()`）。
   - **Scaling Controller（待审查工程选择）**：论文未公开新点 $\mathbf{s}_{\text{new}}$ 初始化，设计采用**直接继承父节点的 log-space `_scaling_controller`**（`self._scaling_controller[parent_idx].detach().clone()`），不引入 Vanilla 3DGS 的 `1/1.6` 缩放规则。
   - **父 Gaussian 保持**：父点完整保留在模型中，参数与 Adam 状态均不被改动或缩减；不引入 Split 或 Opacity Reset；默认每个选中父点克隆 `clones_per_parent = 1` 个新点。

---

## 4. 剪枝（Pruning）判定规则与边界处理

论文 App. A.3 设定透明度阈值 $\tau_o = 0.005$。在 Stage 2（Densification）和 Stage 3（Compaction）的每次 ADC 步执行剪枝判断。

### 4.1 逻辑 OR 剪枝条件

对于每个现有 Gaussian $i \in \{0, \dots, N-1\}$：
1. **平均透明度低于阈值条件**：
   $$\text{low\_opacity}_i = \left(\text{observation\_steps}_i \ge m_{\text{age\_opa}}\right) \;\land\; \left(\text{opacity\_count}_i \ge m_{\text{opa}}\right) \;\land\; \left(\frac{\text{opacity\_accum}_i}{\max(\text{opacity\_count}_i, 1)} < \tau_o\right)$$
   默认配置：$m_{\text{opa}} = 5$，$m_{\text{age\_opa}} = 0$（只要在检查周期内获得了至少 5 次有效可见观察即可评价平均透明度）。
2. **持续不可见条件**：
   $$\text{consistently\_invisible}_i = \left(\text{observation\_steps}_i \ge T_{\text{invis}}\right) \;\land\; \left(\text{consecutive\_invisible\_steps}_i \ge T_{\text{invis}}\right)$$
3. **最终剪枝掩码**：
   $$\text{prune\_mask}_i = \text{low\_opacity}_i \;\lor\; \text{consistently\_invisible}_i, \qquad \text{keep\_mask}_i = \neg\,\text{prune\_mask}_i$$

### 4.2 五类关键边界情况的明确处理

| 边界场景 | 设计行为 | 依据 / 说明 |
| --- | --- | --- |
| **1. 从未被观察的 Gaussian**（`opacity_count == 0`） | `low_opacity = False`；由 `consistently_invisible` 在年龄达到 $T_{\text{invis}}$ 后负责清除 | 严格遵守“不得将未观察透明度视为 0”。 |
| **2. 新增 Gaussian（新克隆点）** | `observation_steps = 0`, `consecutive_invisible_steps = 0`, `opacity_count = 0`；在至少获得 $m_{\text{opa}}$ 次观测前不会因低透明度被删，在 $T_{\text{invis}}$ 步前不会因不可见被删 | 给予充分优化适应期，防止刚克隆即被秒删。 |
| **3. 同时满足两个剪枝条件** | `low_opacity | consistently_invisible` 幂等合并为 `True`，仅执行一次删除 | 逻辑 OR 天然无重复索引冲突。 |
| **4. 同时满足增密与剪枝条件** | `effective_parent_mask = parent_mask & (~prune_mask)`：**拒绝将该点作为父节点克隆，直接删除** | 防止从已判定透明/无效的废点继续繁殖噪点。 |
| **5. 全部 Gaussian 被标记删除**（`keep_mask.sum() < min_num_gaussians`） | **工程安全护栏（非论文算法）**：当 `keep_mask.sum() < min_num_gaussians`（默认 `1`）时，发出 `WARNING` 日志，并按最高平均透明度（次优按最小不可见步数）强制保留至 `min_num_gaussians` 个点，阻止 `N == 0` 崩溃 | 记录为明确的工程防御措施，不声称为 Smol-GS 算法组成部分。 |

---

## 5. Opacity Regularization 方案

严格遵循 Smol-GS v3 Sec. 3.5、Sec. 3.6 Eq. (8) 与 App. A.4：
$$\mathcal{L}_o = \sum_{i=1}^{N} \left|\mathrm{MLP}_o(\mathbf{f}_i^*)\right|, \qquad \lambda_o = 3 \times 10^{-7}\text{（default, Smol-GS-base）}$$
仅在 **Stage 3（Compaction）** 激活（$\lambda_o > 0$），其余阶段 $\lambda_o = 0$。**严禁擅自将 `.sum()` 替换为 `.mean()`**。

### 5.1 全量 $N$ 点精确求值方案（与 `use_prefilter` 解耦）

| 渲染配置 | 获取全部 $N$ 点预测透明度的路径 | 冗余计算消除 | 梯度传播路径 |
| --- | --- | --- | --- |
| **`use_prefilter = False`**（精确参考路径） | `render_pkg["opacity"]` 已包含全部 $N$ 个点的 $|\mathrm{MLP}_o(\mathbf{f}_i^*)|$（Shape `[N, 1]`），**直接计算 `render_pkg["opacity"].sum()`** | **0 额外计算**，完全复用光栅化前的预测张量 | 完整反传至全部 $N$ 点的 `_feature`、`_xyz`（via `view_dir/dist`）、`mlp_opacity` 及 `mlp_oct`（若 `octree`） |
| **`use_prefilter = True`**（加速路径） | 1. 可见子集 $M$ 点：直接取 `vis_sum = render_pkg["opacity"].sum()`（带完整梯度）；<br>2. 不可见子集 `unseen_mask = ~render_pkg["visible_mask"]`（$N_{\text{unseen}} = N - M$ 点）：**仅执行** `compute_viewing_information` + 切片复用的全局 `octree_code`（经 `mlp_oct`）+ `build_augmented_feature` + `abs(mlp_opacity(f*))` 求和得 `unseen_sum`；<br>3. 总正则：$\mathcal{L}_o = \text{vis\_sum} + \text{unseen\_sum}$ | **完全跳过** `mlp_color`、`mlp_rotation`、`mlp_scaling`、`normalize_quaternions_safe`、`exp(_scaling_controller)` 与 `GaussianRasterizer`；且若 `render_smol(..., return_octree_code=True)` 则连 Morton 编码也**零重复计算** | 与全量路径在数学和梯度上 **100% 精确等价**（全部 $N$ 个 Gaussian 的 `_feature`、`_xyz`、`mlp_opacity`、`mlp_oct` 均获得完全一致的正则梯度） |

### 5.2 分批计算（Chunking）与显存优化

针对大场景（如 $N > 10^6$）下 `unseen_mask` 补算（或全量计算）可能导致的 `mlp_opacity` 中间激活显存峰值：
1. 实现 `compute_opacity_regularization_chunked(...)`，按可配置 `opacity_reg_chunk_size`（默认 `262,144`）沿第 0 维切片流式求和。
2. 提供可选开关 `opacity_reg_use_checkpoint: bool = False`（基于 `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`）：开启后仅在显存受限时对每个 chunk 丢弃中间 Linear/ReLU 激活并在反传时重算，**峰值显存降为 $O(\text{chunk\_size})$，梯度数值完全精确**。
3. **非论文一致近似模式隔离**：允许配置项 `opacity_reg_mode: Literal["full", "visible_only"] = "full"`，但明确规定默认且唯一正式复现模式为 `"full"`；`"visible_only"` 仅用于对比消融审计，调用时打印 `[NON_PAPER_APPROXIMATION]` 警告，绝不作为正式结果。

---

## 6. 动态参数及 Optimizer State 管理

### 6.1 统一原子管理接口设计

在 `SmolGaussianModel` 中定义并收口以下 5 个核心方法（替代散落的低级操作）：

```python
class SmolGaussianModel(nn.Module):
    def init_adc_state(self) -> None: ...
    def update_gaussian_statistics(self, render_pkg: Dict[str, Any], collect_grad: bool = True, grad_space: str = "viewspace") -> None: ...
    def append_gaussians(self, new_xyz: torch.Tensor, new_feature: torch.Tensor, new_scaling_controller: torch.Tensor) -> int: ...
    def prune_gaussians(self, keep_mask: torch.Tensor) -> int: ...
    def reset_adc_window_statistics(self, reset_grad: bool = True, reset_opacity: bool = True, reset_vis: bool = True) -> None: ...
    def invalidate_geometry_cache(self, refresh_aabb: bool = True) -> None: ...
```

### 6.2 原子事务更新协议（防部分更新与状态错位）

`append_gaussians` 与 `prune_gaussians` 必须严格遵守 **4 阶段原子提交协议**，确保任何校验失败或异常不会使模型停留在半更新状态：

1. **Stage A（前置只读全量校验）**：
   - 验证模型当前 `_validate_parameter_consistency()` 与 `verify_optimizer_registration()`；
   - 对 `append_gaussians`：检查 `new_xyz [K, 3]`、`new_feature [K, feat_dim]`、`new_scaling_controller [K, 3]` 形状、`float32`、设备一致且全有限（`torch.isfinite`），`K == 0` 直接早退；
   - 对 `prune_gaussians`：检查 `keep_mask [N]` 为 `bool` 张量，若 `keep_mask.all()` 直接早退；若 `keep_mask.sum() == 0` 且触发安全护栏，则在此阶段按规则修补 `keep_mask` 或抛出异常（不碰任何状态）。
2. **Stage B（在临时局部变量中构建全部新对象）**：
   - 构建 3 个新 `nn.Parameter`（`_xyz`, `_feature`, `_scaling_controller`）及对应的新 Adam state（`exp_avg`, `exp_avg_sq` 按规则 `cat(zeros)` 或 `[keep_mask]` 切片，`step` 做 `.clone()` 保持原优化器步数；5 个共享 `mlp_*` 组原封不动）；
   - 构建全部新 ADC Buffer（`grad_accum`, `grad_count`, `opacity_accum`, `opacity_count`, `visibility_count`, `consecutive_invisible_steps`, `observation_steps`, `gaussian_id` 与新 `next_gaussian_id`）。
3. **Stage C（无异常一次性提交绑定）**：
   - 一次性替换 `optimizer.param_groups[g]["params"][0]`、`optimizer.state` 键值映射、`self._xyz/_feature/_scaling_controller` 与全部 ADC Buffer；
   - 调用 `invalidate_geometry_cache(refresh_aabb=(self.aabb_update_mode == "dynamic"))` 同步更新 `self._aabb`。
4. **Stage D（后置一致性和不变量校验）**：
   - 校验所有逐点参数、Adam moment 张量、ADC Buffer 的 `shape[0]` 严格同为新 `num_gaussians`，且 `verify_optimizer_registration()` 通过。

### 6.3 Adam State、几何模块同步与 Checkpoint 兼容策略

1. **Adam 状态维护**：
   - 新增 Gaussian：一阶矩 `exp_avg` 与二阶矩 `exp_avg_sq` 初始化为全 `0`（零动量冷启动），保留所属参数组的 `step` 标量（偏置校正同步全局步）。
   - 保留 Gaussian：严格按 `[keep_mask]` 切片延续原有的 `exp_avg` 与 `exp_avg_sq`，不清空动量。
   - 5 个 MLP 参数组：全程不裁剪、不重置。
2. **几何模块与 AABB 同步**：
   - 当前架构在 `compute_octree_positional_code()` 中无持久化 Morton 缓存，但 `self._aabb` 属于缓存式元数据。`invalidate_geometry_cache(refresh_aabb=True)` 在 `aabb_update_mode == "dynamic"` 下于每次增密/剪枝后立即从新 `self._xyz` 重算 `self._aabb`，防止紧随其后的 `save_checkpoint()` 序列化过期 AABB，同时保证在 `octree` 模式下新增点（可能采样出旧 AABB 外）下一前向零越界错误。
   - **重申禁止边界**：`append_gaussians` / `prune_gaussians` / `invalidate_geometry_cache` **绝对不修改 `_xyz` 执行坐标量化、体素去重或 Occupancy Octree 构建**。
3. **动态模型 Checkpoint 格式兼容性**：
   - 在 `capture()` / `restore()` 中新增可选顶部字典字段 `"adc_state"`（包含 7 个 ADC Buffer + `gaussian_id` + `next_gaussian_id`）及 `"stage_config"`。
   - 向后兼容策略：保留 `FORMAT_NAME = "smol_gs_abstract_gaussian"`，支持加载 Step 3/4 生成的无 `"adc_state"` 的 `FORMAT_VERSION = 3` 检查点（恢复后自动调用 `init_adc_state()` 并提示）；升级/写入时可设为 `FORMAT_VERSION = 4`（同时 `restore` 接受 `{3, 4}`，继续严格拒绝 `v2` 与 HAC++ tuple）。

---

## 7. 五阶段训练调度

### 7.1 统一 `global_step` 区间语义与五阶段配置表

约定训练主循环迭代索引为 0-based `global_step`（左闭右开区间 `[start, end)`，共 35,000 步或前阶段 20,000 步）；UI/日志打印可使用 `step_1based = global_step + 1`：

| Stage ID | 阶段名称 | `global_step` 区间 | 光度损失 | Densification | Pruning | Opacity Reg ($\mathcal{L}_o$) | NLL 损失 ($\mathcal{L}_{\mathrm{NLL}}$) | 坐标离散化 | `retain_grad` | Step 5 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1** | `warmup` | `[0, 500)` | 开启 | 关闭 | 关闭 | 关闭 ($\lambda_o=0$) | 关闭 ($\lambda_q=0$) | 关闭 | 关闭 | **完整实现** |
| **2** | `densification` | `[500, 15000)` | 开启 | **开启** ($\tau_g=2\times 10^{-4}$) | **开启** ($\tau_o=0.005$ & 不可见) | 关闭 ($\lambda_o=0$) | 关闭 ($\lambda_q=0$) | 关闭 | **开启** | **完整实现** |
| **3** | `compaction` | `[15000, 20000)` | 开启 | 关闭 | **开启** ($\tau_o=0.005$ & 不可见) | **开启** ($\lambda_o=3\times 10^{-7}$) | 关闭 ($\lambda_q=0$) | 关闭 | 关闭 | **完整实现** |
| **4** | `feature_compression` | `[20000, 30000)` | 开启 | 关闭 | 关闭 | 关闭 | **开启** ($\lambda_q=5\times 10^{-4}$) | 关闭 | 关闭 | **仅预留接口** |
| **5** | `coordinate_compression` | `[30000, 35000)` | 开启 | 关闭 | 关闭 | 关闭 | **开启** ($\lambda_q=5\times 10^{-4}$) | **开启** | 关闭 | **仅预留接口** |

### 7.2 增密/剪枝频率、阶段边界动作与后两阶段接口保护

1. **ADC 执行频率（待审查初始工程配置，非官方参数）**：
   - 默认 `adc_interval = 100`。
   - 触发条件：`stage.enable_adc and ((global_step + 1) % adc_interval == 0)`。
   - 具体覆盖：在 Stage 2 `[500, 15000)` 期间，第 `599, 699, ..., 14999` 步（即 1-based 第 `600, 700, ..., 15000` 步）共执行 145 次“剪枝 + 增密”；在 Stage 3 `[15000, 20000)` 期间，第 `15099, ..., 19999` 步（1-based 第 `15100, ..., 20000` 步）共执行 50 次“仅剪枝”。
2. **阶段切换边界衔接**：
   - `global_step == 500`：进入 Stage 2，确保统计 Buffer 为干净零态，开始收集统计。
   - `global_step == 15000`：进入 Stage 3，关闭 Densification 与 `retain_grad`，`grad_accum/grad_count` 在 14999 步刚被结算清零（若自定义区间未对齐则强制清理），`consecutive_invisible_steps` 与 `observation_steps` 跨阶段连续保持。
   - `global_step == 20000`：离开 Stage 3，停止 ADC 统计并清理/释放不再需要的活跃阶段瞬态缓存（若不再保存统计可保留或清零）。
3. **Learning Rate Scheduler 对齐**：全程按 Eq. (9) 对 `global_step` 使用 $I = 30,000$（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L577-L589)），当 `global_step >= 30000` 时自动固定在 $\eta_{\text{end}}$。
4. **Stage 4 / 5 接口预留与防冒充保护**：
   - 设计 `CompressionStageHooks`（包含 `compute_rate_loss(...)`、`quantize_and_compress_coordinates(...)` 协议）与 `SmolStageScheduler.validate_runnable(max_iterations, compression_hooks)`。
   - 当训练总步数 `iterations <= 20000`（Step 5 验收范围）时正常完成 Stage 1–3；若用户配置 `iterations > 20000` 且未提供真实 `compression_hooks`，**启动前即刻抛出 `NotImplementedError`**，严禁以静默 `pass` 冒充压缩训练完成。

---

## 8. 文件级修改计划（供后续实现子任务使用）

| 目标文件 | 操作类型 | 计划修改内容与边界 | 保护原则 |
| --- | --- | --- | --- |
| `utils/smol_adc.py` | **新建** | 定义 `SmolADCConfig`、`SmolStageSpec`、`SmolStageScheduler`、`build_rotation_matrices`、`sample_new_centers_from_covariance`、`compute_full_opacity_regularization`、`CompressionStageHooks` 与 `run_adc_step`。 | 独立纯 Smol-GS 模块，不引入任何 HAC++ 依赖。 |
| [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | **修改** | 添加 ADC Buffer 注册、实现原子化 `init_adc_state` / `update_gaussian_statistics` / `append_gaussians` / `prune_gaussians` / `reset_adc_window_statistics` / `invalidate_geometry_cache`，加固 `_update_optimizer_tensor`，扩展 `capture` / `restore` 支持 `adc_state`（兼容 v3/v4）。 | 不修改 5 个 MLP 定义与现有几何接口语义。 |
| [scene/smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py) | **不修改** | 通过已有公开方法 `compute_viewing_information`、`resolve_octree_embedding`、`build_augmented_feature` 与 `mlp_opacity` 供全量 $\mathcal{L}_o$ 调用。 | 严格遵守“不修改属性预测 MLP 数学结构”红线。 |
| [gaussian_renderer/smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) | **微调** | 在 `decode_abstract_gaussians` / `render_smol` 中新增可选参数 `return_octree_code: bool = False`，使 Stage 3 `use_prefilter=True` 时无需重复调用 Morton 编码。 | 默认值保持 `False`，100% 向后兼容已有测试。 |
| [arguments/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py) | **修改** | 在 `OptimizationParams` 中增加 `smol_adc_interval`、`smol_grad_space`、`smol_densify_grad_threshold`、`smol_prune_opacity_threshold`、`smol_lambda_opacity`、`smol_min_grad_obs`、`smol_min_opacity_obs`、`smol_invisible_epoch_factor`、`smol_min_invisible_steps`、`smol_opacity_reg_chunk_size`、`smol_warmup_until`、`smol_densify_until`、`smol_compaction_until` 等参数。 | 保留全部原始 HAC++ 参数名与默认值不动。 |
| [scene/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py) 与 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py) | **修改** | 接通 `--representation smol` 分支（构造 `SmolGaussianModel`、执行 Stage 1–3 训练循环、阶段日志与 Checkpoint 存取），保留 `--representation hac`（默认）与已有可运行链路零回归。 | 不碰 `scene/gaussian_model.py`、`gaussian_renderer/__init__.py`、`submodules/*`。 |
| `tests/test_smol_adc.py`、`tests/test_smol_stage_training.py`、`tests/verify_step5_real_scene.py` | **新建** | 覆盖单元测试、调度边界测试与 `tandt/truck` 前 20k 步完整 Stage 1–3 训练验证脚本。 | 独立测试目录验证，无虚假断言。 |

---

## 9. 单元测试与端到端验证方案

1. **统计 Buffer 与计算图隔离单测（`test_statistics_and_autograd_isolation`）**：
   - 构造可控微场景，跑 3 步渲染+反传，验证 `grad_accum/count`、`opacity_accum/count`、`visibility_count` 仅在可见索引更新，`consecutive_invisible_steps` 对不可见点自增、对可见点清零，`observation_steps` 单调递增，且全部统计张量 `requires_grad is False`、无计算图挂接。
2. **协方差采样分布统计验证（`test_covariance_sampling_statistics`）**：
   - 固定已知父坐标 $\mathbf{x}$、已知旋转四元数 $\mathbf{r}$ 与不等轴实际尺度 $\mathbf{s}^*$（且刻意令 `scaling_controller` $\mathbf{s} = 10 \cdot \mathbf{s}^*$），执行 20,000 次采样；断言样本均值逼近 $\mathbf{x}$（误差 $< 0.02$）、样本协方差矩阵逼近 $\mathbf{R}\mathbf{S}\mathbf{S}^\top\mathbf{R}^\top$（相对误差 $< 5\%$）而远小于以 $\mathbf{s}$ 构造的协方差，并验证 `_feature` 严格等于父特征。
3. **剪枝规则与 5 大边界测试（`test_pruning_rules_and_edge_cases`）**：
   - 验证：从未观察点（`opacity_count=0`）不因低透明度被删；新点（年龄 $< T_{\text{invis}}$）不受不可见删；同时满足增密与剪枝条件时只删不克隆；全部被标记剪枝时安全保底至 `min_num_gaussians = 1` 并记录警告。
4. **Opacity Regularization 精确一致性测试（`test_opacity_reg_prefilter_equivalence`）**：
   - 同一模型与相机下，对比 `use_prefilter=False`（`render_pkg["opacity"].sum()`）与 `use_prefilter=True`（可见复用 + 分块补算 `unseen_mask`）的 $\mathcal{L}_o$ 数值及 `_xyz.grad`、`_feature.grad`、`mlp_opacity`、`mlp_oct` 梯度，断言相对误差 $< 10^{-5}$；并验证 `opacity_reg_use_checkpoint=True` 梯度一致且不触发 `mlp_color/rotation/scaling` 梯度。
5. **动态参数与 Optimizer State 原子性测试（`test_dynamic_optimizer_atomicity`）**：
   - 执行增密与剪枝后，断言保留点 Adam `exp_avg`/`exp_avg_sq`/`step` 与切片前逐比特一致，新点动量全 0，`gaussian_id` 严格单调无重复，5 个 MLP 状态完全不动；注入含 `NaN` 的异常扩展张量，断言抛出 `ValueError` 后原参数、`optimizer.state` 与统计 Buffer 保持零变动（回滚成功）。
6. **几何模块（AABB/Morton）兼容性测试（`test_geometry_compatibility_under_adc`）**：
   - 在 `positional_encoding="octree"`、`aabb_update_mode="dynamic"` 下采样出超出原 AABB 范围的新点，验证 `invalidate_geometry_cache` 自动更新 `_aabb` 且随后 `compute_octree_positional_code` 零报错；验证全程 `_xyz` 未被量化覆写或体素去重。
7. **动态模型 Checkpoint 存取与断点续训测试（`test_dynamic_checkpoint_roundtrip`）**：
   - 在经历增密、剪枝并位于统计窗口中途（非 100 整数倍步）保存 Checkpoint，冷启动重载后校验参数、Adam 状态、7 个 ADC Buffer、`gaussian_id`、`next_gaussian_id`、`aabb` 逐比特一致，且继续训练至下一 ADC 步时与不中断训练的增密/剪枝结果一致。
8. **五阶段调度测试（`test_stage_scheduler_boundaries`）**：
   - 校验边界 `global_step in {0, 499, 500, 14999, 15000, 19999, 20000, 30000}` 各开关状态严格匹配表 7.1；校验 `iterations=30000` 未挂载压缩钩子时抛出 `NotImplementedError`。
9. **真实场景端到端验证（`tests/verify_step5_real_scene.py`）**：
   - 在 `tandt/truck` 上运行 Warm-up $\to$ Densification $\to$ Compaction 全 20,000 iterations（并先做短程冒烟测试验证阶段切换、点数先增后降、PSNR/SSIM/LPIPS 指标与原始 HAC++ 路径无回归）。

---

## 10. 论文规定与工程假设对照表

| 设计条目 | 分类属性 | 具体内容说明 |
| --- | --- | --- |
| **克隆阈值 $\tau_g = 2\times 10^{-4}$** | **论文明确规定** | Smol-GS v3 Sec. 3.5 & App. A.3。 |
| **剪枝透明度阈值 $\tau_o = 0.005$** | **论文明确规定** | Smol-GS v3 Sec. 3.5 & App. A.3。 |
| **$\mathcal{N}(\mathbf{x}, \mathbf{\Sigma})$ 采样中心、继承 $\mathbf{f}$、保留父点** | **论文明确规定** | Smol-GS v3 Sec. 3.5 & Eq. (4)，无 Split、无 Opacity Reset。 |
| **全量 $\mathcal{L}_o = \sum_{i=1}^{N} \|\mathrm{MLP}_o(\mathbf{f}_i^*)\|$** | **论文明确规定** | Smol-GS v3 Sec. 3.5, Eq. (8), Sec. 4（$\lambda_o = 3\times 10^{-7}$ for base），不得改为均值。 |
| **五阶段时间表及各阶段 $\mathcal{L}_o / \mathcal{L}_{\mathrm{NLL}}$ 开关** | **论文明确规定** | Smol-GS v3 Sec. 3.6 & Fig. 5（0–0.5k / 0.5k–15k / 15k–20k / 20k–30k / 30k–35k）。 |
| **`_scaling_controller` log-space 存储与 $\exp$ 激活** | **前序阶段工程约定** | 沿用 Step 2/3 设计（保证 $\mathbf{s} > 0$）。 |
| **坐标梯度空间选 `viewspace_points.grad[:, :2]`** | **待审查工程假设** | 对齐 3DGS/Scaffold-GS 与 $\tau_g = 2\times 10^{-4}$ 量级；保留 `"world"` 可配置分支并禁止无校准沿用阈值。 |
| **ADC 触发频率 `adc_interval = 100` 与 `0-based` 左闭右开语义** | **待审查工程假设** | 论文未公开执行间隔与端点开闭；采用 100 步默认配置。 |
| **采样协方差使用当前触发步相机解码的 $(\mathbf{R}, \mathbf{s}^*)$** | **待审查工程假设** | 论文未指定视角相关协方差的相机来源；方案 A 最简且严格遵循 Eq. (4)。 |
| **新克隆点 `_scaling_controller` 直接继承父点** | **待审查工程假设** | 论文未公开新点 $\mathbf{s}$ 初始化；不引入 3DGS 尺度缩小系数。 |
| **最小观察次数（$m_{\text{grad}}=1$, $m_{\text{opa}}=5$）与跨窗口均值** | **待审查工程假设** | 论文未公开观测样本下限；禁止将未观测点透明度视为 0。 |
| **持续不可见阈值 $T_{\text{invis}} = \max(2 N_{\text{cam}}, 500)$ 与新点保护期** | **待审查工程假设** | 论文未公开不可见代理指标与窗口长度；以 `radii > 0` 与双轮相机遍历作为可解释代理。 |
| **结构变更安排在 `optimizer.step()` + `zero_grad()` 之后** | **待审查工程假设** | 避免替换 `nn.Parameter` 导致的 `.grad=None` 当步跳过更新。 |
| **`use_prefilter=True` 时对未见子集分块补算 `mlp_opacity`** | **待审查工程假设** | 在加速渲染同时保证数学上 100% 等价于全量 $N$ 点求和 $\mathcal{L}_o$。 |
| **全删保底 `min_num_gaussians = 1`** | **工程安全护栏** | 仅防 `N == 0` 运行时崩溃，带警告日志，不声称为论文算法。 |
| **Checkpoint 扩展 `adc_state`（支持 v3/v4）** | **待审查工程假设** | 支持统计窗口中途断点续训，同时保持对 Step 3/4 检查点向后兼容。 |
