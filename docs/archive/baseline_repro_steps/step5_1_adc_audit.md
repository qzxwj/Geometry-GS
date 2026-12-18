# Step 5.1：Adaptive Density Control（ADC）与分阶段训练源码审计报告

> **审计边界声明**：本报告严格限定为源码阅读、论文分析与差异审计，**未修改任何业务源码**（`scene/`、`gaussian_renderer/`、`train.py`、`arguments/`、`utils/`、`tests/`、`submodules/` 保持只读）。文中所有结论均严格区分**论文明确规定（Smol-GS v3 `arXiv:2512.00850v3`）**、**现有代码行为**与**工程假设 / 论文未公开细节**，不将 Vanilla 3DGS 或 HAC++ 默认行为视为 Smol-GS 官方规则。

---

## 0. 项目基线状态与前四步完成度核查

### 0.1 Git 仓库状态

- **Branch**：`main`（tracks `origin/main`，领先 `3` 个提交）
- **HEAD Commit**：`f51302c89f026a6edf50e2256d9ca918c06a7457`（`Step 4.1-4.6: Implement Smol-GS geometry quantization, octree positional encoding, voxel deduplication, and occupancy-octree Huffman codec`）
- **Working Tree**：无已修改或已暂存的源码文件，工作区仅存在未跟踪的 `__pycache__/` 与验证输出目录 `outputs/`。

### 0.2 前四步设计文档与验收报告核查

| 阶段 | 核查文档 | 核查结论 |
| --- | --- | --- |
| Step 2 | [step2_1_hac_architecture.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step2_1_hac_architecture.md)、[step2_2_refactor_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step2_2_refactor_design.md) | 确认完成 Anchor-Offset 剥离，确立独立 Abstract Gaussian 参数表示与 log-space `_scaling_controller` 工程约定。 |
| Step 3 | [step3_1_decoder_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_1_decoder_audit.md)–[step3_5_optimizer_and_checkpoint.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_5_optimizer_and_checkpoint.md) | 确认完成正式 5-MLP `SmolAttributeDecoder`、`smol_renderer.py` 1-to-1 渲染链路、8 组 Adam 注册、Eq. (9) 调度及 `FORMAT_VERSION = 3` Checkpoint 存取（含 Step 5 恢复后连续训练测试，22 项单测通过）。 |
| Step 4 | [step4_1_geometry_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_1_geometry_audit.md)–[step4_6_geometry_codec.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_6_geometry_codec.md) | 确认完成非对称 `SmolAABB`、`float64` 量化/反量化、`int64` Morton 编码与实时 `octree_code`（`[N, 3R]`）接入 `mlp_oct`、体素冲突去重快照 `SmolGeometrySnapshot` 及 `SMOLGEO1` Occupancy-Octree Huffman 编解码器（46 项单测通过）。 |

### 0.3 当前独立 Abstract Gaussian 表示、训练数量、Optimizer 与 Checkpoint 状态

1. **当前独立 Abstract Gaussian 参数表示**（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L54-L169), [L322-L435](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L322-L435)）：
   - `self._xyz`：`nn.Parameter`，shape `[N, 3]`，`float32`，连续世界坐标，由 SfM 点云直接初始化。
   - `self._feature`：`nn.Parameter`，shape `[N, feat_dim]`（默认 `feat_dim = 8`），`float32`，当前以零均值正态分布 `N(0, 0.01^2)` 随机初始化（工程假设）。
   - `self._scaling_controller`：`nn.Parameter`，shape `[N, 3]`，`float32`，log-space 存储（工程假设），由 `distCUDA2` 最近邻平方距离的平方根取 `torch.log` 初始化，前向通过 `get_scaling_controller = torch.exp(self._scaling_controller)` 严格保证 $\mathbf{s} > 0$。
   - `self.attribute_decoder`（`SmolAttributeDecoder`，[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L188-L299)）：包含 5 个独立 3 层 Linear MLP（`mlp_opacity`, `mlp_color`, `mlp_rotation`, `mlp_scaling`, `mlp_oct`），由只读 `@property` 代理暴露。
2. **当前训练期间 Gaussian 数量状态**：**严格固定为初始 SfM 点数 $N$**。`SmolGaussianModel` 当前不包含任何 ADC 统计 Buffer（无梯度/透明度/可见性累积张量）与 `densify`/`prune` 业务方法；主入口 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L85-L237) 尚未接入 `--representation smol`，真实场景验证脚本（如 [verify_step4_4_real_scene.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step4_4_real_scene.py#L91)）显式断言 `model.num_gaussians == initial_n`。
3. **已剥离/关闭的 HAC++ 密度控制模块**：`SmolGaussianModel` 已彻底移除 Anchor-Offset 全部参数（`_anchor`, `_offset`, `_mask`, `_anchor_feat`, 6D `_scaling`, `_rotation`, `_opacity`）、统计 Buffer（`opacity_accum`, `offset_gradient_accum`, `offset_denom`, `anchor_demon`, `max_radii2D`）及操作方法（`training_statis`, `anchor_growing`, `adjust_anchor`, `prune_anchor`, `_prune_anchor_optimizer`）；且 `verify_optimizer_registration()`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L543-L576)）与 `load_abstract_ply()`（[L1018-L1031](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L1018-L1031)）主动拦截旧组名与旧 PLY 前缀。原始 HAC++ 代码路径保持未修改且可运行。
4. **当前 Optimizer 参数组与 Checkpoint 格式**：
   - Optimizer（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L436-L541)）：8 个参数组（`"xyz"`, `"feature"`, `"scaling_controller"`, `"mlp_opacity"`, `"mlp_color"`, `"mlp_rotation"`, `"mlp_scaling"`, `"mlp_oct"`），共 33 个可训练 `nn.Parameter`，使用 `torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)` 与 Eq. (9) 指数学习率调度（`max_steps = 30,000`，`lr_delay_steps = 0`，`lr_delay_mult = 1.0`）。
   - Checkpoint（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L738-L922)）：版本化 `dict`（`FORMAT_NAME = "smol_gs_abstract_gaussian"`, `FORMAT_VERSION = 3`, `DECODER_VERSION = "smol_gs_v3_step3"`），保存 `iteration`、`config`、`lr_configs`、`optimizer_hyperparams`、`params`（`xyz`, `feature`, `scaling_controller`）、`mlp_state_dicts`、`optimizer`、`spatial_lr_scale` 与 `aabb`；严格拒绝 HAC++ tuple 和 Step 2 `format_version=2`。当前版本尚不包含 ADC 统计量与训练阶段状态字段。

---

## 1. 论文 ADC 规范（Smol-GS v3 `arXiv:2512.00850v3`）

根据 Smol-GS v3 原文（Section 3.3、3.5、3.6、4 及 Appendix A.1–A.4、B.1），逐项提取论文明确规定如下，并显式标出论文未公开之处：

| 规范条目 | 论文依据位置 | 论文明确规定 | 论文未公开 / 需注意边界 |
| --- | --- | --- | --- |
| **SfM 初始化** | Sec. 3.5；Sec. 3.6(1) | 跟随 3DGS [1]，坐标 $\mathbf{x}$ 与尺度控制器 $\mathbf{s}$ 由 SfM 点云 [23] 初始化；抽象特征 $\mathbf{f}$ 随机初始化。 | 未给出 $\mathbf{f}$ 的随机分布参数，亦未写出 $\mathbf{s}$ 的具体公式（是否用 3DGS `distCUDA2` 与是否存 log-space）。 |
| **坐标梯度驱动增密** | Sec. 3.5；App. A.3 | 引用 Scaffold-GS [21]：坐标梯度幅值高于阈值 $\tau_g$ 的 splat 被**克隆（cloned）**为新 splat；App. A.3 规定 $\tau_g = 2 \times 10^{-4}$。 | **未包含 Split**，也无 HAC++/Scaffold-GS 的体素网格 `anchor_growing`。梯度具体所在空间（投影 2D 梯度 vs 世界 3D 梯度）及统计窗口长度未写明。 |
| **新中心采样分布** | Sec. 3.5；Sec. 3.3 Eq. (4) | 新 splat 的坐标从父 splat 对应的 3D 高斯分布采样：$\mathbf{x}_{\text{new}} \sim \mathcal{N}(\mathbf{x}, \mathbf{\Sigma})$，其中 $\mathbf{\Sigma} = \mathbf{R}\mathbf{S}\mathbf{S}^\top\mathbf{R}^\top$（Eq. 4）。 | 因 $\mathbf{R}$（由 $\mathrm{MLP}_r(\mathbf{f}^*)$）和 $\mathbf{S}$（由 $\mathbf{s} \odot \sigma(\mathrm{MLP}_s(\mathbf{f}^*))$）依赖当前相机视角 $\mathbf{x}_c$，论文未说明采样时使用哪一视角（或如何确定视角无关 $\mathbf{\Sigma}$）以及单个父点克隆个数。 |
| **新 Abstract Feature 初始化** | Sec. 3.5 | 新 splat 直接继承父 splat 的抽象特征：$\mathbf{f}_{\text{new}} = \mathbf{f}_{\text{parent}}$。 | 无未公开歧义。 |
| **Scaling Controller 初始化** | Sec. 3.5 | 仅初始化段提及 SfM 初始化 $\mathbf{s}$。 | **完全未公开**克隆时新 splat 的 $\mathbf{s}_{\text{new}}$ 如何设置（直接继承父 $\mathbf{s}$、按比例缩小还是近邻重算）。 |
| **平均透明度剪枝** | Sec. 3.5；App. A.3 | 当单个 splat 的**平均透明度**低于 $\tau_o = 0.005$ 时被剪枝（Densification 与 Compaction 阶段均使用 $\tau_o = 0.005$）。 | 未明确计算平均透明度的观测集合（全部训练步 vs 仅进入视锥/光栅化的观测步）、最小观测次数阈值及统计窗口重置周期。 |
| **持续不可见剪枝** | Sec. 3.5 | 当单个 splat "remains consistently invisible" 时被剪枝。 | 未定义"不可见"的具体代理指标（视锥外 vs `radii == 0` vs 零像素贡献）及"持续"的步数/窗口阈值；**不可直接套用 HAC++ 的逆向逻辑**（见第 3.3 节）。 |
| **Opacity Regularization** | Sec. 3.5；Sec. 3.6 Eq. (8)；Sec. 4；App. A.4；App. B.1 Table A9 | $\mathcal{L}_o = \sum_{i=1}^{N} \|\mathrm{MLP}_o(\mathbf{f}_i^*)\|$（对**全部 $N$ 个 splats 求和**）；仅在 Stage (3) Compaction（15k–20k）启用（$\lambda_o > 0$）。变体权重：`Smol-GS-base` $\lambda_o = 3 \times 10^{-7}$，`Smol-GS-small` $4 \times 10^{-7}$，`Smol-GS-large` $1 \times 10^{-7}$；Table A9 消融 $\{1,2,3,4,5\}\times 10^{-7}$。 | 因为 $\mathbf{f}_i^*$ 依赖当前训练相机 $\mathbf{x}_c$（Eq. 2），$\mathcal{L}_o$ 在单步迭代中需以当前视角为条件计算全量 $N$ 个点的预测透明度；当启用视锥预筛加速渲染时二者存在工程接口冲突（见第 6 节）。 |
| **基础代码声明与非官方规则隔离** | Sec. 4；App. A.1 | 实现基于 Inria 3DGS [1] 代码库与 HAC [3] 算术/Hash 编码模块。 | 论文**从未提及** Split、Opacity Reset、大尺度世界坐标剪枝、`scaling_reg` 或 Anchor Growing，不得将 3DGS / HAC++ 的默认启发式直接当作 Smol-GS 官方规则。 |

### 1.1 五阶段训练时间表与各阶段功能/损失开关（Sec. 3.6, Fig. 5, Eq. 8, App. A.2–A.4）

论文优化总目标（Eq. 8）为：
$$\mathcal{L} = (1 - \lambda_s)\mathcal{L}_1 + \lambda_s\mathcal{L}_s + \lambda_o\mathcal{L}_o + \lambda_q\left[\mathcal{L}_{\mathrm{NLL}}(\mathbf{f}) + \mathcal{L}_{\mathrm{NLL}}(\mathbf{s})\right]$$
默认超参数（App. A.4 / Sec. 4）：$\lambda_s = 0.2$，$\lambda_o = 3 \times 10^{-7}$（base），$\lambda_q = 5 \times 10^{-4}$，LR 指数衰减周期 $I = 30,000$（Eq. 9 & Table A5；第 30k–35k 步处于 $t = \mathrm{clamp}(i/I, 0, 1) = 1$ 的 $\eta_{\text{end}}$ 平台期）。

| 阶段 | 迭代区间 | 光度损失 $\mathcal{L}_1, \mathcal{L}_s$ | Densification ($\tau_g=2\times 10^{-4}$) | Pruning ($\tau_o=0.005$ & 不可见) | Opacity Reg ($\lambda_o\mathcal{L}_o$) | 特征/尺度 NLL ($\lambda_q\mathcal{L}_{\mathrm{NLL}}$) | 坐标量化 & Octree 压缩 | Step 5 范围状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **(1) Warm-up** | `0 – 500` | 启用 | 关闭 | 关闭 | 关闭（$\lambda_o=0$） | 关闭（$\lambda_q=0$） | 关闭 | **完整实现并验收** |
| **(2) Densification** | `500 – 15,000` | 启用 | **启用** | **启用** | 关闭（$\lambda_o=0$） | 关闭（$\lambda_q=0$） | 关闭 | **完整实现并验收** |
| **(3) Compaction** | `15,000 – 20,000` | 启用 | 关闭 | **启用** | **启用**（$\lambda_o > 0$） | 关闭（$\lambda_q=0$） | 关闭 | **完整实现并验收** |
| **(4) Feature Compression** | `20,000 – 30,000` | 启用 | 关闭 | 关闭 | 关闭（$\lambda_o=0$） | **启用**（$\lambda_q > 0$） | 关闭 | **仅预留接口** |
| **(5) Coordinate Compression** | `30,000 – 35,000` | 启用 | 关闭 | 关闭 | 关闭（$\lambda_o=0$） | **启用**（$\lambda_q > 0$） | **启用** | **仅预留接口** |

> 注：论文 Sec. 3.6 未明写各阶段端点（例如 `500`、`15,000`、`20,000`）是闭区间还是半开区间，需要在 Step 5.2 设计中明确边界约定并保持无重叠、无遗漏衔接。

---

## 2. 当前 Smol-GS 训练数据流

当前仓库中 Smol-GS 尚未接入 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py)，正式前向与短程优化由 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py)、[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py)、[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) 与验证脚本（如 [verify_step4_4_real_scene.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step4_4_real_scene.py#L60-L85)）构成：

```text
model.update_learning_rate(step)
  └─> render_smol(cam, model, pipe, bg_color, use_prefilter=False, retain_grad=False)
        ├─ [可选] prefilter_abstract_gaussians -> visible_mask [N] (bool)
        └─ decode_abstract_gaussians(...)
              ├─ [若 mode=='octree_code'] compute_octree_positional_code() -> octree_code [N, 3R] (no_grad, 全局 AABB)
              ├─ 按 visible_mask 1-to-1 切片 -> xyz_vis [M, 3], feat_vis [M, 8], s_ctrl_vis [M, 3], octree_code_vis [M, 48]
              └─ attribute_decoder.decode_attributes(...) -> colors [M, 3], opacity [M, 1], scales [M, 3], rotations [M, 4]
        └─ GaussianRasterizer(...) -> rendered_image [3, H, W], radii [M]
  └─> loss = (1 - 0.2) * l1_loss(img, gt) + 0.2 * (1 - ssim(img, gt))
  └─> loss.backward()
  └─> model.optimizer.step()
  └─> model.optimizer.zero_grad(set_to_none=True)
```

**当前缺失环节**：
1. [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py) 与 [scene/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py) 未支持 `--representation smol`。
2. `render_smol()` 默认 `retain_grad=False`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L292)），且默认 `use_prefilter=False`。
3. 无逐 Gaussian 的梯度、透明度、可见性/不可见性统计 Buffer 及更新方法。
4. 无 Densification、Pruning、Opacity Regularization 与五阶段训练调度器。

---

## 3. 原始 HAC++ 密度控制实现与数据流审计

### 3.1 原始 HAC++ 完整数据流（源码定位）

| 步骤 | 源码位置 | 输入（含 Shape） | 输出 / 副作用（含 Shape） | 调用时机 |
| --- | --- | --- | --- | --- |
| 1. 预筛 | [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L149)；[gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L287-L342) `prefilter_voxel` | `pc.get_anchor [N_anc, 3]`, `pc.get_scaling[:, :3] [N_anc, 3]`, `pc.get_rotation [N_anc, 4]` | `voxel_visible_mask [N_anc]` (`radii_pure > 0`) | 每步渲染前 |
| 2. 神经生成 | [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L25-L209) `generate_neural_gaussians` | 可见 Anchor 参数 `[N_vis, ...]`；`n_offsets = K (10)` | `neural_opacity [N_vis*K, 1]`；`mask = neural_opacity > 0 [N_vis*K]`；`xyz/color/opacity/scaling/rot [N_pos, ...]`（已乘 `binary_grid_masks`） | `render()` 内 |
| 3. 光栅化 | [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L150-L152)；[gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L212-L284) `render` | `xyz [N_pos, 3]`；`screenspace_points [N_pos, 3]`（`retain_grad=True` 当 `iter < update_until`） | `rendered_image [3, H, W]`、`radii [N_pos]`、`visibility_filter = radii > 0 [N_pos]` | 每步训练 |
| 4. 损失反传 | [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L177-L188) | `image`, `gt_image`, `scaling`, `bit_per_param` | 除 `Ll1` 与 `ssim_loss` 外，叠加 `0.01 * scaling.prod(dim=1).mean()` 与 `lmbda * rate_loss`，执行 `loss.backward()` | 每步训练 |
| 5. 统计累积 | [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L213-L215)；[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L855-L872) `training_statis` | `viewspace_point_tensor`, `opacity (neural_opacity)`, `update_filter (radii>0)`, `offset_selection_mask`, `anchor_visible_mask` | 更新 Anchor 级 `opacity_accum`, `anchor_demon` 与 Offset 级 `offset_gradient_accum`, `offset_denom` | `500 < iter < 15000`；**在 `backward()` 后、`optimizer.step()` 前** |
| 6. 增密剪枝 | [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L216-L219)；[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L906-L1065) `adjust_anchor` | 统计 Buffer + 参数 + Adam 状态 | 调用 `anchor_growing` 与 `prune_anchor`；重置/拼接/裁剪统计 Buffer | `1500 < iter < 15000` 且 `iter % 100 == 0` 且 `iter not in [3000, 4000)`；**在 `optimizer.step()` 前** |
| 7. 优化器步 | [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L226-L228) | 全部注册参数与 `.grad` | `optimizer.step()` + `optimizer.zero_grad(set_to_none=True)` | 每步末尾 |
| 8. 统计释放 | [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L220-L224) | `opacity_accum`, `offset_gradient_accum`, `offset_denom` | `del` 统计 Buffer 并清空 CUDA 缓存 | `iter == 15000` |

### 3.2 Anchor 级 vs Offset 级统计与原始实现细节

1. **Anchor 级统计**（Shape `[N_anchor, 1]`，[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L597-L601), [L856-L861](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L856-L861)）：
   - `opacity_accum[anchor_visible_mask] += temp_opacity.sum(dim=1, keepdim=True)`：先将 `neural_opacity [N_vis*K]` 的负值置 0，按每 Anchor 的 `K=10` 个 Offset 求和后累加。
   - `anchor_demon[anchor_visible_mask] += 1`：记录 Anchor 通过 `prefilter_voxel` 的次数（注意**不是**实际 `radii > 0` 的渲染次数）。
2. **Offset 级统计**（Shape `[N_anchor * K, 1]`，[L863-L872](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L863-L872)）：
   - 通过三级掩码映射 `anchor_visible_mask [N_anc]` $\to$ 展开 `N_vis * K` $\to$ `offset_selection_mask [N_vis * K]` $\to$ `update_filter [N_pos]` 生成 `combined_mask [N_anc * K]`。
   - 累加 `torch.norm(viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True)` 到 `offset_gradient_accum[combined_mask]`，并令 `offset_denom[combined_mask] += 1`。
3. **原始 `adjust_anchor` 与 `anchor_growing` 的关键行为与隐患**（[L920-L1065](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L920-L1065)）：
   - **体素多尺度增长**：`anchor_growing` 计算 `grads = offset_gradient_accum / offset_denom` 的范数，在 `update_depth=3` 层级体素网格上以递减尺度 `cur_size = voxel_size * (16 // 4**i)`、递增阈值 `threshold * 2**i` 与随机掩码 `rand > 0.5**(i+1)` 筛选候选 Offset 位置，去重后用 `scatter_max` 聚合父特征并生成新 Anchor，初始化 `_offset = 0`、`_mask = 1`。
   - **剪枝条件与不可见缺陷**：[L1034-L1036](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1034-L1036) 定义 `prune_mask = (opacity_accum < min_opacity * anchor_demon) & (anchor_demon > check_interval * success_threshold)`（默认 `80`）。因此**`anchor_demon == 0` 的持续不可见 Anchor 永远不满足 `anchor_demon > 80`，在原代码中不会被剪枝**。
   - **隐蔽副作用与源码 Bug**：`_prune_anchor_optimizer`（[L888-L900](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L888-L900)）在剪枝后会硬性截断 `scaling[:, 3:] = min(scaling[:, 3:], 0.05)`；`adjust_anchor` L1023/1029 用 `dtype=torch.int32` 填充浮点统计 Buffer；`train.py:L220-224` 漏删 `self.anchor_demon`；`gaussian_model.py:L436` `capture()` 引用了未定义的 `self.denom`；`self.max_radii2D` 只初始化和清零但从未参与逻辑。

### 3.3 为何原始统计与更新方法不适用于独立 Abstract Gaussian

| 原始 HAC++ 机制 | 不适用于 Smol-GS 独立 Abstract Gaussian 的原因 |
| --- | --- |
| `offset_gradient_accum/denom [N*K, 1]` 与 `combined_mask` | Smol-GS 无 Anchor-Offset 分层，无 `K=10` 扩展，不存在 `[N]` 与 `[N*K]` 之间的掩码映射。 |
| `opacity_accum` 对 `K` 个 Offset 截零求和 | Smol-GS 每个 Gaussian 只有 1 个预测透明度 $o_i = \|\mathrm{MLP}_o(\mathbf{f}_i^*)\| \ge 0$，无需也不可对 $K$ 求和或截负。 |
| `anchor_growing` 网格量化 + `scatter_max` | Smol-GS Sec. 3.5 明确规定按父 Gaussian 协方差 $\mathcal{N}(\mathbf{x}, \mathbf{\Sigma})$ 采样新中心并直接继承父 $\mathbf{f}$，而非体素圆整去重生成新 Anchor。 |
| `anchors_mask = anchor_demon > 80` 门控剪枝 | 会导致持续不可见点（`visible_count == 0`）永久逃脱剪枝，直接违背 Smol-GS Sec. 3.5 的"持续不可见剪枝"规范。 |
| `_prune_anchor_optimizer` 截断 `scales[:, 3:] > 0.05` | `SmolGaussianModel` 的 `_scaling_controller` 是 log-space 的 3 维向量，没有第 3 维以后的切片，不可套用。 |
| `train.py` 跳过 `[3000, 4000)` 与 `scaling_reg` | HAC++ 专有机制（3000 步起加均匀噪声需要稳定期；`scaling_reg` 是 HAC++ 正则项），Smol-GS Eq. (8) 不包含这两项。 |

---

## 4. 可复用代码清单与必须重构代码清单

### 4.1 可直接复用（或参考）的模块

| 模块 / 符号 | 位置 | 复用方式 |
| --- | --- | --- |
| `SmolAttributeDecoder`（5 MLP 及 `decode_attributes`） | [smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L188-L600) | 原样复用（符合禁止修改属性预测 MLP 约束）。 |
| `SmolAABB`, `compute_aabb`, `xyz_to_octree_binary_code` | [smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L129-L862) | 原样复用（位置编码实时计算与全局 AABB）。 |
| `render_smol`, `decode_abstract_gaussians`, `prefilter_abstract_gaussians` | [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L61-L416) | 渲染主干直接复用（`render_smol` 需在训练端传入 `retain_grad` 并按需补充统计接口或返回字段检查）。 |
| `SmolGaussianModel` 8 组 Optimizer 与 `verify_optimizer_registration` | [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L436-L576) | 直接复用参数组划分与 Eq. (9) 调度框架。 |
| `l1_loss`, `ssim`, `get_expon_lr_func`, `build_rotation` | [loss_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/loss_utils.py#L17-L64)；[general_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/general_utils.py#L29-L100) | 直接复用光度损失、LR 调度与四元数转旋转矩阵函数。 |
| `Scene`, `Camera`, `ModelParams`, `OptimizationParams` | [scene/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py)；[arguments/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py) | 保留原参数结构并按需扩展 Smol-GS Stage/ADC 参数及 `--representation smol` 分支。 |

### 4.2 需加固后复用的模块

| 模块 / 符号 | 位置 | 需加固原因 |
| --- | --- | --- |
| `_update_optimizer_tensor`, `cat_tensors_to_optimizer`, `prune_tensors_in_optimizer`, `replace_tensor_to_optimizer` | [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L634-L717) | 需增加全量一致性预检、`N == 0` 保护、Adam `step` tensor 深拷贝，以及同步更新动态统计 Buffer 与 AABB。 |
| `capture()`, `restore()`, `save_checkpoint()`, `load_checkpoint()` | [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L738-L932) | 需扩展持久化与恢复 ADC 统计 Buffer 与 Stage 状态（建议在保持向后兼容的前提下升级/兼容校验）。 |

### 4.3 必须全新设计/重构或严禁复用的模块

| 目标任务 | 状态 | 说明 |
| --- | --- | --- |
| 1-to-1 坐标梯度 / 透明度 / 可见性统计模块 | **必须新建** | 在 `SmolGaussianModel` 中以 `[N, ...]` 对齐独立 Abstract Gaussian，不经过任何 Offset 映射。 |
| 协方差采样克隆 Densification | **必须新建** | 计算 $\mathbf{\Sigma} = \mathbf{R}\mathbf{S}\mathbf{S}^\top\mathbf{R}^\top$ 并采样 $\mathcal{N}(\mathbf{x}, \mathbf{\Sigma})$，继承 $\mathbf{f}$（及待定 $\mathbf{s}$ 策略）。 |
| 双条件 Pruning（平均透明度 + 持续不可见） | **必须新建** | 彻底替代 HAC++ 的 `anchors_mask = anchor_demon > 80` 逻辑。 |
| 全量 $N$ 点 Opacity Regularization $\mathcal{L}_o$ | **必须新建** | 严格按 $\sum_{i=1}^{N} \|\mathrm{MLP}_o(\mathbf{f}_i^*)\|$ 计算，注意与 `use_prefilter` 的解耦。 |
| 五阶段训练调度器与 `train.py` `--representation smol` 接入 | **必须新建** | 实现 Stage 1–3 调度、Stage 4–5 接口预留、并完整保留原始 HAC++ 训练分支不回归。 |
| `scene/gaussian_model.py` 中 `training_statis` / `anchor_growing` / `adjust_anchor` / `_prune_anchor_optimizer` | **严禁复用** | 强绑定 Anchor-Offset、体素增长、尺度截断与反向可见性逻辑。 |

---

## 5. 坐标梯度定义深度对比（待审查决策项）

论文 Sec. 3.5 与 App. A.3 仅使用 "magnitude of the coordinate gradient" 与 $\tau_g = 2 \times 10^{-4}$，但未明文指定该梯度是在**投影屏幕/NDC 空间（`viewspace_points.grad`）**还是**世界空间（`_xyz.grad`）**提取。结合本仓库内置光栅化器源码（`submodules/diff-gaussian-rasterization.zip`），精确拆解二者如下：

### 5.1 源码级数学定义对比

1. **`viewspace_points.grad`（NDC 2D 投影空间均值梯度）**
   - **Tensor Shape 与来源**：[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L364-L387) 创建 `screenspace_points = zeros_like(means3d, requires_grad=True)`，传入 `rasterizer(means2D=screenspace_points, ...)`。需显式 `retain_grad=True` 才能在 `backward()` 后读取非零 `.grad`，Shape 为 `[M, 3]`（其中 `M <= N` 为送入光栅化器的点数）。
   - **精确反传公式**：依据 `diff_gaussian_rasterization/cuda_rasterizer/backward.cu`（L458–461, L544–546）：
     $$\frac{\partial \mathcal{L}_{\text{img}}}{\partial \mu_{\text{ndc}, x}} = \sum_{p \in \text{pixels}} \frac{\partial \mathcal{L}_{\text{img}}}{\partial G_p} \frac{\partial G_p}{\partial \Delta_x} \cdot (0.5 W), \qquad \frac{\partial \mathcal{L}_{\text{img}}}{\partial \mu_{\text{ndc}, y}} = \sum_{p \in \text{pixels}} \frac{\partial \mathcal{L}_{\text{img}}}{\partial G_p} \frac{\partial G_p}{\partial \Delta_y} \cdot (0.5 H)$$
     第 3 维（`z`）在 CUDA backward 中从未写入，恒为 `0`。对每个被覆盖像素执行**带符号 `atomicAdd`** 累加（非先取绝对值再求和）。
   - **分辨率尺度特性**：图像损失（`L1`、`SSIM`）按像素总数 $HW$ 取平均（$\propto 1/(HW)$）；单个 Gaussian 覆盖像素数正比于 $HW$，而单个像素权重高斯梯度 $\partial G_p / \partial x_{\text{pix}} \propto 1/\sigma_{\text{pix}} \propto 1/\sqrt{HW}$（或按线性尺度 $1/k$）与 `ddelx_dx = 0.5 W`（$\propto k$）相互抵消，因此在**等比例分辨率缩放下近似保持一阶尺度不变**，仅在纵横比或 FOV 变化时存在微弱耦合。
   - **其他损失项影响**：因为 `screenspace_points` 仅传入 `GaussianRasterizer`，**不受 $\mathcal{L}_o$、$\mathcal{L}_{\mathrm{NLL}}$ 等非图像渲染损失影响**，纯净反映光度重建误差对投影中心的驱动。

2. **`_xyz.grad`（世界空间 3D 坐标梯度）**
   - **Tensor Shape 与来源**：`SmolGaussianModel._xyz.grad`，Shape 为 `[N, 3]`，来自所有可微计算图的联合反传。
   - **精确反传路径（三条路径叠加）**：
     1. **Rasterizer 2D 均值反传**：`backward.cu` L372–387 将 `dL_dmean2D` 经透视投影矩阵 `proj` 的雅可比反传到 `dL_dmeans [M, 3]`（量级包含投影尺度因子 $\sim f / z$，随相机距离剧烈衰减）；
     2. **Rasterizer 2D 协方差雅可比反传**：`backward.cu` L250–273 计算投影雅可比 $\mathbf{J}(\mathbf{t})$ 对相机空间坐标 $\mathbf{t} = \mathbf{W}\mathbf{x}$ 的导数（即 3D 中心变化如何改变投影椭圆形状），累加进 `dL_dmeans`；
     3. **Smol-GS 特有视角解码路径**：[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L62-L108) 中 `compute_viewing_information` 计算 `delta = camera_center - xyz`、`view_distance` 与 `view_direction` 并拼入 $\mathbf{f}^*$（Eq. 2），经 `mlp_opacity`, `mlp_color`, `mlp_rotation`, `mlp_scaling` 反向注入 `_xyz.grad`！因此若启用 $\mathcal{L}_o$ 或其他依赖 $\mathbf{f}^*$ 的正则项，也会直接污染 `_xyz.grad`。注：`compute_octree_positional_code` 在 `@torch.no_grad()` 下运行，Morton 路径不会向 `_xyz.grad` 反传。
   - **尺度敏感性**：直接正比于场景世界坐标尺度倒数（同一场景整体缩放 10 倍，世界坐标梯度缩小 10 倍），且对近景/远景存在显著 $1/z$ 不均衡。

### 5.2 统计时机与 `zero_grad` / `optimizer.step` 交互

- **与 `zero_grad` 的关系**：梯度统计**必须在 `loss.backward()` 之后、`optimizer.zero_grad(set_to_none=True)` 之前**完成，否则 `.grad` 已被置 `None`。
- **与 `optimizer.step()` 的交互（关键陷阱）**：
  - 原版 HAC++ 在 `train.py:L215-L227` 中将 `adjust_anchor` 放在 `optimizer.step()` **之前**。
  - 若 Smol-GS 在 `optimizer.step()` 之前执行增密/剪枝，`cat_tensors_to_optimizer` / `prune_tensors_in_optimizer` 会构造**新的 `nn.Parameter`** 替换 `_xyz`, `_feature`, `_scaling_controller`，**新构造的 `nn.Parameter.grad` 为 `None`**！这会导致该步 `optimizer.step()` **跳过全部 $N$ 个 Gaussian 参数更新，而 5 个 MLP 参数仍正常更新**，造成单步优化不同步。
  - 反之，若在 `optimizer.step()` + `zero_grad` **之后**执行结构变更（此时统计量已在 `step()` 前采集完成），则当步所有旧点正常更新、结构变更后从下一步起全员同步训练。此调用顺序需在 Step 5.2 正式决策。

### 5.3 待审查决策摘要（不在此阶段拍板）

| 候选方案 | 数学形式 | 优点 | 风险 / 疑问 | 结论状态 |
| --- | --- | --- | --- | --- |
| **方案 A（NDC 投影梯度）** | `\|\|viewspace_points.grad[:, :2]\|\|_2`（或累积后均值） | 与 Inria 3DGS / Scaffold-GS [21] 一致；分辨率与场景尺度近似不变；不受 $\mathcal{L}_o$ 干扰；$\tau_g = 2\times 10^{-4}$ 处于同一经验量级 | 原论文仅写 "coordinate's gradient magnitude"，未明确写 "view-space" | **待 Step 5.2 审查确认** |
| **方案 B（世界空间 3D 梯度）** | `\|\|_xyz.grad\|\|_2`（或累积后均值） | 字面意义对应 $\mathbf{x}$ 的梯度 | 强烈依赖场景世界尺度与深度 $1/z$；混合视角特征反传梯度；在不同 `cameras_extent` 下固定阈值 $2\times 10^{-4}$ 难以通用 | **待 Step 5.2 审查确认** |

---

## 6. 透明度与可见性接口审计及概念辨析

### 6.1 `smol_renderer.py` 当前返回接口核查

核查 `render_smol()`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L392-L416)）返回值：

| 需求字段 | 当前是否提供 | 字段名与 Shape | 备注 |
| --- | --- | --- | --- |
| Gaussian 原始 ID（全局索引） | **已提供** | `rendered_to_abstract_idx [M]`、`visible_abstract_idx [M_vis]` | 分别映射回 `[0, N-1]`。 |
| 当前相机预测透明度 $o_i$ | **部分提供** | `opacity [M, 1]` | 仅包含进入 `decode_abstract_gaussians` 的 $M$ 个点；若 `use_prefilter=True` 则未解码的点无透明度输出。 |
| 视锥预筛可见性 | **已提供** | `visible_mask [N]`（bool） | 若 `use_prefilter=False` 则全为 `True`。 |
| Rasterizer 可见性代理与 `radii` | **已提供** | `radii [M]`（int32）、`visibility_filter [M]`（`radii > 0`） | 仅针对送入光栅化器的 $M$ 个点。 |
| 实际参与像素合成的 Gaussian ID / 贡献权重 | **未提供** | — | CUDA `forward.cu` 未输出 per-Gaussian 像素累加权重或命中标志（且不修改 CUDA Rasterizer 为约束）。 |

### 6.2 五个核心概念的严格区分（严禁混用）

| 概念 | 数学 / 代码定义 | 源码位置 | 关键区别与常见误区 |
| --- | --- | --- | --- |
| **1. 视角相关预测透明度** | $o_i(\mathbf{x}_c) = \|\mathrm{MLP}_o(\mathbf{f}_i^*)\| \in [0, 1)$ | [smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L539-L540) | 纯神经解码输出，依赖相机位置 $\mathbf{x}_c$，与是否投影到图像或是否被遮挡无关。 |
| **2. 光栅化像素 Alpha** | $\alpha_i(\mathbf{x}') = \min(0.99, o_i G_i(\mathbf{x}'))$ | `forward.cu:L430-431` | 随像素与投影中心距离衰减；当 $\alpha_i < 1/255$ 时 CUDA 在像素级直接跳过。 |
| **3. 遮挡后真实渲染贡献** | $w_i(\mathbf{x}') = T_i(\mathbf{x}') \alpha_i(\mathbf{x}')$ | `forward.cu:L433-442` | 经前方 splats 透射率 $T_i$ 衰减，若 $T_i$ 在前方已趋近 0（`test_T < 0.0001f`）则完全不参与像素贡献。当前不可直接获取。 |
| **4. 视锥内可见性（含保守预筛）** | `in_frustum`：`p_view.z > 0.2f`；`prefilter_abstract_gaussians`：各向同性半径 $\max_d s_d$ 包络球 + `getRect` | `auxiliary.h:L139-164`；[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L61-L101) | `in_frustum` **被注释掉了 NDC `[-1.3, 1.3]` 裁剪**，仅做近平面 `z > 0.2` 裁剪；`prefilter` 因采用各向同性最大尺度包络球，其输出是真实 `radii > 0` 的**严格保守超集**。 |
| **5. Rasterizer 可见性代理指标** | `radii > 0` | `forward.cu:L231-253` | 仅表示用真实解码 `(scales, rotations)` 投影出的 2D `3σ` 椭圆至少重叠 1 个 16×16 屏幕 tile；**不检查 $o_i = 0$，也不检查是否被前景完全遮挡**。 |

### 6.3 对 Opacity Regularization 与 Pruning 的影响

1. **对 $\mathcal{L}_o$ 的直接约束**：论文 Eq. (3)/(8) 与 Sec. 3.5 明确写作 $\mathcal{L}_o = \sum_{i=1}^{N} |\mathrm{MLP}_o(\mathbf{f}_i^*)|$，**必须对全部 $N$ 个 Gaussian 求和**，而不能仅对 `visible_mask` 子集（$M < N$）求和或取均值。因此 Stage 3（Compaction）期间若渲染开启 `use_prefilter=True`，必须额外对未渲染的 $N - M$ 个点（或直接全量 $N$ 点）独立评估 `mlp_opacity` 以计算完整 $\mathcal{L}_o$，或者在 Compaction 阶段关闭 prefilter。
2. **对 Pruning 的影响**：
   - 论文"平均透明度 $< 0.005$"中的透明度对应概念 1（`opacity` $o_i$），而非像素级 $\alpha_i$ 或 $T_i\alpha_i$。若在 `use_prefilter=False` 下每步全量解码 $N$ 个点，$o_i$ 在每个相机下都可取得；若开启 `use_prefilter=True`，仅可见子集 `M` 产生 $o_i$，需要决定是仅在可见观测步累积透明度还是全量累积。
   - 论文"持续不可见（consistently invisible）"在**不修改 CUDA Rasterizer**的前提下，只能由概念 4/5 代理（首选 `radii > 0` mapped via `visible_abstract_idx`，因为它考虑了实际解码的 `scales` 与 `rotations` 和屏幕 tile 重叠，比保守球 `prefilter` 更精确）。注意如果某个完全透明点（$o_i \approx 0$）仍落入视锥且尺度较大，`radii > 0` 仍为真，这类点将由平均透明度分支负责剪除，二者形成互补。

---

## 7. 动态参数与 Optimizer State 生命周期审计

### 7.1 全部逐 Gaussian 状态与共享状态清查

| 状态项 | 位置 / 属性名 | Shape & Dtype | 是否 `nn.Parameter` / 注册组 | 增密（新增 $K_{\text{new}}$ 个）动作 | 剪枝（保留掩码 `keep_mask`）动作 |
| --- | --- | --- | --- | --- | --- |
| 世界坐标 | `_xyz` | `[N, 3] float32` | 是 / `"xyz"` | `cat(dim=0)` 拼接采样新坐标 | `[keep_mask]` 切片 |
| 抽象特征 | `_feature` | `[N, 8] float32` | 是 / `"feature"` | `cat(dim=0)` 拼接继承的父特征 | `[keep_mask]` 切片 |
| 尺度控制器 | `_scaling_controller` | `[N, 3] float32` | 是 / `"scaling_controller"` | `cat(dim=0)` 拼接新控制器（策略待定） | `[keep_mask]` 切片 |
| 5 个 MLP | `attribute_decoder.mlp_*` | 固定大小 | 是 / 5 个 `mlp_*` 组 | **保持不变** | **保持不变** |
| Adam `exp_avg` | `optimizer.state[p]["exp_avg"]` | 同对应 `p` | 优化器状态 | 仅对 3 个逐点组 `cat` 拼接 `zeros` | 仅对 3 个逐点组 `[keep_mask]` 切片 |
| Adam `exp_avg_sq` | `optimizer.state[p]["exp_avg_sq"]` | 同对应 `p` | 优化器状态 | 仅对 3 个逐点组 `cat` 拼接 `zeros` | 仅对 3 个逐点组 `[keep_mask]` 切片 |
| Adam `step` | `optimizer.state[p]["step"]` | `0-D tensor` 或 `int` | 优化器状态 | 保留原参数 `step` 标量（建议 `.clone()`） | 保留原参数 `step` 标量（建议 `.clone()`） |
| 未来 ADC 统计 Buffer | 梯度/透明度/可见性/不可见计数（待建） | `[N, ...]` | 否（Buffer） | 拼接零初始化（或重置窗口后扩维） | `[keep_mask]` 切片（或重置） |
| Gaussian ID | 隐式行索引 `0..N-1` | — | 无独立张量 | 新点追加至尾部 `N..N+K_new-1` | 剩余点紧致重排 `0..N'-1` |
| Morton Code 缓存 | 无持久缓存 | `[N]` / `[N, 3R]` | 无 | 下次前向实时全量重算 | 下次前向实时全量重算 |
| AABB 元数据 | `self._aabb` (`SmolAABB`) | `[3]`, `[3]` | 非参数对象 | 若在动态模式下需同步刷新 | 若在动态模式下建议刷新以防虚大 |

### 7.2 现有 Optimizer 工具安全性审计

核查 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L634-L717) 中已实现的 `_update_optimizer_tensor`、`cat_tensors_to_optimizer`、`prune_tensors_in_optimizer` 与 `replace_tensor_to_optimizer`：

1. **优点（已优于原版 HAC++）**：
   - 使用显式 `PARAM_ATTR_MAP = {"xyz": "_xyz", "feature": "_feature", "scaling_controller": "_scaling_controller"}`（L77–81），比 HAC++ 字符串子串匹配 `'mlp' in group['name']` 安全可靠；
   - 通过 `setattr(self, self.PARAM_ATTR_MAP[group["name"]], new_param)` 自动同步模型属性与优化器 `group["params"][0]` 引用，并在末尾执行 `_validate_parameter_consistency()`；
   - 删除 `old_param` 在 `optimizer.state` 中的旧 key 后重新绑定 `new_param`。
2. **必须修补的 5 处隐患**：
   - **缺乏原子性事务预检**：`cat_tensors_to_optimizer`（L684–697）在循环内部逐组修改，若第 2 个组缺键或第 2 维不匹配，第 1 个组已被修改且无法回滚，必须先在循环前校验所有张量形状、dtype、device 与有限性；
   - **缺乏全剪枝（$N'=0$）防御**：`prune_tensors_in_optimizer`（L699–717）未禁止 `keep_mask.sum() == 0`，若全删将导致后续 `compute_aabb` 崩溃与训练中断；
   - **Adam `step` 浅拷贝风险**：L654 `new_state = dict(stored_state)` 仅浅拷贝字典，若 `stored_state["step"]` 为 tensor，最好显式 `.clone()` 隔离旧字典引用；
   - **未同步刷新 `_aabb` 与未来 ADC 统计 Buffer**：增删后 `self._aabb` 仍停留在旧点云范围，若此时立刻保存 Checkpoint 或启用冻结 AABB 将导致越界错误；
   - **新参数 `.grad` 置空**：替换 `nn.Parameter` 后 `.grad` 为 `None`，必须配合正确的 `optimizer.step()` 调用顺序（见第 5.2 节）。

### 7.3 Checkpoint 保存及恢复对动态模型的兼容性

- `capture()`（[L738-L781](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L738-L781)）与 `restore()`（[L783-L922](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L783-L922)）从加载字典的 `params` 动态构建任意大小 $N$ 的 `nn.Parameter` 并通过 `optimizer.load_state_dict(opt_dict)` 恢复对应形状的 `exp_avg` / `exp_avg_sq`，**天然支持动态 $N$ 恢复**。
- **当前缺口**：`FORMAT_VERSION = 3` 未包含 ADC 统计 Buffer（若在统计窗口中途如第 1050 步保存并断点续训，将丢失已累积 50 步的梯度/透明度/不可见计数）及阶段超参数状态。此外，`Scene.save()`（[scene/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py#L98-L101)）仅保存 `point_cloud.ply` 和 `checkpoint.pth`（MLP 权重），不含完整优化器与 ADC 状态，恢复全训练需使用 `SmolGaussianModel.save_checkpoint` / `load_checkpoint`。

---

## 8. 与几何模块的依赖与兼容性审计

核查 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L230-L320) 与 [smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L446-L525)：

### 8.1 新增 Gaussian（Densification）的影响

1. **Morton Code 与位置编码刷新**：`compute_octree_positional_code()` **不持久化缓存**旧 `octree_code`，每次前向渲染在 `decode_abstract_gaussians()`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L201-L204)）内对全场景 $N$ 个点的最新 `self._xyz.detach()` 实时重算 `[N, 3R]`。因此**不存在过期缓存问题**，新增点会在下一次前向自动获得编码。
2. **新坐标超出原 AABB 的处理与崩溃风险**：
   - 当 `aabb_update_mode == "dynamic"`（当前默认）时，`compute_octree_positional_code()` 每次先调用 `self.update_aabb(freeze=False)` 重算全局紧致 AABB，因此采样点 $\mathbf{x}_{\text{new}} \sim \mathcal{N}(\mathbf{x}, \mathbf{\Sigma})$ 超出旧 AABB 时会自动扩大包围盒，不会越界报错。
   - **潜在风险 1（冻结越界崩溃）**：若在 `aabb_update_mode == "frozen"` 下执行采样克隆且 `aabb_oob_policy == "raise"`（当前默认），一旦采样点落在旧 AABB 之外，`quantize_xyz`（[smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L500-L513)）会直接抛出 `ValueError` 中断训练。
   - **潜在风险 2（全局编码漂移）**：在 `dynamic` 模式下，单个极端采样离群点会瞬间撑大全局 AABB，导致**全场景所有 $N$ 个既有 Gaussian 的体素坐标与 Morton Code 发生全局跳变**，可能对正在联合训练的 `mlp_oct` 造成扰动（需在 Step 5.2 评估是否对新采样或 `dynamic` 更新做合理边界或频率协调）。
   - **潜在风险 3（Checkpoint AABB 滞后）**：`cat_tensors_to_optimizer` 当前不更新 `self._aabb`，若增密后未经历下一次前向就保存 Checkpoint，`capture()` 将写入旧 AABB。

### 8.2 删除 Gaussian（Pruning）的影响

1. **过期 ID 与过期 Morton Code**：因为位置编码每步实时从当前 `self._xyz` 全量重算，且 `rendered_to_abstract_idx` 每步由 `torch.arange(num_total)` 实时生成，删点后**不存在过期 ID 或过期 Morton Code**。
2. **AABB 更新**：在 `dynamic` 模式下，下一次前向会自动收紧全局 AABB（排除已被剪枝的外点）；在保存 Checkpoint 前或增删操作收尾时显式 `update_aabb` 可保证元数据精确。
3. **对 Checkpoint 恢复的影响**：只要保证 `num_gaussians > 0`（禁止全删），动态剪枝不会破坏 `restore()` 流程。

### 8.3 禁止操作重申

在 Stage 1–3（Warm-up、Densification、Compaction，0–20,000 iterations）及普通 ADC 执行过程中，**严禁自动执行最终坐标量化（覆盖 `_xyz`）、体素去重（`deduplicate_voxels`）或 Occupancy Octree 码流导出**。上述几何离散化与去重操作仅属于 Stage 5（30k–35k）及导出阶段；在此之前，`_xyz` 必须始终保持连续可微浮点数（仅作为 `no_grad` 只读输入用于位置编码，若开启 `octree` 模式）。

---

## 9. 论文未公开的实现细节与 Step 5.2 待决问题清单

下表汇总 Smol-GS v3 原文中缺失或存在歧义、必须在 Step 5.2 设计评审阶段明确决策的全部工程问题：

| 编号 | 待决问题 | 论文现状 | 候选方案 | 影响范围 |
| --- | --- | --- | --- | --- |
| **Q1** | **坐标梯度所在空间与聚合方式** | 仅写 "coordinate's gradient magnitude" 高于 $\tau_g = 2\times 10^{-4}$（Sec. 3.5, App. A.3） | A. NDC 投影平面梯度 `viewspace_points.grad[:, :2]` 均值（对齐 3DGS / Scaffold-GS [21]）<br>B. 世界坐标 `_xyz.grad` 均值 | Densification 触发率与跨场景泛化性 |
| **Q2** | **ADC 触发频率与窗口边界** | 仅写 Densification `0.5k–15k`，Compaction `15k–20k`（Sec. 3.6, App. A.3） | 每 `100` 步触发一次（如 `500 < iter <= 15000` 增密+剪枝，`15000 < iter <= 20000` 仅剪枝），还是其他间隔；窗口结束后是否清零统计量 | 统计样本数、增密/剪枝节奏与阶段衔接 |
| **Q3** | **$\mathcal{N}(\mathbf{x}, \mathbf{\Sigma})$ 采样的协方差与克隆数** | 规定从父 Gaussian $\mathcal{N}(\mathbf{x}, \mathbf{\Sigma})$ 采样（Sec. 3.5, Eq. 4），但 $\mathbf{R}, \mathbf{S}$ 随相机视角变化 | A. 使用触发 ADC 该步（或最近一次观测）解码的 $(\mathbf{R}, \mathbf{s}^*)$ 构造 $\mathbf{\Sigma}$<br>B. 仅用 $\mathbf{s}$ 构造各向同性/轴对齐协方差（但偏离 Eq. 4 的 $\mathbf{R}$）<br>每父点采样 1 个还是 $k$ 个；是否限幅异常大尺度样本 | 新中心空间分布、与 AABB 交互 |
| **Q4** | **新克隆 Gaussian 的 `scaling_controller` $\mathbf{s}$ 初始化** | 完全未说明（Sec. 3.5 仅提 SfM 初始化 $\mathbf{s}$ 与克隆继承 $\mathbf{f}$） | A. 直接继承父节点 `_scaling_controller`<br>B. 按一定因子缩减（如 3DGS 克隆/分裂惯例，但论文未提） | 克隆后尺寸演化与初期过遮挡 |
| **Q5** | **平均透明度的统计口径** | 仅写 "average opacity is less than $\tau_o = 0.005$"（Sec. 3.5） | A. 跨观测步累积 $\sum o_i / \text{count}_i$（需定义最小观测次数门槛避免未观测点误判或 `0/0`）<br>B. 全窗口每步解码全部 $N$ 点累积均值 | 低透明度剪枝灵敏度 |
| **Q6** | **持续不可见（consistently invisible）的判定标准** | 仅定性描述 "remains consistently invisible"（Sec. 3.5） | A. 在一个/多个检查周期内 `radii > 0` 命中次数始终为 `0`（连续不可见计数 $\ge T_{\text{invis}}$）<br>B. `prefilter` 连续未命中<br>并需确定新克隆 Gaussian 是否给予初始观察保护期 | 外点/视锥外点清理及刚克隆点存活率 |
| **Q7** | **$\mathcal{L}_o$ 全量求和与 `use_prefilter` 的兼容** | Eq. (8)/Sec. 3.5 要求对全部 $N$ 个点求 $\sum_{i=1}^N \|\mathrm{MLP}_o(\mathbf{f}_i^*)\|$ | A. Compaction 阶段关闭 prefilter（全量 $N$ 点解码并渲染）<br>B. 渲染可保留 prefilter，但单独对全量 $N$ 点（或剩余 $N-M$ 点）跑一次 `mlp_opacity` 以精确计算全量 $\mathcal{L}_o$ | 训练吞吐率、显存与数学严格一致性 |
| **Q8** | **Stage 1–3 是否激活 `MLP_oct`（`octree` 位置编码）及 AABB 更新策略** | Sec. 3.2/3.3 未限制仅 Stage 5 使用 $\mathrm{MLP}_{oct}$，App. A.2 给出了全程 $\mathrm{MLP}_{oct}$ LR `0.008` | 在 Stage 1–3 即开启 `positional_encoding="octree"` 搭配 `aabb_update_mode="dynamic"`（与 Step 4.4 对齐），并确认动态 AABB 刷新时机 | 位置编码是否从初期即参与训练与编码稳定性 |
| **Q9** | **ADC 与 `optimizer.step()` 调用顺序** | 未说明 | 强烈建议先统计 $\to$ `optimizer.step()` $\to$ `zero_grad` $\to$ 执行 Densify/Prune，避免当步替换参数 `.grad=None` 造成不同步 | 训练稳定性与 Adam 状态一致性 |
| **Q10** | **Checkpoint 版本与 ADC Buffer 持久化** | — | 将 ADC 统计 Buffer 与 stage 配置纳入 Checkpoint（兼容或平滑升级 `FORMAT_VERSION`） | 断点续训一致性 |

---

## 10. 相关源码路径、函数名与行号索引总表

| 文件路径 | 核心函数 / 类 / 符号 | 精确行号 | 审计用途 |
| --- | --- | --- | --- |
| [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `SmolGaussianModel.__init__` / 参数与 AABB / PE 方法 | [L54-L320](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L54-L320) | 核查独立参数、log-space `scaling_controller`、实时 Morton 计算 |
| [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `create_from_pcd` / `training_setup` / `verify_optimizer_registration` | [L394-L576](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L394-L576) | 核查 SfM 初始化、8 组 Adam 注册及 Eq. (9) 调度 |
| [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `_update_optimizer_tensor`, `cat_tensors_to_optimizer`, `prune_tensors_in_optimizer` | [L634-L717](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L634-L717) | 审计动态参数增删与 Adam 状态维护安全性及缺陷 |
| [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `capture`, `restore`, `save_checkpoint`, `load_checkpoint` | [L738-L932](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L738-L932) | 审计 `FORMAT_VERSION=3` Checkpoint 兼容性与缺失字段 |
| [scene/smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py) | `compute_viewing_information`, `SmolAttributeDecoder.decode_attributes` | [L62-L108](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L62-L108), [L432-L572](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L432-L572) | 核查 Eq. (2)(3) 及视角信息向 `_xyz` 的反向梯度路径 |
| [gaussian_renderer/smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) | `prefilter_abstract_gaussians`, `decode_abstract_gaussians`, `render_smol` | [L61-L416](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L61-L416) | 核查 `retain_grad`、ID 映射、透明度和可见性接口 |
| [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py) | `training_setup`, `capture/restore`, `cat_tensors_to_optimizer`, `training_statis`, `_prune_anchor_optimizer`, `prune_anchor`, `anchor_growing`, `adjust_anchor` | [L427-L455](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L427-L455), [L594-L601](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L594-L601), [L816-L1065](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L816-L1065) | 审计原版 HAC++ Anchor/Offset 统计、增长、剪枝与原始缺陷 |
| [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py) | `generate_neural_gaussians`, `render`, `prefilter_voxel` | [L25-L342](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L25-L342) | 审计原版 HAC++ 负透明度筛选与多级 Mask |
| [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py) | `training`, `training_report`, `__main__` | [L80-L237](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L80-L237) | 审计原版训练主循环、`scaling_reg`、ADC 调用时机与 `zero_grad` |
| [arguments/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py) | `ModelParams`, `OptimizationParams` | [L47-L198](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py#L47-L198) | 核查现有 Smol-GS 参数与 HAC++ `start_stat`/`update_*` 参数 |
| [scene/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py) | `Scene.__init__`, `Scene.save` | [L25-L101](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py#L25-L101) | 核查场景加载、PLY/MLP 保存接口与 `--representation` 接入点 |
| [utils/smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py) | `SmolAABB`, `compute_aabb`, `quantize_xyz`, `xyz_to_octree_binary_code` | [L129-L525](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L129-L525), [L837-L862](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L837-L862) | 审计 AABB 越界检测与动态重算机制 |
| [utils/smol_dedup.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_dedup.py) | `deduplicate_voxels`, `build_geometry_compression_snapshot` | [L167-L300](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_dedup.py#L167-L300) | 确认仅用于快照/Stage 5，ADC 阶段禁用 |
| [utils/general_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/general_utils.py) | `get_expon_lr_func`, `build_rotation`, `build_scaling_rotation` | [L29-L110](file:///home/lsh/Data/xwj/Geometry-GS/utils/general_utils.py#L29-L110) | 确认 LR 调度与 $\mathbf{R}\mathbf{S}$ 矩阵辅助函数 |
| [utils/loss_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/loss_utils.py) | `l1_loss`, `ssim` | [L17-L64](file:///home/lsh/Data/xwj/Geometry-GS/utils/loss_utils.py#L17-L64) | 核查光度损失像素平均归约方式 |
| [tests/verify_step4_4_real_scene.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step4_4_real_scene.py) | `_run_short_training` | [L32-L151](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step4_4_real_scene.py#L32-L151) | 核查当前固定 $N$ 短程训练流 |
| `submodules/diff-gaussian-rasterization.zip` | `forward.cu` (`preprocessCUDA`, `filter_preprocessCUDA`, `renderCUDA`), `auxiliary.h` (`in_frustum`), `backward.cu`, `diff_gaussian_rasterization/__init__.py` | `auxiliary.h:L139-164`; `forward.cu:L158-342, L426-442`; `backward.cu:L145-274, L347-395, L458-555`; `__init__.py:L103-158, L225-251` | 审计 `radii`、`alpha`、`in_frustum`、`dL_dmean2D` 与 `dL_dmean3D` 的底层 CUDA 实现 |
