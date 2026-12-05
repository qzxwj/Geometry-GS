# Step 5.3：动态 Gaussian 参数和 Optimizer State 管理报告

> **阶段边界声明**：本阶段仅实现通用的动态 Gaussian 增加（`append_gaussians`）、删除（`prune_gaussians`）、逐 Gaussian 统计 Buffer 与唯一 ID 管理、Adam Optimizer State 迁移、几何缓存失效管理及动态一致性自检接口。**未实现**真实 Densification / Pruning 判定算法、协方差采样、Opacity Regularization 与五阶段训练调度；未修改 `scene/gaussian_model.py`、`scene/smol_attribute_decoder.py`、`gaussian_renderer/*`、`train.py`、`arguments/*`、`utils/*`、`submodules/*`。

---

## 1. 参数管理接口

在 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) 中实现以下通用动态管理接口（全部在 `@torch.no_grad()` 与四阶段原子事务协议下运行：前置全量校验 $\to$ 临时局部变量构建 $\to$ 一次性绑定提交 $\to$ 后置全量一致性检验）：

| 接口 / 属性名 | 源码位置 | 核心职责与输入输出契约 |
| --- | --- | --- |
| `init_adc_state(num_gaussians=None)` | [L677-L690](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L677-L690) | 初始化 7 个非参数统计 Buffer（`grad_accum`, `grad_count`, `opacity_accum`, `opacity_count`, `visibility_count`, `consecutive_invisible_steps`, `observation_steps`）及 `gaussian_id [N]`、`next_gaussian_id = N`；在 `__init__`、`create_from_pcd`、[load_abstract_ply](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L1659-L1722) 自动调用。 |
| `append_gaussians(new_xyz, new_feature, new_scaling_controller, metadata=None, refresh_aabb=None)` | [L968-L1067](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L968-L1067) | 原子性追加 $K$ 个 Gaussian：校验 `[K, 3]` / `[K, C]` / `[K, 3]`（`float32`、同设备、全有限）及可选 `metadata`；若 $K = 0$ 则执行严格 no-op；否则扩展 3 个 `nn.Parameter`、迁移 Adam state、扩展统计 Buffer、分配唯一连续 ID `[next_id, next_id + K)`、失效几何缓存并执行一致性校验。返回含 `num_gaussians`, `num_added`, `new_gaussian_ids`, `params`, `is_noop` 的字典。 |
| `prune_gaussians(keep_mask=None, prune_mask=None, min_num_gaussians=1, allow_empty_fallback=False, refresh_aabb=None)` | [L1097-L1231](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L1097-L1231) | 原子性删除 Gaussian：强制 `keep_mask` 与 `prune_mask` **二选一**且必须为 1D `torch.bool` 张量，从根源防止语义取反或整型索引误用；默认禁止将模型删至 `< min_num_gaussians`（直接抛 `ValueError` 且原模型零修改；若显式传入 `allow_empty_fallback=True` 则触发带 `RuntimeWarning` 的工程保底保留机制）；全保留时执行严格 no-op；删除旧 Parameter 在 `optimizer.state` 中的键并保持其余 ID 顺序。 |
| `invalidate_geometry_cache(refresh_aabb=None)` | [L715-L730](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L715-L730) | 清空 `_cached_morton_codes`、`_cached_octree_code`、`_id_to_row_cache`，标记 `_geometry_cache_valid = False` 并递增 `_geometry_cache_version`；当 `aabb_update_mode == "dynamic"`（或显式指定 `refresh_aabb=True`）时立即重算全局 `self._aabb`，确保下次前向使用最新位置编码；**绝不**量化或去重 `_xyz`。 |
| `get_gaussian_id_to_row_map()` / `get_row_indices_by_ids(gaussian_ids)` | [L692-L713](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L692-L713) | 维护与查询全局唯一 `gaussian_id` 到当前行索引 `0..N-1` 的 1-to-1 映射。 |
| `validate_dynamic_state(check_optimizer=True)` | [L790-L904](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L790-L904) | 全量不变量自检：检查 3 个 `nn.Parameter` 与 7 个 ADC Buffer 的第 0 维及 dtype/device/非负性/有限性、`gaussian_id` 唯一性、5 个 MLP 有限性、Optimizer 参数组引用 1-to-1 对齐、`optimizer.state` 无陈旧旧 Parameter 残留，以及 Adam moment 与标量 `step` 形状合法性。 |
| `cat_tensors_to_optimizer` / `prune_tensors_in_optimizer` / `replace_tensor_to_optimizer` | [L1269-L1319](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L1269-L1319) | 保留旧接口向后兼容：`cat`/`prune` 委托给 `append_gaussians`/`prune_gaussians`；`replace` 接入 `_migrate_adam_state_entry` 并验证形状与有限性。 |
| `capture()` / `restore()` | [L1340-L1563](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L1340-L1563) | 在 `FORMAT_VERSION = 3` 中扩展序列化与恢复 `"adc_state"`（7 个 Buffer + `gaussian_id` + `next_gaussian_id`），同时兼容加载未含 `"adc_state"` 的 Step 3/4 检查点。 |

---

## 2. Optimizer State 迁移规则

### 2.1 PyTorch 实测 Adam 状态结构

在项目运行环境（PyTorch `2.1.2+cu118`，CUDA `11.8`）下直接探针核查 `torch.optim.Adam`（`eps=1e-15`, `betas=(0.9, 0.999)`）真实状态字典：
- `"step"`：0-D 标量 `torch.Tensor`（`torch.Size([])`，默认位于 `cpu`、`torch.float32`；经 `restore()` 迁移后可能位于 `cuda:0`），**整个 `nn.Parameter` 对象共享同一个 `step` 标量**；
- `"exp_avg"`：一阶矩，Shape 与 `param.shape` 完全相同（`[N, D]`，`cuda:0`、`float32`）；
- `"exp_avg_sq"`：二阶矩，Shape 与 `param.shape` 完全相同（`[N, D]`，`cuda:0`、`float32`）；
- `"max_exp_avg_sq"`（仅 `amsgrad=True` 时存在）：历史最大二阶矩，Shape 与 `param.shape` 完全相同（`[N, D]`）。

### 2.2 `_migrate_adam_state_entry` 迁移策略（[L732-L788](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L732-L788)）

1. **只迁移 3 个逐 Gaussian 参数组（`"xyz"`, `"feature"`, `"scaling_controller"`）**，5 个共享 MLP 参数组（`"mlp_opacity"`, `"mlp_color"`, `"mlp_rotation"`, `"mlp_scaling"`, `"mlp_oct"`）及其 `optimizer.state` **全程保持原对象引用与数值完全不动**。
2. **未初始化 Adam State 情况（首次 `optimizer.step()` 前）**：`stored_state is None` 时返回 `None`，不提前伪造残缺 state 字典，留待后续首次 `optimizer.step()` 由 PyTorch 原生延迟初始化。
3. **逐键迁移规则**：
   - `"exp_avg"`, `"exp_avg_sq"`, `"max_exp_avg_sq"`：
     - `append_gaussians`（`mode="cat"`）：保留原前 $N$ 行数值，后 $K$ 行以 `torch.zeros((K, D))` 冷启动拼接；
     - `prune_gaussians`（`mode="prune"`）：按 `[keep_mask]` 严格切片并 `.clone()`，其余行与旧 `Parameter` 键一同通过 `del self.optimizer.state[old_param]` 彻底清除；
     - `replace_tensor_to_optimizer`（`mode="replace"`）：全部重设为 `torch.zeros_like`。
   - `"step"`（或任意 `ndim == 0` 的标量张量）：**绝不沿第 0 维切片或拼接**，通过 `state_val.detach().clone()` 完整保留原 `step` 标量与原设备/dtype。
   - 未知非标量且形状与原参数不匹配的张量：直接抛出 `ValueError` 拒绝静默损坏。

### 2.3 新增 Gaussian 零动量与共享 `step` 间的 Bias Correction 差异说明

在 PyTorch `Adam` 中，每个参数对象共享同一个 `step = t`。对于在第 $t$ 步新追加的 Gaussian，其动量初始化为 $m_{t-1}=0, v_{t-1}=0$，在下一步（第 $t$ 步或 $t+1$ 步）接收新梯度 $g_t$ 时的实际更新步长为：
$$\Delta \theta_{\text{new}} = -\eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}, \qquad \hat{m}_t = \frac{(1-\beta_1) g_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{(1-\beta_2) g_t^2}{1 - \beta_2^t}$$
当 $t \gg 1$（即 $1 - \beta_1^t \approx 1,\; 1 - \beta_2^t \approx 1$）时，新点在加入后的**首个优化步**的实际幅度约为：
$$\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} \cdot \eta = \frac{0.1}{\sqrt{0.001}} \cdot \eta \approx 3.162\,\eta$$
相比之下，若为全新参数单独从 $t'=1$ 开始计数，首步更新恰好为 $1.0\,\eta$。也就是说，共享 `step` 会在新点刚诞生时提供约 $3.16\times$ 的初始瞬态放大幅度，随后随 $\beta_2 = 0.999$ 和 $\beta_1 = 0.9$ 的指数移动平均在数步内快速收敛回常规 Adam 步长；因为 PyTorch `Adam` 不支持逐行独立的 `step` 张量且严禁重置整个优化器（那样会破坏旧 Gaussian 与全部 5 个 MLP 的二阶矩估计），这是按设计保留共享 `step` 下的已知标准行为。

---

## 3. 增删前后的 Tensor Shape 变化

以典型测试流（$N=5 \xrightarrow{\text{append } K=2} 7 \xrightarrow{\text{prune } 2} 5$，默认 `feat_dim=8`）为例：

| 张量 / 状态项 | 类型 / 归属 | 初始 ($N=5$) | 追加 $K=2$ 后 | 删去 $2$ 个后 |
| --- | --- | --- | --- | --- |
| `_xyz` | `nn.Parameter` (`"xyz"`) | `[5, 3]` | `[7, 3]` | `[5, 3]` |
| `_feature` | `nn.Parameter` (`"feature"`) | `[5, 8]` | `[7, 8]` | `[5, 8]` |
| `_scaling_controller` | `nn.Parameter` (`"scaling_controller"`) | `[5, 3]` | `[7, 3]` | `[5, 3]` |
| 逐点组 `exp_avg` / `exp_avg_sq`（及 `max_exp_avg_sq`） | `optimizer.state[p]` | `[5, 3]` / `[5, 8]` / `[5, 3]` | `[7, 3]` / `[7, 8]` / `[7, 3]` | `[5, 3]` / `[5, 8]` / `[5, 3]` |
| 逐点组 `step` | `optimizer.state[p]` | `[]` (0-D scalar) | `[]` (不变) | `[]` (不变) |
| 7 个 ADC Buffer（`grad_accum` 等） | 非参数属性 (`requires_grad=False`) | `[5, 1]` | `[7, 1]` | `[5, 1]` |
| `gaussian_id` | 非参数属性 (`int64`) | `[5]` (`0..4`) | `[7]` (`0..6`) | `[5]` (保留原 ID) |
| `mlp_opacity/color/rotation/scaling/oct`（30 个权重）与动量 | 5 个共享 MLP 组 | 固定形状 | **不变** | **不变** |

---

## 4. 单元测试命令和结果

### 4.1 Step 5.3 专项单元测试

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_dynamic_parameters.py -v
```

实际结果：**`Ran 11 tests in 31.510s — OK`**（11 项全部通过，0 失败、0 跳过，运行设备 `cuda:0` RTX 4090）。

### 4.2 全量前序 Smol-GS 回归测试

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_representation.py tests/test_smol_attribute_decoder.py tests/test_smol_renderer.py tests/test_smol_geometry.py tests/test_smol_morton_and_pe.py tests/test_smol_dedup.py tests/test_smol_octree_codec.py -v
```

实际结果：**`Ran 46 tests in 15.758s — OK`**（46 项全部通过，含原版 HAC++ 不回归验证；两套合计 **57 项测试 100% 通过**）。

---

## 5. 参数和动量一致性测试

依据 [test_smol_dynamic_parameters.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_dynamic_parameters.py) 覆盖场景 A–K 实测结果：

| 测试编号 | 测试场景 | 实测核心断言与结果 |
| --- | --- | --- |
| **A** | $N=5$ 增加 $K=2$ | Shape `5 -> 7`；前 5 行参数、`exp_avg`、`exp_avg_sq` 与全部 7 个 ADC Buffer 经 `torch.equal` 验证逐比特相等；新增 2 行动量与统计 Buffer 严格为 `0`；`step` 0-D 标量不变；`gaussian_id` 扩展为 `[0..6]`；`_geometry_cache_version` 递增。 |
| **B** | $N=7$ 删除索引 `1, 5` | 剩余 5 行参数、`exp_avg`、`exp_avg_sq`、7 个 ADC Buffer 与 `gaussian_id=[0,2,3,4,6]` 与删前对应行逐比特完全一致；旧 `Parameter` 对象已从 `optimizer.state` 清除；验证 `prune_mask` 等价性及非法/双传/非 bool mask 拦截。 |
| **C** | 增加 $0$ 个 Gaussian | 返回 `is_noop=True`；`nn.Parameter` 对象 `id(...)`、`next_gaussian_id`、`_geometry_cache_version` 均零变动。 |
| **D** | 不删除任何 Gaussian | 全 `True` `keep_mask` 与全 `False` `prune_mask` 均触发 `is_noop=True`，全部对象引用零改动。 |
| **E** | 试图删除全部 Gaussian | 默认 `allow_empty_fallback=False` 抛出 `ValueError` 且原模型完好无损；开启 `allow_empty_fallback=True` 时发出 `RuntimeWarning` 并按最高平均透明度保底保留 1 个点。 |
| **F** | 未初始化 Adam State 增删 | `optimizer.state` 为空时完成 `5 -> 8 -> 5` 增删，随后执行 `optimizer.step()` 按最终 `N=5` 干净初始化 Adam 状态。 |
| **G** | 10 轮连续交替增删与优化 | 每轮均通过 `validate_dynamic_state()`，无陈旧梯度（`p.grad is None`）、无旧参数残留（`len(optimizer.state) <= 33`），`next_gaussian_id == 112`。 |
| **H** | 增删前后接入 `render_smol` 训练 | 详见第 6 节。 |
| **I** | 唯一 `gaussian_id` 索引一致性 | 写入差异化 `grad_accum` / `opacity_count` 后多轮删增，通过 `get_gaussian_id_to_row_map()` / `get_row_indices_by_ids()` 验证存活 ID 对应行与特征/统计/动量 100% 匹配，新 ID 永不复用已删 ID。 |
| **J** | 共享 MLP 权重与状态保护 | 多轮增删前后，全部 5 个 MLP（30 个参数）的对象 `id(...)`、权重张量与 Adam state 逐比特一致（`torch.equal`）。 |
| **K** | 原子回滚 / AMSGrad / Checkpoint | 注入含 `NaN` 扩展张量抛 `ValueError` 且原模型零污染；`amsgrad=True` 下 `max_exp_avg_sq` 同步扩展与裁剪；动态增删后 `save_checkpoint` / `load_checkpoint` 完整恢复 `adc_state` 与 `gaussian_id` 并可继续训练。 |

---

## 6. 动态模型继续训练结果

在 `test_h_continue_training_after_mutation_with_renderer`（CUDA 上通过真实 `render_smol` 在 `positional_encoding="none"` 与 `"octree"` 双模式下执行）实测验证：
1. 以 $N=24$ 训练 2 步后，追加 3 个**刻意落在原 AABB 之外**（如 `[5.0, 4.5, -0.5]`, `[-4.5, -5.0, 0.5]`）的 Gaussian（$24 \to 27$）：在 `aabb_update_mode="dynamic"` 下 `invalidate_geometry_cache()` 自动重算并扩大 `model.aabb`，未发生任何越界异常；
2. 随后删除 4 个初始 Gaussian（$27 \to 23$），继续执行 3 步 `render_smol` 前向 + `L1/SSIM` 损失 + `loss.backward()` + `optimizer.step()` + `zero_grad(set_to_none=True)`：
   - 全部 Loss 有限无 `NaN/Inf`，`_xyz.grad` 非零且有限；
   - 在 `"octree"` 模式下，`mlp_oct` 全参数接收非零有效梯度并正常参与后续更新，且未对 `_xyz` 执行任何量化或体素去重；
   - 训练后参数实际发生有效更新，并通过 `validate_dynamic_state(check_optimizer=True)`。

---

## 7. 内存及计算图风险

1. **旧计算图与旧 Parameter 泄漏防御**：
   - `append_gaussians` 与 `prune_gaussians` 均使用 `.detach()` 与 `.clone()` 构造全新的 `nn.Parameter(..., requires_grad=True)`，不持握外部输入张量或旧前向计算图的任何引用；
   - 替换时严格执行 `del self.optimizer.state[old_param]`，确保旧 `Parameter` 及其动量显存能被 Python GC 立即回收；
   - `test_g_multi_round_append_prune_and_memory` 在 CUDA 上对 $N=32 \leftrightarrow 40$ 连续运行 10 轮增删+前向+反向+`optimizer.step()`+`zero_grad(set_to_none=True)`，实测结束后已分配显存增量 `< 512 KB`（无持续泄漏），且每步后 `p.grad` 均严格为 `None`、`len(optimizer.state) <= 33`。
2. **必须遵守的调用时机约束**：
   - **严禁在 `loss.backward()` 之前（前向计算图仍引用当前 `nn.Parameter` 时）调用 `append_gaussians` / `prune_gaussians`**，否则会破坏 autograd 叶子节点引用或导致当步梯度丢弃；
   - 按 Step 5.2 设计，在正式训练循环中应固定在 `optimizer.step()` 与 `optimizer.zero_grad(set_to_none=True)` **完成之后**再执行结构变更。

---

## 8. 尚未解决的问题

1. **真实 ADC 统计采集与判定逻辑尚未实现**：目前 7 个 ADC Buffer 已就绪且能随动态增删同步迁移和持久化，但尚未实现 `update_gaussian_statistics`、基于梯度的协方差采样克隆（Densification）、基于平均透明度与持续不可见的双条件剪枝（Pruning）及全量 $N$ 点 Opacity Regularization（留待后续 Step 5.4+ 实现）。
2. **`train.py` 与 `scene/__init__.py` 尚未接通 `--representation smol` 与五阶段训练调度**：主入口仍保持原始 HAC++ 流程，留待后续训练循环集成子任务接入。
3. **Checkpoint 中 `restore()` 的 `step` 设备一致性**：现有 `restore()` 将所有优化器 state 张量统一迁至 `p.device`（如 `cuda:0`），而首次训练时 PyTorch `Adam` 将 0-D `step` 放在 `cpu`；两者在 PyTorch `2.1.2` 下均已实测通过 `optimizer.step()` 与迁移逻辑，但若后续迁移到 PyTorch `2.4+` 且开启 `capturable/foreach` 时，建议在 `restore()` 单独核验 `step` 所在设备策略。
