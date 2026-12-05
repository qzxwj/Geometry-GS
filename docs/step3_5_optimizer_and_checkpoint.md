# Step 3.5：属性预测网络优化器及状态管理报告

> 本报告记录对 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) 优化器注册、Smol-GS v3 学习率调度、参数实际更新、Checkpoint 序列化与训练断点恢复的审计与实测结果（测试场景为 `/home/lsh/Data/xwj/data/tandt/truck`，`resolution=2`，$N = 136{,}029$）。

---

## 1. 完整 Optimizer 参数组表

经 `SmolGaussianModel.audit_optimizer_state()`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L440-L479)）与 `verify_optimizer_registration()`（L392-425）核查：全部 33 个可训练 `nn.Parameter` 张量（共 `1,990,441` 个标量）1-to-1 注册进 `torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)`，不存在未注册参数、重复注册、Step 2 临时解码器遗留组或已删除的 Anchor/Offset 参数组，且 Scheduler 字典键与 Optimizer 参数组名 100% 一致。

| 组名 (`name`) | 张量数 (`num_tensors`) | 元素总数 (`num_elements`) | 设备 | 参数化说明 | 当前训练模式状态 (`zero_placeholder`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `"xyz"` | `1` | `408,087` (`136029×3`) | `cuda:0` | 连续世界坐标 | `active`（参与更新） |
| `"feature"` | `1` | `1,088,232` (`136029×8`) | `cuda:0` | 抽象特征向量 | `active`（参与更新） |
| `"scaling_controller"` | `1` | `408,087` (`136029×3`) | `cuda:0` | log-space（工程假设，`exp` 激活） | `active`（参与更新） |
| `"mlp_opacity"` | `6` | `19,329` | `cuda:0` | 3 层 Linear (`20->128->128->1`, Tanh) | `active`（参与更新） |
| `"mlp_color"` | `6` | `19,587` | `cuda:0` | 3 层 Linear (`20->128->128->3`, Sigmoid) | `active`（参与更新） |
| `"mlp_rotation"` | `6` | `19,716` | `cuda:0` | 3 层 Linear (`20->128->128->4`, None) | `active`（参与更新） |
| `"mlp_scaling"` | `6` | `19,587` | `cuda:0` | 3 层 Linear (`20->128->128->3`, None) | `active`（参与更新） |
| `"mlp_oct"` | `6` | `7,816` | `cuda:0` | 3 层 Linear (`48->64->64->8`, None) | `registered_bypassed_zero_placeholder`（已注册但暂不更新） |
| **合计（8 组）** | **33** | **1,990,441** | — | — | 7 组活跃更新，1 组显式绕过 |

---

## 2. 学习率及 Scheduler 配置表

### 2.1 对齐 Smol-GS v3 Appendix A.2（Eq. 9 & Table A5）实测值

严格采用论文 Eq. (9) 指数调度 $\eta_i = \exp\big((1-t)\log(\eta_0) + t\log(\eta_{\text{end}})\big)$（$t = \mathrm{clamp}(i/I, 0, 1)$，$I = 30{,}000$），未引入论文未说明的 Warmup、Cosine Annealing 或额外延迟。实测关键步长学习率如下：

| 参数组 | 论文 Table A5 ($\eta_0 \to \eta_{\text{end}}$) | `step=0` 实测 | `step=15,000` 实测 | `step=30,000` 实测 | 调度模式 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `xyz` | `2e-4 -> 1e-5` | `2.0000e-4` | `4.4721e-5` | `1.0000e-5` | 指数衰减 |
| `feature` | `7.5e-3 -> 7.5e-3` | `7.5000e-3` | `7.5000e-3` | `7.5000e-3` | 恒定 |
| `scaling_controller` | `1e-2 -> 2e-3` | `1.0000e-2` | `4.4721e-3` | `2.0000e-3` | 指数衰减 |
| `mlp_opacity` | `2e-3 -> 2e-5` | `2.0000e-3` | `2.0000e-4` | `2.0000e-5` | 指数衰减 |
| `mlp_color` | `8e-3 -> 5e-5` | `8.0000e-3` | `6.3246e-4` | `5.0000e-5` | 指数衰减 |
| `mlp_rotation` | `4e-3 -> 4e-3` | `4.0000e-3` | `4.0000e-3` | `4.0000e-3` | 恒定 |
| `mlp_scaling` | `4e-3 -> 4e-3` | `4.0000e-3` | `4.0000e-3` | `4.0000e-3` | 恒定 |
| `mlp_oct` | `8e-3 -> 8e-3` | `8.0000e-3` | `8.0000e-3` | `8.0000e-3` | 恒定 |

### 2.2 与原版 HAC++ Scheduler 的核心差异及 Adam 工程选择

| 对比项 | 原版 HAC++（[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L641-L692)） | Smol-GS Step 3 实现（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L379-L390)） |
| :--- | :--- | :--- |
| 坐标位置学习率 | `position_lr_init = position_lr_final = 0.0`（冻结），且乘 `spatial_lr_scale` | `2e-4 -> 1e-5` 激活更新；默认不乘 `spatial_lr_scale`（保留 `scale_xyz_lr_by_extent=False` 开关） |
| 特征/尺度学习率 | `anchor_feat` 与 `scaling` 无 Scheduler（恒定 `0.0075` / `0.007`） | `feature` 恒定 `7.5e-3`，`scaling_controller` 按 Eq. (9) 指数衰减 `0.01 -> 2e-3` |
| 学习率延迟 (`lr_delay_*`) | 所有网络组使用 `lr_delay_mult = 0.01`（Hash/`mlp_grid` 用 `0.33` / `step_sub=10000`） | 论文 Eq. (9) 无 delay 项，设为 `lr_delay_steps=0, lr_delay_mult=1.0` |
| Adam 超参数（工程选择） | `eps=1e-15`, `betas=(0.9, 0.999)` | 沿用 `Adam(..., eps=1e-15, betas=(0.9, 0.999), weight_decay=0.0)` |

---

## 3. 论文配置与短程测试配置差异

| 维度 | 论文完整训练配置（Smol-GS v3 Sec. 3.6 & App. A.2） | 当前 Step 3.5 短程验证配置（`tests/verify_step3_5_optimizer_checkpoint.py`） |
| :--- | :--- | :--- |
| LR 衰减周期 $I$ | `30,000` 步 | **严格保留 `30,000` 步不压缩**（保证每步实际学习率与论文完全一致） |
| 训练总迭代数 | `35,000` 步（分 Stage 1–5） | 短程 10 步（Step 1–5 更新 + Step 5 保存恢复 + Step 6–10 连续训练） |
| 位置编码模式 | 真实 48 维 Morton Code 经 `MLP_oct`（Stage 5 接入） | `zero_placeholder`（显式全零 8 维位置特征，绕过 `mlp_oct`） |
| 密度控制 / 压缩 | Stage 2–5 启用 ADC、$\mathcal{L}_o$、Hash+`MLP_h`、Octree+Huffman | 未启用（本阶段边界限定于属性网络与状态管理） |

---

## 4. 参数更新测试结果（`tandt/truck` 真实前向+反向+Adam 更新）

执行命令：
```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python tests/verify_step3_5_optimizer_checkpoint.py
```

### Step 1 与 Step 5 实测更新表

| 参数组 | Step 1 `lr` | Step 1 `grad_norm` | Step 1 `param_norm`（前 $\to$ 后） | Step 1 `update_norm` | Step 5 `grad_norm` | Step 5 `update_norm` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `xyz` | `1.9998e-4` | `0.008458` | `4726.2192 -> 4726.2194` | **`0.112753`** | `0.006148` | **`0.047379`** |
| `feature` | `7.5000e-3` | `0.002488` | `10.4298 -> 12.5008` | **`6.904608`** | `0.000899` | **`3.021004`** |
| `scaling_controller` | `9.9995e-3` | `0.011368` | `2449.0833 -> 2449.2376` | **`5.636880`** | `0.001563` | **`2.481113`** |
| `mlp_opacity` | `1.9997e-3` | `1.155094` | `9.3858 -> 9.3894` | **`0.212146`** | `0.038154` | **`0.097260`** |
| `mlp_color` | `7.9986e-3` | `0.336642` | `9.4124 -> 9.4529` | **`0.861740`** | `0.037048` | **`0.423580`** |
| `mlp_rotation` | `4.0000e-3` | `0.829741` | `9.4363 -> 9.4434` | **`0.390405`** | `0.003495` | **`0.170044`** |
| `mlp_scaling` | `4.0000e-3` | `0.313333` | `9.3813 -> 9.3881` | **`0.392061`** | `0.007246` | **`0.188553`** |
| `mlp_oct` | `8.0000e-3` | `0.000000` | `6.7899 -> 6.7899` | **`0.000000`** | `0.000000` | **`0.000000`** |

结论：7 个活跃参数组在真实损失反传后全部产生有限梯度并完成有效更新；`mlp_oct` 因 `zero_placeholder` 绕过机制，梯度与更新量严格为 `0.0`。

---

## 5. Checkpoint 保存和恢复结果

### 5.1 序列化架构元数据与严格版本拒绝机制

`capture()`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L497-L539)）与 `save_mlp_checkpoints()`（L666-L681）完整保存并校验：
- `format_name = "smol_gs_abstract_gaussian"`、`format_version = 3`、`decoder_version = "smol_gs_v3_step3"`、`iteration`；
- `config`: `feat_dim`, `octree_depth`, `octree_code_dim`, `octree_embedding_dim`, `augmented_feature_dim`, `mlp_hidden_dim`, `octree_hidden_dim`, `mlp_num_layers`, `pos_encoding_mode`, `feat_init_std`, `scale_xyz_lr_by_extent`；
- `lr_configs`、`optimizer_hyperparams`、全部 5 个 MLP 权重（`strict=True` 加载）以及全部 Adam `exp_avg`/`exp_avg_sq`/`step` 状态。

**不兼容检查点实测拦截**：
- 加载 Step 2 `format_version=2` 字典或 MLP checkpoint 时，直接抛出 `ValueError`：
  `"Incompatible checkpoint format_version=2 (Step 2 temporary 12-dim 4-MLP decoder): cannot silently load into Step 3 formal 20-dim 5-MLP decoder (format_version=3)."`
- 加载原版 HAC++ tuple checkpoint 时抛出 `ValueError`：
  `"Invalid checkpoint format: expected Smol-GS dict checkpoint, got tuple (legacy HAC++ tuple checkpoints are rejected)."`
- 代码中不存在任何 `strict=False` 加载路径。

### 5.2 断点保存（Step 5）与继续训练（Step 6–10）实测对比

1. **Step 5 即时恢复精度（`outputs/step3_5_verify/ckpt_step5.pth`）**：
   - `restored_iter = 5`（与保存步完全一致）；
   - 模型参数最大绝对差：`param_max_diff = 0.0`；
   - Adam 优化器状态（`exp_avg`, `exp_avg_sq`, `step`）最大绝对差：`adam_state_max_diff = 0.0`；
   - 同相机预测属性最大绝对差：`colors = 0.0`, `opacity = 0.0`, `scales = 0.0`, `rotations = 0.0`；
   - 同相机渲染图最大绝对差：`render_restore_max_diff = 0.0`（[cam0_step5_before.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_5_verify/cam0_step5_before.png) vs [cam0_step5_after_restore.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_5_verify/cam0_step5_after_restore.png)）。

2. **恢复后继续训练轨迹（Step 6–10，原模型 vs 恢复模型并行对比）**：

| Step | 原模型 Loss | 恢复模型 Loss | Loss 绝对差 | 8 组 LR 最大差 |
| :--- | :--- | :--- | :--- | :--- |
| `6` | `0.28453654` | `0.28453654` | `0.0` | `0.0` |
| `7` | `0.27140713` | `0.27140713` | `0.0` | `0.0` |
| `8` | `0.27754188` | `0.27754188` | `0.0` | `0.0` |
| `9` | `0.26172975` | `0.26172978` | `2.98e-08` | `0.0` |
| `10` | `0.26679659` | `0.26679659` | `0.0` | `0.0` |

- Step 10 最终对照：参数最大绝对差 `2.91e-05`、渲染图最大绝对差 `2.34e-04`（[cam0_step10_orig.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_5_verify/cam0_step10_orig.png) vs [cam0_step10_resumed.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_5_verify/cam0_step10_resumed.png)）。
- **数值容差说明**：Step 5 即时恢复阶段达到逐比特精确一致（`0.0`）；Step 9 起出现约 `3e-8` 量级浮点尾数漂移并经多步 Adam 放大至 `2.9e-5` 权重差，源于 CUDA 光栅化器反向传播内部 `atomicAdd` 归约顺序的非确定性，属于正常预期范围内（容差 `< 1e-3`）。

### 5.3 单元测试全集验证

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_attribute_decoder.py tests/test_smol_representation.py tests/test_smol_renderer.py -v
```
结果：**`Ran 22 tests in 2.789s — OK`**（全部通过）。

---

## 6. 暂未启用的网络及原因

1. **`mlp_oct`**：已正确构造（`48 -> 64 -> 64 -> 8`）、纳入 `SmolGaussianModel` 参数注册、8 组 Adam 优化器（`lr = 0.008`）、LR Scheduler 与 `FORMAT_VERSION=3` 序列化；但在当前 `zero_placeholder` 正式训练占位模式下被显式绕过，不参与损失与梯度更新（待 Step 4 接入真实 48 维 Morton Code 后直接切换 `pos_encoding_mode="octree_code"` 启用）。
2. **`MLP_h` 与 `Hash`**：属于论文 Sec. 3.4 的特征/尺度熵模型压缩阶段网络（Stage 4），超出 Step 3 范围，当前未实现。

---

## 7. 尚未解决的问题

1. **`train.py` 与 `scene/__init__.py` 尚未接通 `--representation smol`**：目前正式属性预测网络与渲染器已通过独立的真实场景脚本验证，但主命令行 `train.py` 仍保持原始 HAC++ 入口未改动，留待 Step 3 最终集成或下一里程碑按分支接入。
2. **真实 Octree Positional Encoding（Step 4）与密度控制/压缩（后续阶段）**：尚未接入真实八叉树编码、ADC 克隆/剪枝、$\mathcal{L}_o$ 与算术编码。
3. **工程假设待后续完整 30k 训练对照确认**：`scale_xyz_lr_by_extent`（默认 `False`）、`log-space` `_scaling_controller` 及 `Layers=3` 解释均已在设计中标注为工程假设，需在完成完整 30k–35k 训练阶段后对比基准指标进一步核实。
