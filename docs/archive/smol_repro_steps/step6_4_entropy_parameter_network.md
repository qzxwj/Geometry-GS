# Step 6.4：Smol-GS `MLP_h` 概率预测网络实现与验证报告

> **任务边界声明**：本阶段严格围绕 `MLP_h` 概率参数及量化步长预测、统一上下文接口 `predict_entropy_parameters` 及参数管理集成展开，**未执行属性量化、NLL 速率损失计算或算术熵编码**，未修改 `MLP_o / MLP_c / MLP_r / MLP_s / MLP_oct`、原始 HAC++ 代码路径或既有 20k Checkpoint。

---

## 1. `MLP_h` 网络结构

在 [utils/smol_entropy_model.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_entropy_model.py#L298-L410) 中实现 `SmolProbabilityMLP`，严格遵循 Smol-GS v3 Appendix A.4 Table A6 与 Step 6.2 定稿设计：

- **层结构**：`Linear(96, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 8 + 2*C)`（默认 `C = 8` 时输出维度为 `24`）。
- **层类型与激活约束**：恰好包含 3 个 `nn.Linear` 层与 2 个隐藏层 `nn.ReLU(inplace=True)`，**输出层不使用统一激活函数**；严禁 Dropout、BatchNorm、LayerNorm、Attention、自回归网络或 HAC++ Offset/Mask 分支。
- **步长行零初始化**：通过 `_init_step_adjustment_rows_zero()` 将最后一层第 `2*C+6 : 2*C+8` 两行的权重与偏置显式置 `0.0`，确保首次前向直接输出预设基础步长（`Q_base_feature = 0.5`, `Q_base_scaling = 0.1`）。
- **统一接口**：通过 [SmolEntropyContextModel.predict_entropy_parameters](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_entropy_model.py#L469-L535) 将 Step 6.3 的 [SmolBinaryHashGrid](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py#L365) 与 `SmolProbabilityMLP` 串联为单一数学接口，训练（`train`）、评估（`eval`）、编码（`encode`）与解码（`decode`）共用同一前向公式，其中推理/编解码模式自动关闭 autocast 与 TF32 并支持沿点云维 `chunk_size` 分块。

---

## 2. 输出拆分规范

在 [SmolProbabilityMLP.split_and_parameterize](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_entropy_model.py#L366-L408) 中严格执行 Python 左闭右开切片，并封装为结构化输出对象 `EntropyParameters`：

| 切片（通用 / $C=8$） | 字段名 | Shape | 数据域与语义 |
| --- | --- | --- | --- |
| `0 : C` (`0:8`) | `feature_mean` | `[N, C]` | Abstract Feature 无约束线性均值 |
| `C : 2*C` (`8:16`) | `feature_std` | `[N, C]` | 经 `softplus + 1e-6` 激活后的正值**标准差** |
| `2*C : 2*C+3` (`16:19`) | `scaling_mean` | `[N, 3]` | **log-space** 尺度控制器均值 |
| `2*C+3 : 2*C+6` (`19:22`) | `scaling_std` | `[N, 3]` | **log-space** 尺度控制器正值**标准差** |
| `2*C+6 : 2*C+7` (`22:23`) | `feature_quant_adjustment` / `feature_step` | `[N, 1]` | 逐 Gaussian 共享特征步长调整 logit 与正值步长 |
| `2*C+7 : 2*C+8` (`23:24`) | `scaling_quant_adjustment` / `scaling_step` | `[N, 1]` | 逐 Gaussian 共享 log-scale 步长调整 logit 与正值步长 |

- **广播语义澄清**：`EntropyParameters` 提供显式广播辅助方法 `broadcast_feature_step()`（`expand(-1, C)` -> `[N, C]`）与 `broadcast_scaling_step()`（`expand(-1, 3)` -> `[N, 3]`），属于单一标量步长沿特征维的视图广播，**不将其误称为逐通道独立预测的 $C$ 个或 $3$ 个步长**。

---

## 3. 概率参数化公式

1. **均值（Mean）**：`feature_mean` 与 `scaling_mean` 直接使用 `MLP_h` 线性输出，无激活函数，覆盖 $(-\infty, +\infty)$。
2. **标准差（Standard Deviation）**：虽然论文公式记对角协方差为 $\bm{\Sigma}_{\mathbf{f}}$，实际 Gaussian CDF 接收**标准差 $\sigma$**（协方差对角元为 $\sigma^2$，明确标注 `std_parameterization = "standard_deviation"`，防止误开方或误平方）。采用严格正值映射（工程选择）：
   $$\sigma = \mathrm{softplus}(\text{raw\_sigma}) + \sigma_{\min} = \ln\bigl(1 + e^{\text{raw\_sigma}}\bigr) + 10^{-6}$$
   - **值域与梯度**：严格位于 $(10^{-6}, +\infty)$；相比 HAC++ 的硬截断 `clamp(min=1e-9)`，本公式在任意负向输入下均保持平滑非零梯度 $\mathrm{sigmoid}(\text{raw\_sigma}) > 0$，且在大正值时呈线性增长不会因 `exp()` 上溢。

---

## 4. Quantization Step 定义

对于属性组 $a \in \{f, \log s\}$，采用带严格正下限的 `tanh` 有界自适应调制公式（工程选择）：
$$Q_a = Q_{\min} + (Q_{\text{base}, a} - Q_{\min}) \cdot \bigl(1 + \tanh(\text{raw\_Q}_a)\bigr)$$

| 属性组 | `Q_min` | `Q_base` | 值域范围 | 首步输出（零初始化） |
| --- | :---: | :---: | :---: | :---: |
| `feature_step` (`[N, 1]`) | `1e-6` | `0.5` | `[1e-6, 1.0 - 1e-6]` | `0.5` |
| `scaling_step` (`[N, 1]`) | `1e-6` | `0.1` | `[1e-6, 0.2 - 1e-6]` | `0.1` |

- **性质验证**：无重复激活；导数 `(Q_base - Q_min) * sech^2(raw_Q)` 在核心自适应区间平滑可微；在极端 logits `±1e4` 下输出严格有界且正，无 `NaN`/`Inf`。

---

## 5. 参数量与优化器参数管理

在 [SmolEntropyContextModel](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_entropy_model.py#L413) 与 [SmolGaussianModel](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L517-L710) 中实测参数总量及管理状态：

| 模块 | 参数张量数 | 精确标量参数量 | Float32 内存 (Bytes / MB) | 优化器组名与时钟 |
| --- | :---: | ---: | ---: | --- |
| `hash_grid` (`SmolBinaryHashGrid`) | `4` | `1,766,272` | `7,065,088` / `6.7378` | `"hash"`（局部时钟 `start=20000, horizon=30000`, `0.005 -> 1e-5`） |
| `mlp_h` Layer 0 (`96 -> 128`) | `2` | `12,416` | `49,664` | `"mlp_h"`（同上） |
| `mlp_h` Layer 2 (`128 -> 128`) | `2` | `16,512` | `66,048` | `"mlp_h"` |
| `mlp_h` Layer 4 (`128 -> 24`) | `2` | `3,096` | `12,384` | `"mlp_h"` |
| `mlp_h` 小计 | `6` | **`32,024`** | `128,096` / `0.1222` | — |
| **熵上下文总计** | **`10`** | **`1,798,296`** | `7,193,184` / `6.8600` | 与原有 8 组共同组成 **10 组**（`9,772,113` 元素，在 `N=563,413` 下） |

- **参数状态明确声明**：当前尚未接入 NLL 压缩训练，因此在 `SmolGaussianModel.audit_optimizer_state()` 中将 `"hash"` 与 `"mlp_h"` 的状态显式标为 `registered_idle_no_nll_yet`（`active_in_current_mode = False`），直到 Stage 4 NLL 损失接入后再由优化器驱动更新；同时 `capture()` / `restore()` 仅在挂载 `entropy_context` 时持久化该字段，完全兼容原有 20k `v3` 检查点。

---

## 6. 单元测试与回归测试结果

运行全套 Step 6.4 单元测试与既有模块回归测试：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest \
  tests/test_smol_entropy_model.py \
  tests/test_smol_hash_grid.py \
  tests/test_smol_representation.py \
  tests/test_smol_stage_scheduler.py \
  tests/test_smol_stage_entry.py -v
```

- **结果**：**`Ran 44 tests in 18.024s — OK`**（全部通过，零失败、零跳过）。
- **Step 6.4 专项 10 项测试（[tests/test_smol_entropy_model.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_entropy_model.py)）覆盖情况**：
  - `test_A`：验证 3 层 Linear + 2 ReLU 无多余正则/注意力层及精确参数量（`32,024` / `1,766,272` / `1,798,296`）。
  - `test_B`：验证 `N ∈ {0, 1, 17, 512}` 与 `C ∈ {4, 8, 16}` 下 `MLP_h` 输出 `[N, 8 + 2*C]`。
  - `test_C`：验证 6 组输出与 2 组调整量切片及共享步长 `broadcast_feature_step` / `broadcast_scaling_step` 视图语义。
  - `test_D`：验证 `std >= 1e-6`、步长严格正值且初始精确为 `0.5` / `0.1`、`std_parameterization == "standard_deviation"`。
  - `test_E`：验证 `±1e4` 极端 logits 与 `±1e4` 极端越界坐标下无 `NaN`/`Inf`，全部满足有界正值约束。
  - `test_F`：验证随机置换输入坐标后全部 6 组预测按完全一致顺序重排（最大差 `0.0`）。
  - `test_I`：验证 `SmolEntropyContextModel.save_weights/load_weights` 最大差 `0.0`；验证 `SmolGaussianModel` 挂载 10 组优化器、局部时钟 LR（`20k -> 0.005`, `30k -> 6.300e-4`, `35k -> 2.236e-4`）及完整 Checkpoint 存取恢复误差 `0.0`。
  - `test_J`：验证同一批形状下 `eval`、`encode`、`decode` 共用接口输出逐比特一致（`0.0`），分块 `chunk_size=64` 与全量 `211` 差异 `< 1e-6`。

---

## 7. 梯度传播测试

- **`test_G`（Mean、Std、Step 独立头梯度）**：向 `split_and_parameterize` 注入 `raw_sigma = -10.0` 验证 `softplus` 在深负区仍有严格非零梯度；分别对全部 6 个输出头求损失反传，第 1 步末层输出权重（含 Q 头 `22:24` 两行）均获非零有限梯度；对于零初始化的 Q 头权重行，更新 1 步使权重脱离零点后，第 2 步上游隐藏层 `mlp_h.net[0]` 即获得非零有限梯度（符合线性层零权重链式法则预期）。
- **`test_H`（Hash Grid + `MLP_h` 联合梯度）**：通过 `predict_entropy_parameters(xyz, detach_coords=True)` 构造联合损失并反传，`hash_grid` 4 张子表与 `mlp_h` 6 个张量全部获得非零有限梯度并经 `Adam.step()` 真实更新，同时 `xyz.grad` 保持 `None`。

---

## 8. 真实场景参数分布与性能（`tandt/truck` 20k Checkpoint, `N = 563,413`）

执行诊断脚本：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python tests/verify_step6_4_entropy_network.py
```

### 8.1 真实 20k 场景 7 组参数分布（未经 NLL 训练前的随机初始化基准态）

结果记录于 [step6_4_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step6_4_verify/step6_4_summary.json)：

| Tensor | Shape | Min | Median | Max | Mean | Std |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `hash_feature` | `[563413, 96]` | `-1.0000` | `0.0031` | `1.0000` | `0.0030` | `0.6030` |
| `feature_mean` | `[563413, 8]` | `-0.3248` | `-0.0285` | `0.3074` | `-0.0269` | `0.0821` |
| `feature_std` | `[563413, 8]` | `0.5671` | `0.6968` | `0.8266` | `0.6951` | `0.0283` |
| `feature_step` | `[563413, 1]` | `0.5000` | `0.5000` | `0.5000` | `0.5000` | `0.0000` |
| `scaling_mean` | `[563413, 3]` | `-0.1808` | `0.0635` | `0.2784` | `0.0600` | `0.0515` |
| `scaling_std` | `[563413, 3]` | `0.5299` | `0.6685` | `0.8367` | `0.6733` | `0.0348` |
| `scaling_step` | `[563413, 1]` | `0.1000` | `0.1000` | `0.1000` | `0.1000` | `0.0000` |

### 8.2 延迟、显存与一致性

- **20k 迁移与局部时钟实测**：`global_step = 20000` 时旧 8 组保持全局调度（例如 `xyz = 2.714e-5`、`feature = 7.5e-3`、`scaling_controller = 3.420e-3`），新 2 组 `hash` 与 `mlp_h` 准确以 `0.005` 起跑；`oob_point_count = 0`。
- **联合前反向耗时与显存（`N = 563,413`）**：`Forward` 均值 `75.56 ms`（min `59.83 ms`），`Backward` 均值 `83.15 ms`（min `67.08 ms`），`Total` 均值 `158.70 ms`；峰值显存增量 `1411.28 MB`（峰值 `1997.37 MB`）。
- **分块与存取一致性**：`chunk_size = 65536` 与全量差异 `<= 1.19e-7`（步长误差 `0.0`）；Checkpoint 存取冷加载后 6 组输出最大误差均为 **`0.0`**。

---

## 9. 论文歧义的处理方式

| 论文歧义点 | 本阶段处理与明确标注 |
| --- | --- |
| **Table A6 `8+2*C=24` 维 vs Sec. 3.4 正文 “per-dimension step size”（33 维）** | 严格按 Table A6 输出 `24` 维并按 `8+8+3+3+1+1` 拆分，**不擅自扩为 33 维**；明确标注两个步长 head 为“逐 Gaussian 共享标量步长”的工程假设。 |
| **论文协方差符号 $\bm{\Sigma}_{\mathbf{f}}$ 与实际参数含义** | 明确网络经 `softplus + 1e-6` 输出的是**标准差 $\sigma$**（`std_parameterization = "standard_deviation"`），对角协方差为 $\sigma^2$，防止下游重复开方或错误平方。 |
| **论文未公开 `Std` / `Step` 正值激活、基础步长与 `Hash/MLP_h` 局部时钟** | 按 Step 6.2 裁决将 `softplus + 1e-6`、`1e-6 + (Q_base - 1e-6)*(1 + tanh(raw_Q))`、`Q_base_f=0.5`、`Q_base_log_s=0.1`、log-space `scaling_mean/std` 及 `start_step=20000, horizon=30000` 局部时钟全部明确标为**工程选择**而非论文明文规定。 |
