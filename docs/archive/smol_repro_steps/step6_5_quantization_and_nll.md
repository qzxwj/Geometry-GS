# Step 6.5：Adaptive Quantization 与 Gaussian NLL 实现与验证报告

本文记录 Smol-GS Step 6.5 的数学实现、代码改动、单元测试、梯度验证及真实场景短程联合优化结果。所有设计严格承接 [Step 6.2 架构设计](file:///home/lsh/Data/xwj/Geometry-GS/docs/step6_2_compression_design.md)、[Step 6.3 Binary Hash Grid](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py) 与 [Step 6.4 MLP_h 概率网络](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_entropy_model.py)，核心代码实现于 [smol_quantization.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_quantization.py) 和 [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py)。

## 1. 量化数学定义

针对每个 Abstract Gaussian $i \in \{1, \dots, N\}$，压缩模块处理两组底层连续参数：Abstract Feature $f_i \in \mathbb{R}^C$（默认 $C = 8$，对应 `SmolGaussianModel._feature`）以及对数空间尺度控制量 $\log s_i \in \mathbb{R}^3$（对应 `SmolGaussianModel._scaling_controller`）。由 Step 6.4 的 `SmolProbabilityMLP` 输出每个高斯共享的逐向量正向步长 $Q_{f,i} \in \mathbb{R}_{>0}^{1}$ 与 $Q_{s,i} \in \mathbb{R}_{>0}^{1}$，通过按通道广播分别作用于 8 维特征与 3 维对数尺度。

统一量化接口包含以下四种模式，全部通过新建 Tensor 输出结果，绝不就地覆盖 `nn.Parameter`：

- `training_quantization(raw, step)`：通过加性均匀噪声模拟量化误差：
  $$z = a + u \cdot Q, \quad u \sim \mathcal{U}(-0.5, 0.5)$$
- `symbol_generation(raw, step)`：以不计算梯度的方式将连续参数映射为 `torch.int32` 整数符号：
  $$k = \operatorname{round}\!\left(\frac{a}{Q}\right)$$
  使用 PyTorch 在 CPU 与 CUDA 上一致的 ties-to-even（半整数向偶数舍入）规则，并在启用 `check_bounds=True` 时显式校验 `step > 0`、数值有限性以及 $|k| \le 2^{23} - 1 = 8388607$。
- `dequantization(symbols, step)`：根据整数符号与共享步长重建连续代理向量：
  $$\hat{z} = k \cdot Q$$
- `hard_quantization(raw, step)`：依次执行 `symbol_generation` 与 `dequantization`，同时返回重建张量 $\hat{z}$ 与 `int32` 符号矩阵 $k$。

## 2. 训练及推理量化差异

| 模式 | 触发入口 | 量化前向行为 | 整数符号输出 | NLL 评估输入 | 梯度行为 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `train` | `prepare_compression_batch(model, mode="train")` | $z = a + \mathcal{U}(-0.5, 0.5) \cdot Q$ | `None` | $z$ | $\frac{\partial z}{\partial a} = 1,\ \frac{\partial z}{\partial Q} = u$ |
| `eval` / `eval_hard` | `prepare_compression_batch(model, mode="eval_hard")` | $\hat{z} = \operatorname{round}(a / Q) \cdot Q$ | `[N, C]`、`[N, 3]` 的 `int32` | $\hat{z}$ | 评估阶段常配 `no_grad`；重建保留 $\frac{\partial \hat{z}}{\partial Q} = k$ |
| `encode` | `prepare_compression_batch(model, mode="encode")` | 同 `eval_hard` | 返回供后续算术编码使用的 `int32` | $\hat{z}$ | 仅提取确定性符号与码率评估 |
| `decode` | `prepare_compression_batch(model, mode="decode", feature_symbols=..., scaling_symbols=...)` | 不读取原始连续属性，仅执行 $k \cdot Q$ | 直接透传输入符号 | $k \cdot Q$ | 独立端到端解码校验路径 |

训练期前向带均匀随机扰动，推理评估与编解码则严格执行确定性整数舍入。两阶段虽然在加噪与硬舍入形态上不同，但都基于同一套 `MLP_h` 步长 $Q$ 与同一套非重叠区间高斯概率模型对齐码率与失真。

## 3. STE 或 Noise 实现依据

本阶段选择 **Additive Uniform Noise**（加性均匀噪声）作为训练期量化近似，而非 HAC 原始代码 `utils/encodings.py` 中的 `STE_multistep`（`round` STE）：

1. 原始 HAC 的 `STE_multistep.forward` 接收 3 个参数 `inputs, step, half`，而 `STE_multistep.backward` 仅返回 2 个梯度 `grad_output, grad_step`，且在概率模型和步长共同优化时存在参数接口与梯度回传契约缺陷，无法直接安全复用于多分支共享步长。
2. 遵循 [Step 6.2 架构设计](file:///home/lsh/Data/xwj/Geometry-GS/docs/step6_2_compression_design.md) 锁定方案，连续加性均匀噪声 $z = a + u \cdot Q$ 天然可微且无不可导边界：属性梯度 $\frac{\partial z}{\partial a} = 1$ 恒定回传，步长梯度 $\frac{\partial z}{\partial Q} = u$ 使重建损失与 NLL 率损失能够同时对 $Q_f$ 与 $Q_s$ 施加双向制衡，防止步长坍缩到极小值或无约束膨胀。
3. 硬舍入 `STE` 也未与微步长噪声混用，避免训练期量化误差零均值假设与熵模型分布区间错位。

## 4. Scaling Controller 量化域

结合 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) 与 [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) 源码核验结果，`SmolGaussianModel` 内部存在两个访问器：

- `model.get_scaling_controller_raw` 返回底层可训练参数 `self._scaling_controller`，处于对数空间，Stage 1–3 训练与 20k Checkpoint 中通过 `project_log_scaling_controller` 约束在 $[-12.0, 5.0]$。
- `model.get_scaling_controller` 返回 `torch.exp(self._scaling_controller)`，即物理空间尺度；`smol_renderer.py` 默认读取该物理尺度，并以 `scaling_controller_is_log=False` 调用 `SmolAttributeDecoder.decode_attributes`。

因此 Step 6.5 严格执行以下单次指数激活管线，杜绝重复 `exp()`：

1. 量化与 NLL 均直接在 **log-space** `model.get_scaling_controller_raw` 上进行（使用基准步长 $Q_{\text{base}, \log s} = 0.1$）。
2. 得到训练噪声样本或硬解码重建值 `quantized_log_scaling` 后，由 `activate_quantized_scaling_controller` 执行**唯一一次** `torch.exp(quantized_log_scaling)`，并在启用 `check_finite=True` 时严格检查有限性与严格正性，不做静默 `clamp` 掩盖溢出错误。
3. 将激活后的物理空间张量 `effective_scaling_controller` 作为 `override_scaling_controller` 传入 `render_smol`，从而进入 `SmolAttributeDecoder` 与 `GaussianRasterizer`。

## 5. Gaussian Likelihood

给定连续值或量化符号中心 $x$、均值 $\mu$、标准差 $\sigma$ 与步长 $Q$，定义区间半宽 $h = 0.5 Q$ 与中心偏差 $c = x - \mu$。为消除常规右尾 $\Phi(z_+) - \Phi(z_-)$ 在远离均值时因 $1 - \dots$ 引发的浮点有效位数消减灾难，[smol_quantization.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_quantization.py) 利用正态分布关于 0 的对称性，统一折叠至左尾计算互补误差函数：

$$z_{\text{upper}} = \frac{-|c| + h}{\sigma}, \quad z_{\text{lower}} = \frac{-|c| - h}{\sigma}$$

$$p_{\text{raw}} = \frac{1}{2}\operatorname{erfc}\!\left(\frac{-z_{\text{upper}}}{\sqrt{2}}\right) - \frac{1}{2}\operatorname{erfc}\!\left(\frac{-z_{\text{lower}}}{\sqrt{2}}\right)$$

随后通过纯 GPU 自定义算子 `ProbabilityLowerBound` 施加数值下界 $p_{\min} = 10^{-6}$：

- 前向：$p = \operatorname{clamp}(p_{\text{raw}}, \min=p_{\min})$。
- 反向：当 $p_{\text{raw}} \ge p_{\min}$ 或传入梯度 $\frac{\partial \mathcal{L}}{\partial p} < 0$ 时直通梯度，否则置零。由于 NLL 目标 $\mathcal{L}_{\text{rate}} = -\log_2 p$ 的反向梯度恒负，任何跌入下界尾部的样本仍能持续获得将概率推升出下界的有效梯度，同时彻底避开了原始 HAC `Low_bound` 中因 `grad1[x < 1e-6] = 0` 与潜在 CPU/设备同步导致的隐患。

## 6. NLL 聚合和单位

高斯负对数似然率损失 `compute_gaussian_nll_rate_loss` 按每个高斯逐维度计算码长并按活跃高斯总数 $N$ 聚合：

$$R_f = \frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} -\log_2 p_{f,ic}, \quad R_s = \frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{3} -\log_2 p_{s,ij}, \quad \mathcal{L}_{\text{rate}} = R_f + R_s$$

具体聚合规范如下：

1. 对数底数严格为 2，结果单位明确标记为 `bits/splat`。
2. 对每个高斯的 $C=8$ 维特征通道和 3 维对数尺度通道分别**求和**后除以 $N$，既不除以总通道数 $C + 3 = 11$，也不在模块内部乘以全局正则权重 $\lambda_q$。
3. 联合训练损失在外部明确组合为 $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recon}} + \lambda_q \cdot \mathcal{L}_{\text{rate}}$（短程实景验证中采用 $\lambda_q = 5 \times 10^{-4}$）。

## 7. 论文 Equation 7 差异说明

Smol-GS v3 原文 Equation (7) 将离散格点概率写成以 $\pm Q$ 为积分半宽的区间：$\Phi\!\left(\frac{x - \mu + Q}{\sigma}\right) - \Phi\!\left(\frac{x - \mu - Q}{\sigma}\right)$。在整数网格 $k \in \mathbb{Z}$ 上，区间 $[kQ - Q, kQ + Q]$ 的长度为 $2Q$，相邻格点间存在长度 $Q$ 的重叠区域，导致全局离散概率总和 $\sum_{k \in \mathbb{Z}} P_{\text{Eq.7}}(k) \approx 2.0$，不满足概率质量函数归一性，无法直接构造成合法累积分布函数输入算术编码器，且会系统性低估比特率。

本实现遵循 Step 6.2 审定结论：

1. 所有主训练 NLL 损失、评估码率与编解码 CDF 一律采用互斥划分区间 $[kQ - 0.5Q, kQ + 0.5Q]$（即 `interval_half_width_scale=0.5`），保证 $\sum_{k \in \mathbb{Z}} P(k) = 1.0$。
2. 原文 $\pm Q$ 口径被严格隔离在只读 `@torch.no_grad()` 诊断字段 `eq7_diagnostic` 中，仅在显式设置 `include_eq7_diagnostic=True` 时计算，永远不进入梯度图与码表。真实 20k 场景 50 步联合训练后的实测对比表明：互斥划分真值码率为 `40.5260 bits/splat`，而 Eq. 7 重叠口径仅读出 `29.5581 bits/splat`，二者比值为 `0.7294`。

## 8. 数学单元测试

全部自动化测试位于 [test_smol_quantization_and_nll.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_quantization_and_nll.py)，执行以下命令通过全套回归验证（共 50 项测试，`Ran 50 tests in 19.567s — OK`）：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_quantization_and_nll.py tests/test_smol_entropy_model.py tests/test_smol_hash_grid.py tests/test_smol_renderer.py tests/test_smol_stage_scheduler.py tests/test_smol_stage_entry.py -v
```

Step 6.5 新增 6 组核心测试结论如下：

- `test_a_hard_quantization_symbols_and_safety_guards`：验证 `1.2 / 0.5 -> symbol=2, hat=1.0`、负数与半整数 ties-to-even 舍入、CPU/CUDA 完全一致性、非正步长拦截、符号范围超限保护（$|k| > 2^{23} - 1$ 抛 `ValueError`）与 `dequantization` 非整数类型拦截。
- `test_b_gaussian_likelihood_reference_and_pmf_normalization`：验证标准正态 $\mu=0, \sigma=1, Q=1, k=0$ 时似然值为 `0.3829249225`、码长为 `1.3848665343 bits`；离散网格上互斥半宽 `0.5*Q` 求和严格为 `1.0`，而 Eq. 7 半宽 `1.0*Q` 求和为 `2.0`；偏离均值 $10\sigma$ 时左右尾正负偏差精度对称且正常触发 `1e-6` 下界。
- `test_c_nll_rate_loss_aggregation_and_eq7_isolation`：验证多高斯批样本精确匹配 `sum(-log2(p)) / N` 聚合规则与 `bits/splat` 单位，且开启 `include_eq7_diagnostic=True` 对主 `rate_loss` 及梯度无任何扰动。
- `test_f_eval_hard_encode_decode_and_single_exp`：验证训练加噪与评估硬量化输出分离、确定性重复一致、`encode -> decode` 在特征/对数尺度/渲染图上误差均为 `0.0`、以及 `decoded["scales"] <= effective_scaling_controller` 证明 `exp()` 仅执行一次。

## 9. 梯度测试

梯度正确性通过 `test_d_finite_difference_gradients_likelihood_and_noise` 与 `test_e_dual_loss_7_target_gradient_matrix` 双重验证：

1. **中心有限差分核验**：在 `float64` 下对 `ProbabilityLowerBound` 掩码语义、`training_quantization` 解析梯度 $\frac{\partial z}{\partial a} = 1$ 与 $\frac{\partial z}{\partial Q} = u$，以及 `compute_gaussian_likelihood` 关于输入值、均值、标准差与步长四个变量的 NLL 梯度全部与有限差分比对至小数点后 6 位一致。
2. **双损失 7 目标梯度解耦矩阵**：

| 梯度接收对象 | 纯 Rate Loss 梯度 | 纯 Recon Loss 梯度（第 1 步步长零初始化后） |
| :--- | :--- | :--- |
| `_xyz` | `None`（`detach_coords=True` 解耦坐标） | 非零（通过光线渲染反传） |
| `_feature` | 非零 | 非零 |
| `_scaling_controller` | 非零 | 非零（单次 `exp()` 反传） |
| `attribute_decoder`（5 个属性/八叉树 MLP） | `None` | 非零 |
| `hash_grid.latent_weights` | 非零 | 非零（经 `Q_f, Q_s` 反传） |
| `mlp_h` | 非零（全部线性层皆有梯度） | 非零（经 `Q_f, Q_s` 反传） |
| 原始 `nn.Parameter` 是否被前向就地覆写 | 否（全等校验通过） | 否（全等校验通过） |

## 10. 短程联合优化结果

通过实景诊断脚本 [verify_step6_5_quantization_nll.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step6_5_quantization_nll.py) 在官方 `tandt/truck` 场景（`--resolution 2`，219 张训练视角，32 张测试视角）与已验收 20k Checkpoint 上执行两阶段实测，输出记录于 [step6_5_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step6_5_verify/step6_5_summary.json)：

### 10.1 Part 1：纯 NLL 率损失拟合（$N = 16384$ 子集，冻结属性优化 `Hash + MLP_h`，80 步）

- 初始硬量化总码率为 `82.4728 bits/splat`，其中 `rate_f = 43.5610`，`rate_s = 38.9118`；`p_min` 截断比例特征为 `4.9622%`，尺度为 `37.2640%`。
- 80 步拟合后硬量化总码率降至 `30.6256 bits/splat`，其中 `rate_f = 15.9122`，`rate_s = 14.7134`；截断比例分别降至 `0.0015%` 与 `0.0081%`，净降幅达 `51.8472 bits/splat`，总耗时 `8.3443 s`，全程无 NaN/Inf。

### 10.2 Part 2：完整 20k Checkpoint 联合短程微调（$N = 563413$，50 步，$\lambda_q = 5 \times 10^{-4}$）

| 评估指标（32 个测试视角） | 微调前初始态（Step 20000） | 50 步联合微调后（Step 20050） | 变化方向 |
| :--- | :--- | :--- | :--- |
| 未量化参考 PSNR / SSIM | `26.8358` / `0.9212` | `26.7113` / `0.9213` | 基本维持未量化画质 |
| 硬量化评估 `eval_hard` PSNR / SSIM | `26.4409` / `0.9121` | `26.4877` / `0.9166` | 量化渲染质量回升 `+0.0467 dB` / `+0.0045` |
| 互斥格点硬量化码率 `rate_loss` | `82.3198 bits/splat` | `40.5260 bits/splat` | 下降 `41.7938 bits/splat` |
| 特征码率 `rate_f` / 对数尺度码率 `rate_s` | `43.4804` / `38.8394 bits/splat` | `24.7900` / `15.7360 bits/splat` | 双分支稳定下降 |
| Eq. 7 对照诊断总码率（仅观测） | `70.9362 bits/splat` | `29.5581 bits/splat` | 比值为 `0.7294` |

资源与一致性观测：

- 50 步平均单步耗时 `416.80 ms/step`（含全图前向/后向栅格化与哈希网络反传），CUDA 峰值显存 `3765.29 MB`。
- `_xyz`、`attribute_decoder`、`_feature`、`_scaling_controller`、`hash_grid`、`mlp_h` 六类参数在 50 步后全部录得真实非零位移（例如 `feature_delta_norm = 176.5377`，`scaling_ctrl_delta_norm = 343.7969`，`hash_delta_norm = 65.6135`，`mlp_h_delta_norm = 5.8318`）。
- 完整 `563413` 个高斯经 `encode -> decode` 往返后，重建特征误差、激活尺度误差、NLL 误差以及测试视角 0 渲染图像素误差全部为 `0.0`。

## 11. 当前数值稳定性问题

1. **`Q_s` 在短程前期贴近上界 `2 * Q_base_log_s = 0.2`**：50 步后 `feature_step` 已明显呈现自适应分化，其分布范围为 `min = 0.1425`、`median = 0.9403`、`max = 1.0000`、`std = 0.3215`；而 `scaling_step` 的统计量为 `min = 0.1538`、`median = 0.1999`、`p95 = 0.2000`、`mean = 0.1998`，多数高斯仍紧贴 `0.2` 上限。这是因初期未经预热的 `MLP_h` 面对大动态范围对数尺度时，率损失倾向于把对数尺度量化步长推向最大值。Step 6.7 长程 10k 联合训练需关注此现象，必要时可观察 `eval_hard` 在各 $\lambda_q$ 下的尺度失真灵敏度，评估是否需要增大或放开 `Q_base_log_s = 0.1` 的上界。
2. **微弱初始截断残留与尺度越界投影计数**：初始化阶段约 `37.04%` 的对数尺度分支概率触发 `1e-6` 下界，50 步联合训练后已降至 `0.0036%`，特征分支降至 `0.0180%`；单步中通过 `project_log_scaling_controller` 约束至 `[-12.0, 5.0]` 发生越界修正的数目从首步 `469` 个收敛到第 50 步 `35` 个，证明加性均匀噪声配合投影可维持数值闭环稳定。
3. **跨规模批处理浮点舍入差异**：当开启 `chunk_size` 分块推理 `MLP_h` 与 NLL 时，由于矩阵乘累加顺序存在 1-ULP 差别，`chunk_size=32` 与全量并行结果的偏差在 `1e-5` 量级以内，真实算术编解码阶段需保证编码端与独立解码端在一致输入组织或容差范围内生成相同步长。
