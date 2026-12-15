# 第一步方案：去除 `MLP_s` 与原生三轴有序 `Scale` 存储表示

> **文档状态**：第一步方案已定稿（含超参数配置与论文消融-对比实验规划；当前仅完成方案设计，尚未修改业务代码或启动实验）  
> **更新日期**：2026-12-10  
> **适用仓库**：`/root/autodl-tmp/Geometry-GS-dev`（严格与只读基线仓 `/root/autodl-tmp/Geometry-GS` 隔离）

---

## 1. 背景与问题

1. **纯坐标局部几何先验存在形态混淆**
   - 当前解码端仅依靠量化高斯中心坐标 $\hat{x}$ 提取局部结构特征（如线性度、平面度、散乱度）。
   - 在真实场景（如 `bicycle`）可视化诊断中，仅靠坐标只能反映“点集排布的宏观几何”，无法分辨单个高斯的微观形态：例如**草地**（单个高斯多为针状，但宏观铺成薄层）与**长椅栅条**（细杆排成曲面/平面）均被误判为高平面度，与硬质**柏油路**混淆。
   - 因此，后续研究主线计划在解码端将**部分已解码尺度信息 + 高斯坐标**共同输入局部先验模块，再以该先验辅助预测其余未解码尺度，从而兼顾结构判别准确性与整体压缩率（该分步预测与分层设计属于第二步，见 [step2_hierarchical_scale_prior_coding.md](file:///root/autodl-tmp/Geometry-GS-dev/plan/step2_hierarchical_scale_prior_coding.md)）。

2. **当前 Smol-GS 尺度存储表示存在两类结构性障碍**
   - **障碍一：尺度职责分裂与表示冗余**  
     当前仓库（[smol_gaussian_model.py](file:///root/autodl-tmp/Geometry-GS-dev/scene/smol_gaussian_model.py)、[smol_attribute_decoder.py](file:///root/autodl-tmp/Geometry-GS-dev/scene/smol_attribute_decoder.py#L549-L557)）在 `scales.smolac` 中逐点存储 3 维对数尺度上界控制器 `_scaling_controller`（在已完成基线 `.zip` 中约占总体积的 `20%~23%`），但渲染时的最终尺度仍需经过视角相关网络 `MLP_s` 调制：
     $$\mathbf{s}^* = \exp(\log \mathbf{s}_{\text{ctrl}}) \odot \sigma(\mathrm{MLP}_s(\mathbf{f}^*))$$
     这使得高斯的真实各向异性形态可能被分散在 `_scaling_controller`、`MLP_s` 与 `_feature` 中，存盘的尺度流未必直接对应高斯的真实微观形状。
   - **障碍二：三轴无序带来的排列冗余**  
     与原始 3DGS 一样，三轴尺度 `(s_x, s_y, s_z)` 与旋转绑定，同一三维椭球存在 6 种轴排列等价表示（参考 *Eliminating Geometric Representation Redundancy for 3D Gaussian Splat Coding*）。如果不做规范化，相邻两个形状完全相同的高斯可能将最长轴放在不同通道，既破坏尺度通道的物理语义，也不利于后续的局部统计与熵预测。
   - **Smol-GS 特有的架构约束**  
     Smol-GS 不显式存储四元数数组，旋转由 `MLP_r(f*)` 现场预测。因此**不能**沿用原始显式 3DGS“自由训练后再事后对 `Scale` 排序并置换四元数”的做法，否则会造成 `MLP_r` 输出旋转与排序后尺度轴错位。

---

## 2. 第一步方案的目标

1. **统一尺度表示**：彻底移除 `MLP_s`，消除 `_scaling_controller` 与 `MLP_s` 之间的职责分裂，让存储的 `Scale` 直接代表高斯的真实渲染尺度（训练、存储、解码、渲染四端严格一致）。
2. **原生消除尺度轴排列冗余**：在训练与存储表示层原生强制三轴有序 $s_1 \ge s_2 \ge s_3 > 0$，消除 6 种轴排列冗余，使三个通道具备稳定且明确的物理语义（最长轴、次轴、最短轴）。
3. **适配熵模型与压缩链路**：针对主尺度与形状差分的不同失真敏感度，拆分自适应量化步长，为后续第二步（尺度分层编码 + 结合坐标与已解码尺度的局部先验）打下干净、无歧义的表示底座。

---

## 3. 方案详细设计

> 本节明确区分 **【已确定】** 与 **【备选 / 待微调】**。

### 3.1 移除 `MLP_s`（【已确定】）

- **【已确定】主方案彻底移除 `MLP_s`**：从 `SmolAttributeDecoder`（[smol_attribute_decoder.py](file:///root/autodl-tmp/Geometry-GS-dev/scene/smol_attribute_decoder.py)）中移除 3 维独立缩放网络 `MLP_s`（及对应优化器参数组与权重序列化项）。渲染时直接使用由尺度存储表示还原出的 3 维真实 `Scale`。
- `MLP_opacity`、`MLP_color`、`MLP_rotation`、`MLP_oct` 保持原有角色不变（仍保留外观、不透明度、旋转的视角相关性）。
- **【备选 Plan B】**：仅当后续实验发现完全静态尺度在远近景/边缘造成明显 PSNR 下降时，再考虑启用 1 维标量视角调节因子 $\alpha(\mathbf{f}^*) \cdot \mathbf{s}_{\text{canon}}$（三轴等比微调，严格不破坏 $s_1 \ge s_2 \ge s_3$ 顺序与长宽比）；第一步主方案暂不引入。

### 3.2 原生三轴有序 `Scale` 存储表示（【已确定】）

- **【已确定】基准轴与差分参数化**：以最大轴 $\log s_1$ 为基准，逐点直接存储 3 维物理有序变量：
  $$\mathbf{z}_s = (\ell_1,\; \Delta_{12},\; \Delta_{23}) \in \mathbb{R} \times \mathbb{R}_{\ge 0} \times \mathbb{R}_{\ge 0}$$
  其中 $\ell_1 = \log s_1$，$\Delta_{12} = \log(s_1 / s_2) \ge 0$，$\Delta_{23} = \log(s_2 / s_3) \ge 0$。
- **还原公式**：
  $$\log s_1 = \ell_1, \qquad \log s_2 = \ell_1 - \Delta_{12}, \qquad \log s_3 = \ell_1 - \Delta_{12} - \Delta_{23}$$
  $$\mathbf{s} = \exp([\log s_1,\; \log s_2,\; \log s_3]), \qquad s_1 \ge s_2 \ge s_3 > 0$$
- **物理语义与数值优势**：
  - 针状（草叶）：$\Delta_{12}$ 大、$\Delta_{23}$ 小；
  - 片状（路面/墙面）：$\Delta_{12}$ 小、$\Delta_{23}$ 大；
  - 球状/团块：$\Delta_{12}, \Delta_{23}$ 均较小；
  - 最大轴 $s_1$ 管实际覆盖半径，直接复用为视锥预筛保守包围球半径；
  - 对数总长宽比直接等于 $\Delta_{12} + \Delta_{23} = \log(s_1 / s_3)$，天然对应 `500:1` 各向异性防爆保护（$\Delta_{12} + \Delta_{23} \le \ln 500 \approx 6.2146$，外加 `1e-6` 最小尺度保护）。
- **【已确定】量化编码域与非负约束实现**：
  - 量化与熵编码**直接作用在物理非负量** $\mathbf{z}_s = (\ell_1, \Delta_{12}, \Delta_{23})$ 上（不采用 `abs(u)` 以避免正负对称双峰冗余，也不量化 `softplus` 之前的无约束隐变量以避免 $\Delta \to 0$ 时产生负无穷长尾）。
  - **默认训练期约束实现（投影截断）**：直接将 $(\ell_1, \Delta_{12}, \Delta_{23})$ 作为优化参数，每次优化器更新后对 $\Delta_{12}, \Delta_{23}$ 执行非负投影截断 `clamp(min=0.0)`（并满足各向异性上界约束）。训练加噪量化阶段，对带均匀噪声的 $\tilde{\Delta}_{12}, \tilde{\Delta}_{23}$ 在还原前做 `clamp(min=0.0)`；编码/推理阶段硬量化 $k = \mathrm{round}(\mathbf{z}_s / \mathbf{Q})$ 天然给出非负整型符号 $k_{12}, k_{23} \ge 0$，保证解码值 $\hat{\Delta} = k \cdot Q \ge 0$ 严格保序。
  - **【备选实现注记】**：若实际训练中发现投影截断配合 Adam 动量在零边界存在不稳定，可切换为内部存无约束 `u`、前向经 `softplus(u)` 得到 $\Delta$ 再进量化与熵模型（仍保持物理量 $\Delta$ 域编码）。

### 3.3 熵模型 `MLP_h` 双步长拆分（【已确定】）

- **【已确定】将原尺度共享步长拆分为 2 个自适应量化步长**：
  - $Q_{s1}$：专用于主尺度 $\ell_1 = \log s_1$（因 $\ell_1$ 的量化误差会同步传导至 $s_2, s_3$，对重建质量更敏感）；
  - $Q_{\Delta}$：由两个形状差分 $(\Delta_{12}, \Delta_{23})$ 共享。
- **网络输出与广播方式**（衔接 [smol_entropy_model.py](file:///root/autodl-tmp/Geometry-GS-dev/utils/smol_entropy_model.py) 与 [smol_attribute_codec.py](file:///root/autodl-tmp/Geometry-GS-dev/utils/smol_attribute_codec.py)）：
  - `MLP_h` 输出维度由 `8 + 2*C`（`C=8` 时 `24` 维）扩展为 `9 + 2*C`（`C=8` 时 `25` 维）：
    `[mu_f (C), raw_sigma_f (C), mu_s (3), raw_sigma_s (3), raw_Q_f (1), raw_Q_s1 (1), raw_Q_delta (1)]`。
  - 步长参数化沿用原有有界正映射：
    $$Q_{s1} = Q_{\min} + (Q_{\text{base}, s1} - Q_{\min})(1 + \tanh(\mathrm{raw}_{Q_{s1}}))$$
    $$Q_{\Delta} = Q_{\min} + (Q_{\text{base}, \Delta} - Q_{\min})(1 + \tanh(\mathrm{raw}_{Q_{\Delta}}))$$
  - 逐点三通道步长拼装为 `[Q_s1, Q_delta, Q_delta]`（shape `[N, 3]`），展平后直接复用现有 CUDA 算术编解码与 `.smolac` 容器格式，无需改动底层 CUDA 算术编码扩展。

### 3.4 旋转侧边界与训练工程衔接（【已确定】）

- **【已确定】旋转侧暂不增加额外约束**：三轴有序 $s_1 \ge s_2 \ge s_3$ 通过端到端训练自动引导 `MLP_r` 消除 6 种轴排列冗余；旋转其余的 4 种轴符号翻转与四元数 $q / -q$ 双覆盖冗余，第一步暂不动 `MLP_r` 输出约束，留作后续可选消融。
- **【已确定】初始化与 ADC 无缝衔接**：
  - **初始化**：按 `distCUDA2` 最近邻距离初始化各向同性 log 尺度 $\log r_0$，在新表示下精确初始化为 $(\log r_0,\; 0,\; 0)$；
  - **ADC 增密**（[smol_adc.py](file:///root/autodl-tmp/Geometry-GS-dev/utils/smol_adc.py#L476-L480)）：子高斯直接 `.clone()` 继承父高斯的 $(\ell_1, \Delta_{12}, \Delta_{23})$，保持原有逻辑不变；
  - **视锥预筛**：直接使用 $\exp(\ell_1)$ 作为最大轴包围球半径。

---

## 4. 超参数设置与论文消融-对比实验规划

### 4.1 超参数配置总表

> 表中基线值均核对自 [arguments/\_\_init\_\_.py](file:///root/autodl-tmp/Geometry-GS-dev/arguments/__init__.py)、[smol_entropy_model.py](file:///root/autodl-tmp/Geometry-GS-dev/utils/smol_entropy_model.py) 与 [smol_attribute_decoder.py](file:///root/autodl-tmp/Geometry-GS-dev/scene/smol_attribute_decoder.py)。

| 类别 | 超参数 | 含义 | 原 Smol-GS 基线值 | 第一步设置（默认 / 初选） | 状态 | 论文消融需求 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 表示架构 | `use_mlp_scaling` | 是否启用 3 维 `MLP_s` 调制 | `True` | `False`（彻底移除） | 【已确定】 | **必做（A1.1）** |
| 表示架构 | `scale_param_mode` | 尺度参数化方式 | 无序 `log_s` + `MLP_s` | 有序 $(\ell_1, \Delta_{12}, \Delta_{23})$（最大轴基准） | 【已确定】 | **必做（A1.2）** |
| 表示约束 | `nonneg_enforcement` | $\Delta_{12}, \Delta_{23} \ge 0$ 训练期实现 | 无 | 投影截断 `clamp(min=0.0)` | 【已确定主方案】 | 建议消融（A1.4） |
| 数值安全 | `max_aniso_ratio` / `delta_sum_max` | 最大长宽比保护（$\Delta_{12}+\Delta_{23}$ 上界） | `500.0` | `500.0`（$\Delta_{\max} = \ln 500 \approx 6.2146$） | 【初选 / 待确认】 | 固定安全常量 |
| 数值安全 | `min_scale` | 最小物理尺度下界 | `1e-6` | `1e-6` | 【初选 / 待确认】 | 固定安全常量 |
| 熵模型步长 | `scale_step_mode` | 尺度量化步长配置 | 单共享步长 `Q_s` | 拆分双步长 $(Q_{s1}, Q_\Delta)$ | 【已确定】 | **必做（A1.3）** |
| 熵模型步长 | `q_base_s1` | 主尺度 $\ell_1$ 基准量化步长 | `q_base_scaling = 0.1` | 初选 `0.1`（候选 `0.05 / 0.1`） | 【待微调】 | **必做（A1.3）** |
| 熵模型步长 | `q_base_delta` | 形状差分 $(\Delta_{12}, \Delta_{23})$ 基准量化步长 | `q_base_scaling = 0.1` | 初选 `0.1`（候选 `0.1 / 0.15 / 0.2`） | 【待微调】 | **必做（A1.3）** |
| 熵模型边界 | `q_min`, `sigma_min` | 步长与标准差下界 | `1e-6`, `1e-6` | 沿用 `1e-6`, `1e-6` | 【初选 / 待确认】 | 固定与基线对齐 |
| 熵模型容量 | `mlp_h_hidden_dim`, `mlp_h_num_layers` | 第一步独立验证时 `MLP_h` 规模 | `128`, `3` | 沿用 `128`, `3`（仅输出 `24 -> 25` 维） | 【初选 / 待确认】 | 固定与基线对齐 |
| 优化器 | `scale_l1_lr`, `scale_delta_lr` | 有序尺度参数学习率（30k 步指数衰减） | `0.01 -> 0.002` | 初选沿用 `0.01 -> 0.002` | 【待确认】 | 视收敛情况可选检查 |
| 优化器 | `mlp_h_lr`, `hash_lr` | 熵模型与哈希表学习率（20k–30k） | `0.005 -> 1e-5` | 沿用原调度 | 【初选 / 待确认】 | 固定与基线对齐 |
| 码率权衡 | `lambda_q`（或对应 R-D 权重） | 率失真训练的码率项权重 | 沿用协议 R-D 档位 | 与基线同档位扫描画 R-D 曲线 | 【已确定协议】 | R-D 主表必跑 |
| 备选开关 | `use_scalar_view_scale` | 1 维标量视角缩放因子 $\alpha(\mathbf{f}^*)$ | 无 | `False` | 【备选 Plan B】 | 按需补充（A1.1） |
| 备选开关 | `canonicalize_quat_sign` | `MLP_r` 输出四元数规范化（如 $q_w \ge 0$） | `False` | `False` | 【备选消融】 | 可选消融（A1.5） |

### 4.2 论文消融-对比实验规划

| 实验编号 | 消融主题 | 单变量对照分组 | 验证假设 / 论文结论支撑 | 核心评估指标 |
| :--- | :--- | :--- | :--- | :--- |
| **A1.1** | 移除 `MLP_s` 的影响评估 | ① 原 Smol-GS 基线（含 3 维 `MLP_s`）<br>② 去 `MLP_s` + 直接存无序 3 维 `log_s`<br>③（按需）Plan B：1 维标量视角因子 $\alpha(\mathbf{f}^*)$ | 定量评估 `MLP_s` 对画质、码率和解码速度的真实贡献，证明消除尺度职责分裂的合理性 | PSNR / SSIM / LPIPS、总 `.zip` 体积、`scales.smolac` / `decoder_mlps.pt` 体积、渲染 FPS |
| **A1.2** | 原生三轴规范化消融 | ① 去 `MLP_s` + 无序 3 维 `log_s`<br>② 去 `MLP_s` + 原生有序 $(\ell_1, \Delta_{12}, \Delta_{23})$（单步长） | 验证消除 6 种轴排列冗余本身对尺度/特征可压缩性以及微观形态可分性的净贡献 | 总体积与 `scales / features` 拆解、草地/长椅/柏油路区域 $\Delta_{12}, \Delta_{23}$ 分布区分度 |
| **A1.3** | 双步长拆分与 `(q_base_s1, q_base_delta)` 敏感度 | ① 共享单步长 `Q_s` (`0.1`)<br>② 双步长均从 `(0.1, 0.1)` 起步<br>③ 组合扫描：`(0.05, 0.1)`、`(0.05, 0.2)`、`(0.1, 0.2)` | 验证主尺度与形状差分敏感度不同，确定最优双步长初值并给出 R-D 收益 | BD-Rate / BD-PSNR、`scales.smolac` bits/splat、学得的 $Q_{s1}$ 与 $Q_\Delta$ 分布对比 |
| **A1.4** | 非负约束实现对比（建议） | ① 投影截断 `clamp(min=0.0)`（主方案）<br>② `softplus(u)` 前向映射（物理 $\Delta$ 域编码） | 验证等轴高斯（$\Delta \approx 0$）边界处的优化稳定性与压缩率差异 | 训练收敛曲线、$\Delta=0$ 比例、最终 R-D |
| **A1.5** | 旋转侧冗余约束（可选） | ① 仅尺度有序（主方案）<br>② 尺度有序 + `MLP_r` 四元数规范化 | 检验四元数符号/双覆盖约束能否进一步降低 `_feature` 熵 | `features.smolac` 体积、总 R-D |

---

## 5. 当前已达成共识的关键点

1. **【已确定】研发顺序**：先完成第一步（去除 `MLP_s` + 原生有序 `Scale` + 双步长适配），再在此基础上叠加第二步（尺度分层与局部先验条件预测）。
2. **【已确定】表示层重构**：彻底移除 3 维 `MLP_s`；直接以最大轴为基准存储物理非负有序量 $(\log s_1, \Delta_{12}, \Delta_{23})$，量化与熵编码直接作用在该物理域上。
3. **【已确定】熵模型步长**：`MLP_h` 将尺度量化步长拆为 2 路（主尺度 $Q_{s1}$ + 形状差分 $Q_{\Delta}$），原生兼容现有 `.smolac` 算术编解码流程。
4. **【已确定】单变量边界**：第一步暂不动 `MLP_r` 符号/象限约束，也不引入视角标量缩放因子（均保留为备选消融项）；初始化、ADC 与视锥预筛沿用极简兼容方案。

---

## 6. 保留的待确认 / 备选项

1. **【待确认】训练期非负约束具体实现确认**：默认采用投影截断 `clamp(min=0.0)`；备选为 `softplus(u)` 隐变量前向映射（已纳入 A1.4 消融对比）。
2. **【待微调】双步长初值与学习率**：`(q_base_s1, q_base_delta)` 是否均从 `0.1` 起步，以及 `scale_l1_lr` 与 `scale_delta_lr` 是否分设不同学习率。
3. **【备选 Plan B】**：1 维标量视角调节因子 $\alpha(\mathbf{f}^*) \cdot \mathbf{s}_{\text{canon}}$（A1.1 触发条件）；`MLP_r` 四元数规范化约束（A1.5 备选）。
4. **【待确认】第一步独立验证场景集合**：进入实验阶段时，先在 `room`（室内）+ `bicycle`（室外）做快速消融验证，再推广至完整 Mip-NeRF 360 9 场景。

---

## 7. 下一步建议

1. 第一步方案与消融矩阵已完整定稿，直接衔接第二步文档 [step2_hierarchical_scale_prior_coding.md](file:///root/autodl-tmp/Geometry-GS-dev/plan/step2_hierarchical_scale_prior_coding.md)。
2. 后续进入实验前，按 **A1.1 $\to$ A1.2 $\to$ A1.3** 顺序先验证第一步底座，确保原生有序 `Scale` 在不伤画质的前提下真正承载微观形态区分度，再叠加第二步验证。
