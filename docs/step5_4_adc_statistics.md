# Step 5.4：Adaptive Density Control 统计模块实现与诊断报告

> **阶段边界声明**：本阶段仅实现 ADC 梯度统计、预测透明度统计、可见性/生命周期统计、统计窗口管理及只读诊断分析，**未执行任何真实 Gaussian 增加或删除**（真实场景 938 步诊断全程验证 $N = 136{,}029$ 严格不变）。

---

## 1. 统计量数学定义

设当前模型活跃 Gaussian 数量为 $N$，第 $t$ 步训练传入光栅化器的点集长度为 $M \le N$（对应全局行索引 `rendered_to_abstract_idx [M]`），经 CUDA Rasterizer 判定投影可见的局部布尔掩码为 $\mathcal{V}_{\text{local}} = (\text{radii} > 0) \in \{\text{True}, \text{False}\}^M$，映射回模型的全局可见行索引集合为 $\mathcal{I}_{\text{vis}}^{(t)} = \text{rendered\_to\_abstract\_idx}[\mathcal{V}_{\text{local}}]$（数量 $M_{\text{vis}}$，严格无重复）。

1. **坐标梯度统计（默认屏幕/NDC 投影空间 `grad_space="viewspace"`）**：
   - 单步梯度范数（仅对 $i \in \mathcal{I}_{\text{vis}}^{(t)}$ 计算）：
     $$g_i^{(t)} = \begin{cases} \left\| \nabla_{\bm{\mu}_{\text{ndc}, i}^{(t)}} \mathcal{L} \right\|_2 = \sqrt{(\partial_{x_{\text{ndc}}} \mathcal{L})^2 + (\partial_{y_{\text{ndc}}} \mathcal{L})^2}, & \text{if } \text{grad\_space} = \text{"viewspace"} \\ \left\| \nabla_{\mathbf{x}_i^{(t)}} \mathcal{L} \right\|_2, & \text{if } \text{grad\_space} = \text{"world"} \end{cases}$$
   - 窗口累计更新：$\text{grad\_accum}[i] \mathrel{+}= g_i^{(t)}$，$\text{grad\_count}[i] \mathrel{+}= 1$（仅 $i \in \mathcal{I}_{\text{vis}}^{(t)}$）。
   - 平均梯度分数（算术平均，当 $\text{grad\_count}[i] \ge m_{\text{grad}}$ 时有效，否则置 `NaN`）：
     $$\text{gradient\_score}_i = \frac{\text{grad\_accum}_i}{\text{grad\_count}_i}$$
2. **预测透明度统计**：
   - 使用 [smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L539-L540) 输出的视角相关预测透明度 $o_i^{(t)} = |\tanh(\mathrm{raw\_opacity}_i^{(t)})| \in [0, 1]$（经 `.detach()` 脱离计算图，**非**光栅化内部逐像素 $\alpha$）。
   - 统计范围与分母严格对齐 $\mathcal{I}_{\text{vis}}^{(t)}$：$\text{opacity\_accum}[i] \mathrel{+}= o_i^{(t)}$，$\text{opacity\_count}[i] \mathrel{+}= 1$（仅 $i \in \mathcal{I}_{\text{vis}}^{(t)}$）。
   - 平均预测透明度（当 $\text{opacity\_count}[i] \ge m_{\text{opa}}$ 时有效；**未获足够观测或 `opacity_count == 0` 保留为 `NaN` 与 `valid_mask = False`，绝不视作 `0.0`**）：
     $$\bar{o}_i = \frac{\text{opacity\_accum}_i}{\text{opacity\_count}_i}$$
3. **可见性与生命周期统计（全员 $N$ 点在每次统计步更新）**：
   - `observation_steps`（`[N, 1]`, `int64`）：经历统计步的总迭代次数（每步全员 `+1`）。
   - `visibility_count`（`[N, 1]`, `int64`）：当前窗口内被判定 `radii > 0` 的累计次数（仅 $i \in \mathcal{I}_{\text{vis}}^{(t)}$ `+1`）。
   - `consecutive_invisible_steps`（`[N, 1]`, `int64`）：连续未被判定 `radii > 0` 的迭代步数（全员 `+1` 后对 $\mathcal{I}_{\text{vis}}^{(t)}$ 置 `0`；**跨窗口持久保留**）。
   - `last_visible_iter`（`[N, 1]`, `int64`）：最近一次可见的迭代号（默认 `-1` 表示从未可见）。
   - `created_iter`（`[N, 1]`, `int64`）：该 Gaussian 创建时的迭代号（初始 SfM 点为 `0`，动态追加点默认为 `current_iteration`）。

---

## 2. 数据流和源码位置

```text
render_smol(cam, model, pipe, bg, use_prefilter=True, retain_grad=True)
  │  -> rendered_to_abstract_idx [M], visibility_filter (radii > 0) [M],
  │     visible_abstract_idx [M_vis], viewspace_points [M, 3], opacity [M, 1]
  ▼
loss.backward()
  ▼
[backward 后、zero_grad 前, @torch.no_grad()]
model.update_gaussian_statistics(render_pkg, iteration=step, grad_space="viewspace")
  ├─ 校验索引无越界、无重复、opacity ∈ [0, 1]、.grad 非 None 且全有限
  ├─ 全员更新 observation_steps, consecutive_invisible_steps; 可见点更新 visibility_count, last_visible_iter
  └─ index_add_ 散射累加 grad_accum / grad_count 与 opacity_accum / opacity_count (detach, 无计算图)
  ▼
model.optimizer.step() -> model.optimizer.zero_grad(set_to_none=True)
  ▼
[仅在显式窗口结算事件时] model.reset_adc_window_statistics()
```

| 符号 / 文件 | 精确路径与行号 | 作用 |
| --- | --- | --- |
| `ADC_BUFFER_SPECS` / `_make_default_adc_buffer` / `init_adc_state` | [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L84-L100), [L679-L712](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L679-L712) | 9 个逐点统计 Buffer 定义与初始化 |
| `update_gaussian_statistics` | [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L755-L926) | 梯度/透明度/可见性核心统计更新 |
| `reset_adc_window_statistics` | [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L928-L943) | 仅重置窗口累加器，保留跨窗口生命周期字段 |
| `compute_gradient_scores` / `compute_average_opacity` / `get_visibility_statistics` | [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L945-L1001) | 只读平均得分与无效 `NaN` 语义查询 |
| `summarize_adc_statistics` | [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L1003-L1101) | 只读分布分位数与候选比例统计 |
| 专项单元测试 | [test_smol_adc_statistics.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_adc_statistics.py) | 手工真值、6 种索引一致性、窗口与真实渲染单测 |
| 真实场景诊断脚本 | [verify_step5_4_adc_statistics.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step5_4_adc_statistics.py) | `tandt/truck` 938 步纯统计诊断及空间对照 |

---

## 3. 梯度及透明度分布（`tandt/truck` 实测）

在 `tandt/truck`（`--eval --resolution 2`，219 个训练相机，初始 $N = 136{,}029$，`octree` 位置编码，`use_prefilter=True`）上完成 `500` 步 Warm-up 后，采集首个 `100` 步标准窗口（`[500, 600)`）及完整 `2` 轮全相机覆盖 `438` 步窗口（`[500, 938)`），实测梯度与透明度分布如下：

| 指标 | 统计空间 / 窗口 | 有效点数 | 未观测数 | `min` | `P10` | `P50` (Median) | `mean` | `P90` | `P95` | `P99` | `max` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Gradient Score** | `viewspace` NDC 2D (`[500, 600)`) | `136,029` | `0` | `0.0` | `9.44e-6` | `5.65e-5` | `1.24e-4` | `2.80e-4` | `4.48e-4` | `1.03e-3` | `1.64e-2` |
| **Gradient Score** | `viewspace` NDC 2D (`[500, 938)`) | `136,029` | `0` | `0.0` | `9.98e-6` | `5.82e-5` | `1.30e-4` | `2.92e-4` | `4.70e-4` | `1.11e-3` | `1.90e-2` |
| **Gradient Score** | `world` `_xyz.grad` (`[500, 600)`) | `136,029` | `0` | `0.0` | `3.35e-6` | `2.36e-5` | `4.33e-5` | `9.94e-5` | `1.45e-4` | `3.04e-4` | `2.95e-3` |
| **Gradient Score** | `world` `_xyz.grad` (`[500, 938)`) | `136,029` | `0` | `0.0` | `3.50e-6` | `2.50e-5` | `4.47e-5` | `1.01e-4` | `1.46e-4` | `3.09e-4` | `3.26e-3` |
| **Average Opacity** | `Abs(Tanh)` (`[500, 600)`, `min_obs=5`) | `135,829` | `0` | `0.00728` | `0.0595` | `0.2586` | `0.2930` | `0.5718` | `0.6695` | `0.8436` | `0.9990` |
| **Average Opacity** | `Abs(Tanh)` (`[500, 938)`, `min_obs=5`) | `136,029` | `0` | `0.00694` | `0.0538` | `0.2563` | `0.2944` | `0.5896` | `0.6918` | `0.8581` | `0.9972` |

---

## 4. 可见性定义

本模块严格基于不修改 CUDA Rasterizer 下可得的渲染输出：
- `visibility_filter = (radii > 0)` 表示该 Gaussian 按当前视角预测的 `(scales, rotations)` 投影到屏幕后具有正半径且至少与 1 个 $16 \times 16$ 屏幕 tile 相交；
- **数学语义边界**：`visibility_filter` 与 `radii` 仅代表**投影与视锥/tile 覆盖可见性代理**，**不代表精确的遮挡感知像素贡献**（即被前景完全遮挡但仍落入视锥、或本身透明度接近 0 但尺度较大的点，仍可能表现为 `radii > 0`）。这类高透明度冗余或低透明度占位点将由平均透明度分支 $\bar{o}_i < \tau_o$ 互补识别。

实测可见性分布（`tandt/truck`，`N = 136,029`）：
- **100 步窗口 `[500, 600)`**：`visibility_count` 最小 `2`、P10 `22`、P50 `74`、均值 `65.24`、P90 `97`、最大 `100`；`never_visible_count = 0`；`consecutive_invisible` 中位 `0`、P90 `3`、最大 `38`。
- **438 步 2-epoch 窗口 `[500, 938)`**：`visibility_count` 最小 `8`、P10 `99`、P50 `328`、均值 `286.52`、P90 `424`、最大 `438`；`never_visible_count = 0`；`consecutive_invisible` 中位 `0`、P90 `3`、最大 `14`。

---

## 5. 手工参考测试与回归结果

### 5.1 手工参考测试（`test_manual_reference_observations_and_unobserved_nan`）

- Gaussian 0 经历 3 次有效观察（迭代 `10, 11, 12`）：NDC 2D 梯度向量 `(1e-4, 0)`、`(0, 3e-4)`、`(3e-4, 4e-4)`（模长 `1e-4, 3e-4, 5e-4`），透明度 `0.001, 0.003, 0.005`。实测输出：`grad_count = 3`, `gradient_score = 3e-4`, `opacity_count = 3`, `average_opacity = 0.003`, `visibility_count = 3`, `consecutive_invisible_steps = 0`, `last_visible_iter = 12`, `observation_steps = 3`。
- Gaussian 3 从未被观察：实测输出：`grad_count = 0`, `opacity_count = 0`, `visibility_count = 0`, `last_visible_iter = -1`, `consecutive_invisible_steps = 3`, `observation_steps = 3`, `torch.isnan(average_opacity[3]) == True`, `opacity_valid_mask[3] == False`（严格未被当作 `0.0`）。

### 5.2 全量测试命令与实际结果

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest \
  tests/test_smol_adc_statistics.py \
  tests/test_smol_dynamic_parameters.py \
  tests/test_smol_representation.py \
  tests/test_smol_attribute_decoder.py \
  tests/test_smol_renderer.py \
  tests/test_smol_geometry.py \
  tests/test_smol_morton_and_pe.py \
  tests/test_smol_dedup.py \
  tests/test_smol_octree_codec.py -v
```

实际结果：**`Ran 61 tests in 36.489s — OK`**（全部 61 项单元测试通过，0 失败、0 跳过；覆盖手工真值、全部可见/部分可见/零可见/乱序置换/增密后/剪枝后 6 种索引场景、窗口重置边界、`use_prefilter=False/True` 完全一致性及全部前序回归）。

---

## 6. 真实训练诊断结果（`tandt/truck`）

执行命令：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python tests/verify_step5_4_adc_statistics.py
```

总耗时 `90.69s`，结果保存于 [step5_4_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step5_4_verify/step5_4_summary.json)，`num_gaussians` 全程严格保持 `136,029`：

| 训练步 (`global_step`) | 阶段 | Loss | PSNR | `num_rendered` (`prefilter`) | `num_visible` (`radii > 0`) |
| --- | --- | --- | --- | --- | --- |
| `0` | Warm-up | `0.36415` | `9.58 dB` | `106,028` | `105,238` |
| `99` | Warm-up | `0.22194` | `14.50 dB` | `99,905` | `98,806` |
| `249` | Warm-up | `0.13230` | `18.75 dB` | `106,192` | `104,611` |
| `499` | Warm-up 末步 | `0.17658` | `13.14 dB` | `102,173` | `100,582` |
| `599` | 100 步统计窗末步 | `0.10155` | `20.41 dB` | `99,566` | `97,723` |
| `749` | 统计诊断中段 | `0.07033` | `22.88 dB` | `97,141` | `94,527` |
| `937` | 2-epoch 统计窗末步 | `0.08438` | `21.24 dB` | `98,924` | `96,763` |

---

## 7. 候选增密及剪枝比例

| 统计窗口 | 增密候选 (`viewspace > 2e-4`) | 对照 (`world > 2e-4`) | 低透明度候选 (`< 0.005`) | 持续不可见候选 (`>= 438` 步) | 剪枝并集比例 | 未获梯度/透明度有效观察数 (`count == 0`) |
| --- | --- | --- | --- | --- | --- | --- |
| **100 步 `[500, 600)`** | **`20,754` (`15.26%`)** | `3,486` (`2.56%`) | `0` (`0.00%`) | `0` (`0.00%`) | `0.00%` | `0`（仅 `200` 点暂有 `2..4 < 5` 次观测） |
| **438 步 `[500, 938)`** | **`21,588` (`15.87%`)** | `3,558` (`2.62%`) | `0` (`0.00%`) | `0` (`0.00%`) | `0.00%` | `0`（全部 `136,029` 点均 $\ge 8$ 次观测） |

---

## 8. 对阈值适用性的分析

1. **增密阈值 $\tau_g = 2 \times 10^{-4}$ 实测判别**：
   - 在完全相同的优化轨迹与损失计算图下，`viewspace_points.grad[:, :2]` 的 `P90 = 2.80e-4`、`P95 = 4.48e-4`，$\tau_g = 2\times 10^{-4}$ 在首次标准 100 步窗口选中 **`15.26%`** 的高梯度重建欠缺区域点（且经过 438 步稳定在 `15.87%`），分布形态健康且与 3DGS / Scaffold-GS 经验密度增长比例完全吻合。
   - 反观世界空间 `_xyz.grad`，由于包含 $1/z$ 投影衰减与场景尺度因子，其 `P95` 仅为 `1.45e-4`，在 $2\times 10^{-4}$ 下仅 `2.56%` 被选中，会明显欠增密。本次真实测量**从实验数据上直接印证了默认采用 `viewspace` NDC 2D 梯度配合 $\tau_g = 2\times 10^{-4}$ 的正确性**，且未篡改任何公式定义。
2. **剪枝阈值 $\tau_o = 0.005$ 与持续不可见阈值 $T_{\text{invis}} = 438$ 实测判别**：
   - 在 Step 500–938 阶段，因为全部初始点均来自有效 SfM 三角化点云且尚未开启 Stage 3 的 $\mathcal{L}_o$ 正则，全场景最低平均预测透明度为 `0.00694`（略高于 `0.005`），且经过 2 轮相机遍历后所有点都获得了至少 `8` 次可见观测，因此当前早期未出现被误杀的零剪枝（`0%`）是完全符合几何与训练物理预期的；随后续增密迭代和 Compaction 阶段 $\mathcal{L}_o$ 开启，冗余/漂浮点的预测透明度将被压低至 `< 0.005` 触发有效剪枝。

---

## 9. 当前仍存在的工程假设

1. **坐标梯度空间默认选型**：默认采用 `viewspace_points.grad[:, :2]`（NDC 2D 梯度）及算术平均 `grad_accum / grad_count`，已获 `tandt/truck` 实测分布支撑（`grad_space="world"` 保留作为对照接口）。
2. **有效样本门槛默认值**：`min_grad_observations = 1`、`min_opacity_observations = 5`、`invisible_steps_threshold = max(2 * N_cam, 500)` 仍属待后续完整 20k 步训练验证的工程配置。
3. **可见性统计代理**：以 `radii > 0` 作为可见性统计依据（而非像素级遮挡贡献），该边界已在第 4 节清晰界定。
