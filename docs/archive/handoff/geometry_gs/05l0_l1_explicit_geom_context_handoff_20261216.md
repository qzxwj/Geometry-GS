# Geometry-GS 研发交接总结：基于显式几何的 `L0 → L1` 分层上下文与去 `Hash Grid` 可行性探索

- **日期**：2026-12-16
- **仓库路径与分支**：`/root/autodl-tmp/Geometry-GS`，当前检出分支 `main` @ `7ec069e`（`tag: v1.0-geometry-gs`）
- **本会话代码改动状态**：**零业务代码修改**（仅做只读历史调研、只读统计诊断与白底 PNG 可视化，全部脚本与产出保存在本会话持久化目录 `/root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/`）
- **工作区既有未提交文件（非本会话产生，原样保留）**：
  - 已修改：`train.py`、`utils/smol_scheduler.py`、`utils/smol_stage_entry.py`
  - 未跟踪：`csrc/smol_footprint_structure.cu`、`utils/smol_adaptive_erank.py`、`tests/test_smol_adaptive_erank.py`（另一条 `adaptive_erank` 支线，本会话未触碰）
- **硬件与磁盘状态**：RTX 4090 D 48GB 空闲（`1 MiB / 49140 MiB`, `0%`）；`/root/autodl-tmp` 剩余 **`13G`**（`38G / 50G`, `75%` 已用）

> **事实分级约定**：本文严格区分 **`[已确认事实]`**（有仓库代码/Git 历史/实测 JSON 佐证）、**`[假设]`**（理论推导或待实测验证）与 **`[待确认信息]`**（需下一对话与用户对齐）；信息不足处标注 **待补充**。

---

## 1. 任务背景与目标

- **底座现状 `[已确认事实]`**：
  - `Geometry-GS v1.0`（`main` @ `7ec069e`，配置 [geometry_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/geometry_gs.yaml)）已完成 5 项核心创新，将高斯几何彻底显式化：去 `MLP_s`（显式对数尺度）+ 去 `MLP_r`（显式 `O24` 经典 Rodrigues 旋转 $\mathbf{v}_{rp}$）+ 单层表面紧致化（`exp_cap + depth_var`）+ 2-Component GMM 熵模型 + 统一阈值 CUDA $D_{L1}$ 剪枝（`d_l1_abs = 9e-8`）。
  - 在 `geometry_base` 三场景核验结果（[core3_geometry_base_summary.json](file:///root/autodl-tmp/Geometry-GS/results/geometry_gs_mipnerf360/core3_geometry_base_summary.json)）中，`scaling + rotation` 合计占总码流的 **`31.2%–35.7%`**（`31.5–36.0 bps`），固定共享的 `hash.smolhash`（`221 KB`）在 `room / kitchen / bicycle` 上分别占 **`9.97 / 6.57 / 4.61 bps`**（占 `room` 总文件体积近 `10%`）。
- **本会话确定的新研究主线 `[已确认事实]`**：
  - 用户回顾早期纯中心坐标局部结构判断的局限（草地/长椅木条与柏油路混淆），鉴于现在 `Geometry-GS` 已拥有显式尺度与显式旋转，提出并对齐了新的因果分层编解码框架：
    $$\text{全量 } \hat{x}\;(\texttt{geometry.smolgeo}) \;\longrightarrow\; \text{部分代表点 } L_0\text{ 的 }(\hat{\mathbf{s}}^{(L_0)}, \hat{\mathbf{v}}_{rp}^{(L_0)}) \;\longrightarrow\; \text{利用全量 }\hat{x} + L_0\text{ 显式几何上下文} \;\longrightarrow\; \text{剩余点 } L_1\text{ 的 }(\hat{\mathbf{s}}^{(L_1)}, \hat{\mathbf{v}}_{rp}^{(L_1)})$$
  - **最新升级出的关键目标（会话结束前刚提出）**：由于实测发现 `L0` 局部尺度均值与现有 `Binary Hash Grid` 高度重叠，用户提出探索**是否可以彻底去掉（或大幅砍瘦）`221 KB` 的 `Binary Hash Grid`，完全改用我们自己设计的显式几何 `L0 → L1` 上下文**。

---

## 2. 当前进展 `[已确认事实]`

1. **已完成历史脉络核查**：
   - 核清了早期 `Geometry-GS-dev`（现已不在本机磁盘，规则记录在 [step2_hierarchical_scale_prior_coding.md](file:///root/autodl-tmp/Geometry-GS/docs/archive/plan/step2_hierarchical_scale_prior_coding.md)）与分支 `dev/hierarchical-scale-prior` @ `377a834` 的纯坐标/Bottom-Up 历史及教训。
2. **已完成第 1 步（`L0 / L1` 零边信息划分）设计与三场景实测统计**：
   - 核对了 `bicycle / kitchen / room` 在 `geometry_base` 35k 下的 16 层八叉树真实密度分布（`bicycle` `L6` 单盒高达 `44,750` 点、横跨 `L6–L14` 8 层）。
   - 验证了**密度自适应八叉树 + 过滤单点孤立盒（`T0=12, tmin=2`）+ 盒内 `medoid` 代表点**方案，并对比了 `tmin=1/2/3` 及 `medoid` vs `nearest_centroid`。
3. **已完成第 2A 步（`L1 → L0` 确定性邻域检索）设计与实测对比**：
   - 验证了 **双平移 Morton 窗口（原始 + `0x5555` 17-bit 偏移，`W=32×2` 合并去重 + 物理 3D 距离稳定排序 Top-8）** vs 单 Morton 窗口（`W=32`）的 Recall@1、Recall@8 与 GPU 耗时。
4. **已完成论文级 2×2 白底可视化与 `L0` 占比（`10%–55%` vs `100% Oracle`）灵敏度扫描**：
   - 生成并审核通过了三场景合并 2×2 白底图（`(a) Rendered image`、`(b) Gaussian center division (L0 / L1)`、`(c) Scale similarity to L0 exp(-RMSE)`、`(d) Normal alignment to L0 |e3 · n_L0|`）及灵敏度折线图，汇总在报告 [l0_l1_partition_retrieval_report.md](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/l0_l1_partition_retrieval_report.md)。
5. **当前所处节点**：
   - 第 1 步（划分）与第 2A 步（检索）已通过实测验证，基本具备锁定条件；
   - 刚提出“**能否去掉 `Hash Grid` 改用自研显式上下文**”的核心问题，尚未运行“去掉 `Hash Grid` 三流码率总账”的 15 秒只读摸底，也尚未进入第 2B 步（局部结构特征/局部参考架）与第 3 步（轻量熵头）的正式代码实现。

---

## 3. 关键结论与决策

### 3.1 `[已确认事实]`（全部有三场景 35k 硬量化实测支撑）
1. **关于 `scales` 编解码方式**：与用户对齐——`L1` 码流仍存**绝对对数尺度**，用 `L0` 局部结构与尺度统计作为条件特征预测 `L1` 的概率分布（信息论上等价于编残差，不叠加 `L0` 量化误差，零初始化严格退化为基线）。
2. **关于 `L0 / L1` 密度自适应八叉树划分**：
   - `T0 = 12, tmin = 2`（`l_min=6, l_max=16`）严格零边信息、100% 确定性，跨三个密度悬殊的场景自动收敛到高度一致的占比：**`bicycle 19.21%`、`kitchen 19.23%`、`room 19.42%`**（极差仅 `0.21%`）。
   - 被 `tmin = 2` 过滤的 1 点叶盒仅占总点数的 **`6.00%–6.63%`**，其中 **`87.3%–93.7%`** 在同一父盒内紧挨着兄弟 `L0` 代表点；仅 `0.38%–0.84%` 无父级 `L0` 且 100% 为最粗层 `L6` 孤立远景单点。
   - 盒内代表点选 **`medoid`（物理 3D 距离和最小，平局取 Morton 码最小）** 全面优于 `nearest_centroid`（盒内距离/尺度误差/法向对齐全优，且 GPU 向量化实现快 `5×`：`4.6–9.3 ms` vs `21.5–45.9 ms`）。
3. **关于 `L0 = 19.3%` 是否偏少**：
   - **不偏少，恰好落在甜点拐点**：仅用 `19.3%` `L0`，`L1` 尺度 $R^2$ 已达到 `100% Oracle`（全量点）的 **`94%–96%`**（`bicycle 0.715/0.747`, `kitchen 0.708/0.751`），扁盘法向中位夹角仅比 `100% Oracle` 多 **`2.6°–3.8°`**；将 `L0` 拉高到 `25%–55%` 会因 $1-p$ 缩水导致全场净增益 $(1-p)\cdot\Delta H$ 单调下滑（`room` 尺度净增益在 `19.4%` 精确取峰值）。
4. **关于第 2A 步邻域检索**：
   - **双平移 Morton 窗口（原始 + `0x5555` 17-bit 平移，`W=32×2` → 去重 → 物理 `float64` 稳定排序 Top-8）** 仅需 **`6.8–14.6 ms`**，将 `Recall@1` 从单窗口 `~88%` 提至 **`97.8%–98.5%`**、`Recall@8` 从 `~67%` 提至 **`89.1%–91.6%`**（`+23 pp`），几乎消除 Z-order 切面盲区。
   - `K=8`（`euclid_K8`）全面优于 `K=4`（`euclid_K4`）。
5. **重要避坑发现（已证伪做法）**：
   - **直接用 `L0` 椭球马氏距离 $\exp(-\frac{1}{2}\sum (r\cdot e_a / s_a)^2)$ 作加权会触发“大高斯吞噬偏置”**：分母除以每个邻居各自的 $\hat{s}_a$，导致邻域里尺寸最大的背景高斯抢走几乎全部权重，把 `bicycle` 尺度 $R^2$ 从 `0.715` 砸到 **`0.283`**（`kitchen 0.708→0.622`、`room 0.591→0.490`）。后续若需表面方向过滤，必须改用**与尺寸解耦的纯方向共面角** $|\hat{\mathbf{r}}_{ij}\cdot\mathbf{e}_{3,j}|$。
6. **核心压缩上限预警（直接催生“去掉 `Hash Grid`”构想）**：
   - 在冻结的 `geometry_base` 35k 模型上，将 `L0` 尺度均值叠在现有 `Binary Hash Grid (MLP_h)` 均值之上，额外增益极微（即使 `100% Oracle` 也仅 `+0.036 ~ +0.081 bps`，`19.3% L0` 仅 `+0.004 ~ +0.017 bps`）。
   - 但脱离 `Hash Grid` 独立看，`L0` 自身无需任何哈希表就能给出 **`1.58–2.18 bps`** 全场尺度预测增益与清晰法向对齐（`kitchen/room` 扁盘中位 `27.8°`，`bicycle` 路面深红对齐 `0.9–1.0`）。

### 3.2 `[假设]`（待下轮只读总账诊断验证）
1. **去掉 `Hash Grid` 的两条路线假设**：
   - **路线 A（彻底 Hash-Free，`0 KB` 哈希表）**：删去 `221 KB` 的 `hash.smolhash`（直接白省 `room 9.97 / kitchen 6.57 / bicycle 4.61 bps` + 缩瘦 `MLP_h` 首层约 `0.5–1.0 bps`）；`L0` 靠全量 $\hat{x}$ 免费宏观特征（点间距/层深/协方差）预测，`L1` 靠 `L0` 显式几何上下文（含 `rotations` 局部参考架相对旋转 + 顺势扩展至 `features` 预测）。能否净赢取决于三条流相对原 `Hash Grid` 的码率差是否小于白省的 `4.6–10.0 bps`。
   - **路线 B（极小 `Hash Grid` 如 `28–55 KB` + `L0 → L1` 主导）**：若彻底无哈希在室外大点数 `bicycle` 的 `features` 上略吃亏，将哈希表砍掉 `75%–87%` 仅给 `L0` 与粗外观兜底，仍可在室内省出 `~5–8 bps`。

---

## 4. 已尝试方案与结果 `[已确认事实]`

### 4.1 分层与检索核心实测表（`geometry_base` 35k 硬量化解码态）

| 场景 (`N`) | 分层 `T0=12, tmin=2, medoid` | `medoid` vs `centroid` 耗时 (ms) | 单窗口 `W=32` (`R@1 / R@8 / ms`) | **双平移 `W=32×2` (`R@1 / R@8 / ms`)** | `d1/s1` 中位 | 尺度 $R^2$ (`19%` vs `100% Oracle`) | 扁盘法向中位角 (`19%` vs `Oracle`) |
|---|---:|---:|---|---|---:|---:|---:|
| **`bicycle`** (`383,633`) | `19.21%` | `9.34` vs `45.90` | `88.8% / 67.6% / 4.40` | **`98.36% / 90.73% / 14.57`** | `0.956` | `0.715` vs `0.747` | `37.5°` vs `33.7°` |
| **`kitchen`** (`269,204`) | `19.23%` | `5.19` vs `31.07` | `89.5% / 69.0% / 3.07` | **`98.52% / 91.61% / 10.31`** | `0.728` | `0.708` vs `0.751` | `27.8°` vs `25.2°` |
| **`room`** (`177,283`) | `19.42%` | `4.56` vs `21.49` | `87.8% / 66.1% / 1.97` | **`97.83% / 89.11% / 6.84`** | `0.629` | `0.591` vs `0.671` | `27.8°` vs `24.1°` |

### 4.2 加权方式消融（`19.3% L0`）
- **`euclid_K8`（有效，胜出）**：三场景尺度 $R^2 = 0.715 / 0.708 / 0.591$，扁盘法向 `37.5° / 27.8° / 27.8°`。
- **`euclid_K4`（弱于 `K8`）**：三场景尺度 $R^2 = 0.701 / 0.699 / 0.590$，扁盘法向 `39.0° / 30.2° / 28.9°`。
- **`ellipsoid_K8 / K4`（无效，已证伪）**：大高斯吞噬偏置导致尺度 $R^2$ 骤降至 `0.283 / 0.622 / 0.490`（`K4` 更差至 `0.027 / 0.583 / 0.425`）。

---

## 5. 未解决问题与风险

1. **`[待验证 — 最高优先级]` 去掉 `Hash Grid` 的三流总账尚未测算**：
   - 关键风险在 `features.smolac`（占 `28%–38%` 总码流）与 `L0`（`19%` 点没有 `L0` 邻居）：如果只去掉 `scales/rotations` 的哈希依赖而保留 `features` 的 `221 KB` `Hash Grid`，**无法省下这 `221 KB`**；如果彻底移除 `Hash Grid`，必须验证 `L0 → L1` 上下文同时接管 `scales / rotations / features` 后是否净赚（尤其在点数大的室外 `bicycle`，白省 `4.61 bps` 门槛最高）。
2. **`[待确认]` `rotations` 的具体编码方式（2A 全局 `v_rp` + 分支锚点 vs 2B `L0` 局部参考架相对旋转 $\delta\mathbf{v}_{rp}$）尚未拍板**：
   - 若选 2B，必须处理好 `L0` 局部参考架特征向量符号消歧 + 低相干度区域退化保护，以保证编解码 100% bit-exact。
3. **`[待确认]` 现有工作区未提交的 `adaptive_erank` 改动如何处理**：
   - 当前 `main` 工作区上有未提交的 `adaptive_erank` 代码（`train.py` 等 3 个修改 + 3 个新文件），且 `/root/autodl-tmp` 仅余 **`13G`** 磁盘空间。在正式写新代码或开新分支前，需与用户确认是否清理旧实验目录以及如何隔离分支（切忌直接提交到 `main`）。
4. **`[工程硬约束]` 权重税红线**：
   - 在 `geometry_base` 的 `room`（`177k` 点）上，每新增 `10 KB`（`fp16`）网络头权重 = **`+0.45 bps`**；未来任何 `L1` 上下文融合头必须严控在 `5–15 KB` 内。

---

## 6. 下一步行动（按优先级，执行前均须先获用户“确认执行”）

1. **P0（首选，~15 秒只读诊断，零代码侵入）—— 算清“去掉 `Hash Grid`”的三流净字节总账**：
   - 基于现有 3 个 `geometry_base` 35k checkpoint（`room / kitchen / bicycle`）直接复用 [eval_partition_and_vis.py](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/scratch/eval_partition_and_vis.py) 的 `T0=12, tmin=2, medoid` + 双平移 Morton `W=32×2` Top-8：
     1. 测出当前 `Binary Hash Grid (MLP_h)` 在 `scales / rotations / features` 三流上**各自实际贡献了多少 bps**（对比真实 `MLP_h(hash)` 2-GMM NLL vs 无 `Hash Grid` 的全局 2-GMM 边际 NLL）；
     2. 测出**彻底不用 `Hash Grid`** 时，自研显式几何上下文（`L0` 仅用全量 $\hat{x}$ 宏观特征如点间距/层深/Westin 形态；`L1` 用 `L0` 上下文，并分别对比 `rotations` 方案 2A vs 2B 局部参考架，以及顺势用 `L0 (f)` 预测 `L1 (f)`）在三流上各自能抢回多少 bps；
     3. 加上白省的 `221 KB`（`room 9.97 / kitchen 6.57 / bicycle 4.61 bps`），直接算出 **路线 A（彻底 Hash-Free）** 与 **路线 B（微型 Hash `28–55 KB` + `L0 → L1`）** 的真实净字节差。
2. **P1 —— 根据 P0 总账结果定型架构**：
   - 若 P0 证明 **路线 A（彻底 Hash-Free）** 持平或净赚（考虑联合训练后 `L0/L1` 还会进一步自适配），立即定稿 **第 2B 步（无尺寸偏置局部结构特征 + `L0` 局部参考架）** 与 **第 3 步（Hash-Free 轻量 `L0/L1` 2-GMM 预测头）**；
   - 若 `bicycle` 上彻底去哈希存在明显缺口，则与用户对齐转向 **路线 B（大幅缩瘦 `Hash Grid` + `L0 → L1`）** 或聚焦 **`rotations` 相对参考架 + 源端一致性**。
3. **P2 —— 切出干净开发分支并落地代码与全链路 bit-exact 单测**：
   - 确认工作区既有 `adaptive_erank` 改动去向后，从 `7ec069e` 切新开发分支（绝不动 `main`）实现正式模块、算术编解码往返单测与三场景受控实验。

---

## 7. 重要上下文

### 7.1 关键术语与已验证默认参数
- **`L0 / L1` 划分**：密度自适应八叉树 `l_min=6, l_max=16, T0=12, tmin=2`，盒内选 `medoid`（物理 3D 欧氏距离和最小，平局取 Morton 码最小）进 `L0`（三场景稳定 `19.2%–19.4%`），其余（含 1 点孤立盒）进 `L1`（`80.6%–80.8%`），严格 0 字节边信息。
- **双平移 Morton Top-8 检索**：路 1 原始 16-bit Morton 窗口 `W=32` + 路 2 坐标统一加常量 `0x5555`（`21845`）的 17-bit 无溢出 Morton 窗口 `W=32` → 合并去重 → `float64` 真实物理 3D 距离稳定排序取 Top-8（`Recall@1 = 97.8%–98.5%`, `Recall@8 = 89.1%–91.6%`, `6.8–14.6 ms`）。
- **编解码 Bit-Exact 铁律**：编码端与解码端必须共用同一份确定性代码、输入硬量化重建值 $(\hat{x}, \hat{\mathbf{s}}^{(L_0)}, \hat{\mathbf{v}}_{rp}^{(L_0)})$、无 `atomicAdd`、固定分块（`4096`）与 `allow_tf32=False`、`float16` 权重往返一致。

### 7.2 关键文件、Checkpoints 与可复用脚本
- **本会话总结报告（含 3 张最终 2×2 白底图 + 灵敏度曲线）**：[l0_l1_partition_retrieval_report.md](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/l0_l1_partition_retrieval_report.md)
- **最终 2×2 白底图（`(a) Rendered / (b) Gaussian center division (L0/L1) / (c) Scale similarity / (d) Normal alignment`）**：
  - [bicycle_partition_2x2.png](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/vis/bicycle_partition_2x2.png)
  - [kitchen_partition_2x2.png](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/vis/kitchen_partition_2x2.png)
  - [room_partition_2x2.png](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/vis/room_partition_2x2.png)
  - 灵敏度曲线：[l0_ratio_sensitivity_curve.png](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/vis/l0_ratio_sensitivity_curve.png)
- **可直接复用的只读脚本与统计 JSON**：
  - 核心分区/检索库：[eval_partition_and_vis.py](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/scratch/eval_partition_and_vis.py)
  - 合并 2×2 绘图脚本：[render_combined_2x2.py](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/scratch/render_combined_2x2.py)
  - `L0` 占比扫描脚本：[sweep_l0_ratio_accuracy.py](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/scratch/sweep_l0_ratio_accuracy.py)
  - 统计 JSON：[l0_l1_partition_retrieval_stats.json](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/scratch/l0_l1_partition_retrieval_stats.json)、[l0_ratio_sensitivity_stats.json](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/scratch/l0_ratio_sensitivity_stats.json)
- **复用基线 Checkpoints（`Geometry-GS v1.0 geometry_base` 35k）**：
  - `bicycle`：[stage_ckpt_step35000.pth](file:///root/autodl-tmp/Geometry-GS/experiments/geometry_gs_v1_core3/geometry_gs_geometry_base_bicycle_s0/checkpoints/stage_ckpt_step35000.pth)
  - `kitchen`：[stage_ckpt_step35000.pth](file:///root/autodl-tmp/Geometry-GS/experiments/geometry_gs_v1_core3/geometry_gs_geometry_base_kitchen_s0/checkpoints/stage_ckpt_step35000.pth)
  - `room`：[stage_ckpt_step35000.pth](file:///root/autodl-tmp/Geometry-GS/experiments/geometry_gs_v1_core3/geometry_gs_geometry_base_room_s0/checkpoints/stage_ckpt_step35000.pth)
  - 汇总指标：[core3_geometry_base_summary.json](file:///root/autodl-tmp/Geometry-GS/results/geometry_gs_mipnerf360/core3_geometry_base_summary.json)
- **仓库核心编解码接口**：[smol_geometry.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_geometry.py)、[smol_quantization.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_quantization.py)、[smol_entropy_model.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_entropy_model.py)、[smol_attribute_codec.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_attribute_codec.py)、[smol_package_codec.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_package_codec.py)
- **运行环境**：`/root/miniconda3/bin/python`（PyTorch `2.1.2+cu118`，RTX 4090 D 48GB）

### 7.3 用户偏好与硬红线（必须严格遵守）
- **协作节奏铁律**：**未经用户明确回复“确认执行”，绝不得开始任何正式实验或改动业务代码**；每步先讨论对齐细节再推进；诚实直陈负结果与权衡，不要自行假设缺失信息。
- **超参与方法原则**：所有新超参必须**无量纲且跨室内/室外统一**（严禁按场景调参）；方案追求有鲜明几何特点、简洁优雅，排斥简单堆砌。
- **可视化偏好**：仅输出**白底论文风格 2D PNG**（不导出 `.ply`）；使用 `Gaussian center division` 而非 `Anchor division`。
- **Git 红线**：严禁修改/提交/合并进 `main`、严禁 `force push`、严禁删除 `main`/开发分支/`baseline-smol-gs-repro` tag、严禁修改冻结的 `smol_gs.yaml` / `geometry_gs_step1.yaml`；提交时须使用 `-c user.name="jackie" -c user.email="1421259581@qq.com"`。

---

## 8. 需要用户确认的事项（下一对话开场先对齐）

1. **`[待确认]` 是否立即执行 P0（15 秒只读摸底）**：在现有 3 个 `geometry_base` 35k checkpoint 上测算“彻底去掉 `Hash Grid`（`221 KB → 0 KB`）”与“微型 `Hash Grid`”在 `scales / rotations / features` 三流上的真实净字节总账？
2. **`[待确认]` `features` 流的范围边界**：本会话前半段用户暂定“先不涉及 `feature`”，但彻底去掉共享的 `221 KB` `Hash Grid` 必须同时给 `features` 提供上下文替代方案（例如复用同一套 `L0 → L1` 框架同时预测 `features`）。请确认下一对话摸底时是否**把 `features` 纳入 `L0 → L1` 去哈希总账一起评估**？
3. **`[待确认]` 第 1 步 + 第 2A 步正式锁定**：是否正式锁定 **`T0=12, tmin=2, medoid`（`L0 ≈ 19.3%`）+ 双平移 Morton `W=32×2` Top-8** 作为后续所有实验的固定底座？
4. **`[待补充]` 工作区现有 `adaptive_erank` 未提交改动与磁盘清理**：目前 `main` 工作区留有未提交的 `adaptive_erank` 代码且 `/root/autodl-tmp` 仅余 `13G`，后续立项写代码前如何处理该未提交改动及是否清理旧实验目录（待补充）。
