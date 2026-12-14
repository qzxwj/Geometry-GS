# Geometry-GS 交接总结文档：局部旋转归因诊断与 $L_{\text{dn}}$ 止损复盘

- **日期**：2026-12-13
- **仓库路径**：`/root/autodl-tmp/Geometry-GS`
- **当前分支与 HEAD**：
  - **当前检出分支**：`dev/geom-shape-consistency` @ `e94a738`（工作区跟踪文件完全干净；本地分支，尚未推送）
  - **阶段二里程碑归档分支**：`dev/explicit-geom-rodrigues` @ `e94a738`（已推送至 `origin/dev/explicit-geom-rodrigues`）
  - **基线保护**：`main` / `origin/main` / tag `baseline-smol-gs-repro` 锁定于 `55de64b689c9c05518212700faed079841569450`（严禁修改）
- **前置交接文档**：
  - 阶段一（显式对数尺度 `B0`）：`develop_handoff/01step1_scale_representation_handoff_20261211.md`
  - 阶段二（单层表面紧致化 + 显式经典 RP 旋转 `e94a738`）：`develop_handoff/02surface_compactness_explicit_rotation_handoff_20261213.md`
- **本次会话诊断与消融记录目录**：`/root/.gemini/antigravity/brain/94514bfd-93d9-47cb-95ae-29cc9af981b1/scratch/`

> **事实分级约定**：本文严格区分 **[已确认事实]**（有代码/日志/真实码流 JSON 实测佐证）、**[假设]**（理论推导或待实测验证）与 **[待确认信息]**（需下一个对话与用户对齐）；信息不足处标注 **待补充**。

---

## 1. 任务背景与目标

- **总研究目标 [已确认事实]**：
  - 面向 **顶刊 / 顶会投稿**，打造 **Geometry-GS（3DGS 压缩编码 + 几何重建质量协同提升）**，需要严谨、全面、详实的定量主表、消融分析、深度/法向/切片可视化及后续 TSDF/Mesh 几何评测。
  - 已完成的阶段一 + 阶段二底座（`e94a738`）为：**沿射线单层表面紧致化（`exp_cap τ=0.20` + `L_depth_var λ=0.002`）+ 全显式静态几何（`xyz` + 物理对数尺度 + `O24` 经典 Rodrigues 参数 $\mathbf{v}_{rp}$）+ 3-MLP 纯外观解码器**。
  - 三场景零调参均值（`kitchen / room / bicycle`, `lq2e3`）已全面超越 `Smol-GS v3`：**体积 `-8.8%`**、PSNR `+0.045 dB`、SSIM `+0.0011`、LPIPS `-0.0030`、FPS **`+57.3%`**、射线厚度 $\sigma_z/D$ 降 `2.2×–7.0×`、多视角深度误差降 `2.0×–4.6×`、`kitchen Plane 0` 穿透降 `43×`（`+175.6 mm → +4.1 mm`）。
- **本轮对话聚焦的问题 [已确认事实]**：
  - 针对阶段二遗留瓶颈——`rotations.smolac` 占 `13.89–16.33 bps` 且条件熵比 `r_cond/r_raw = 0.889–0.950`，同时平面最短轴法向对齐度 `v3 < 20°` 仅 `25.5%–42.8%`、`kitchen Plane 0` 渲染深度法向 `n_depth < 20°` 仅 `15.2%`——系统定位根因、评估“局部朝向/旋转一致性”的真实收益上限（ROI），并在**偏好极简 1 行 `v_rp` 解码器（路线 A）**的前提下验证是否值得引入新模块。

---

## 2. 当前进展 [已确认事实]

1. **完成第 0 步跨三场景只读归因诊断**：在 `kitchen / room / bicycle` 的 `20k` 与 `35k`（共 7 个 checkpoint）上完整量化了 4 个根因假设（H1–H4）、形状格局及路线 A 的理论压缩天花板与精确对角耦合损耗。
2. **完成 3 组端到端受控消融（`kitchen, lq2e3`, 官方 `float16` 无 zip 码流 + 4D 几何 + 朝向序参量）**：
   - 消融 1：仅模块 **3C**（连通分量 + GPU 波前传播连续 `D2` 分支初始化，`20k → 35k`）；
   - 消融 2：模块 **3A**（尺度无关对数深度-法向一致性 $L_{\text{dn}}, \lambda=0.02$，未做梯度隔离）+ **3C**（`0 → 35k`）；
   - 消融 3（选择 1）：极简模块 **3A-clean**（$L_{\text{dn}}, \lambda=0.005$，严格隔离 `scales/opacity` 梯度，移除 3C，`15k → 35k`）。
3. **完成止损回退与环境清理（已获用户确认）**：
   - 全部未提交的 3A/3C 试探代码与临时单测已完整回退，仓库恢复至干净的 **`e94a738`**（仅交接文档未跟踪）；
   - 已删除 `experiments/geom_shape_consistency_v1/` 废弃目录，保留全部 JSON 诊断/消融记录在会话 `scratch/`；
   - 全量回归测试 **`171/171` 全部通过**（`36.89s`）；`/root/autodl-tmp` 剩余 **`41G`**，RTX 4090 D 48GB 空闲、无后台任务。

---

## 3. 关键结论与决策

### 3.1 根因归因核心事实 [已确认事实]
1. **彻底排除编码器容量瓶颈（H4）**：三场景 35k 下 `MLP_h` 的 `r_cond/r_raw`（`0.895 / 0.889 / 0.950`）均**优于**理想 3D 16-NN（`0.957 / 0.946 / 0.969`）；`20k → 35k` 压缩过程基本保住了法向质量（`v3 < 20°` 波动在 `-1.0% ~ +3.5%`），但 `rate_loss` 无法自动拉齐本就无序的 `v_rp` 场。
2. **形状格局（H3b）**：全场景已有 **`60%–73%`** 是扁盘（$s_1/s_2 \ge 2$，其中多数是细长扁盘 `44%–62%`），近圆盘（$d_{01} < 0.5$）仅 `13%–20%`；同时存在 **`13%–19%`** 的真实 1D 针状结构（线/辐条/草叶），因此**严禁加全局强制压扁或强制圆盘正则**。
3. **拓扑接缝（H3a）与正交自由度拆解（H1 vs H2）**：
   - `20%–45%` 的高斯贴近 `|v_rp| > 0.8` 边界，`35.7%–42.4%` 的邻域点对被逐点 `argmax|w|` 撕裂到不同 `D2` 分支；
   - 邻域法向（2 DoF）中位夹角高达 `39°–48°`（平面扁盘亦达 `38.4°–47.5°`）；
   - 平行传输后的面内切向角 $\Delta\phi$（1 DoF）呈现明显分层：近圆盘（$d_{01}<0.3$）近似纯随机（`40°–43°`，随机理论值 `45°`），而强各向异性高斯（$d_{01}\ge 0.7$）邻域中位夹角已自然收敛至 `13.6°–26.5°`；但局部向列序参量 $R_{\text{nem}}$ 仍仅 `0.29–0.40`（各向异性加权 `0.37–0.50`）；
   - 在斜平面上固定法向后，残余随机 $\phi$ 会在对角高斯 `v_rp` 熵模型中诱发 **`1.33–1.91 bps`（平面子集）/ `0.88–0.97 bps`（全场景）** 的精确信息论对角耦合损耗。

### 3.2 关键战略决策 [已确认事实]
1. **放弃“3A + 3B + 3C 局部旋转一致性”复杂堆叠路线（ROI 过低）**：
   - 按 `kitchen` 真实码流预算（总 `81.53 bps / 3.544 MB`）：`features 29.76 bps (36.5%)` > `geometry 17.41 bps (21.4%)` > `rotations 14.04 bps (17.2%)` > `scales 11.37 bps (13.9%)` > `hash+MLPs 8.94 bps (11.0%)`。
   - 3C 单独实省仅 `0.17 bps`（总体积 `-0.2%`）；纯法向对齐理论上限仅 `~1.0–1.5 bps`（`~1.5%`）；要再从面内角 $\phi$ 压出 `2–3 bps` 就需叠加 3D kNN 刷新 + 鲁棒核 + 各向同性门控（3B），显著增加复杂度与超参耦合，且稍扰动 `scales/features` 就会净亏——用户明确判断设计过于复杂、ROI 不高，决策放弃。
2. **正式止损并证伪“中心深度 3DGS 上的自监督 $L_{\text{dn}}$”**：
   - 标准 3DGS 光栅化使用每高斯中心常深度 $z_i$（而非 2DGS/GOF 修改 CUDA 内核实现的射线-椭球精确求交），单视角渲染深度图在相邻基元间天然呈分段台阶状；
   - 未隔离强权重 `λ=0.02` 虽大幅改善单视角深度法向与多视角深度误差，但本质是靠扭曲/糊大尺度磨平台阶（`scales +1.65 bps`、`扁盘率 59.9% → 51.2%`、`PSNR -0.13 dB`、总体积 `+60 KB`）；
   - 严格隔离 `scales/opacity` 梯度并降权至 `λ=0.005` 后，所有深度法向与多视角深度增益全部消失，且射线厚度 $\sigma_z/D$ 仍反向变厚（`3.40% → 4.49%`）。
   - **决策**：在不改 CUDA 光栅化内核的前提下，彻底停止在中心深度 3DGS 上尝试 $L_{\text{dn}}$，回归干净的 `e94a738` 基座。

---

## 4. 已尝试方案与结果 [已确认事实]

### 4.1 Step 0 路线 A 仿真天花板（`35k lq2e3`，离散高斯 NLL bps，全场景 / 平面子集）
| 仿真情景（1 行 `v_rp` + 对角 `MLP_h`） | `kitchen` NLL (耦合损) | `room` NLL (耦合损) | `bicycle` NLL (耦合损) |
|---|---:|---:|---:|
| **S0**：现有 `v_rp` 基线 | `13.77 / 13.87` (`0.61/0.62`) | `13.25 / 13.52` (`0.72/0.59`) | `15.51 / 15.83` (`0.47/0.40`) |
| **S1**：仅连续 `D2` 分支（零几何改动） | `13.52 / 13.62` (`0.63/0.62`) | `12.82 / 13.16` (`0.78/0.63`) | `15.28 / 15.64` (`0.51/0.46`) |
| **S2**：法向对齐 + 保留 $\phi$ + 连续 `D2` | `12.71 / 11.79` (`0.97/1.33`) | `12.67 / 11.70` (`0.96/1.59`) | `15.18 / 14.18` (`0.88/1.91`) |
| **S3L**：S2 + 对 `d01<1.0` 对齐局部主切向 | `12.02 / 10.69` (`0.80/0.97`) | `12.26 / 11.19` (`0.89/1.25`) | `14.80 / 13.77` (`0.84/1.39`) |
| **S4**：法向 + 切向全平滑（路线 A 极限） | `7.31 / 5.86` (`0.19/0.22`) | `7.61 / 5.81` (`0.16/0.17`) | `9.39 / 7.24` (`0.17/0.15`) |

### 4.2 端到端受控消融实测（`kitchen, lq2e3`，真实 `float16` 无 zip 码流 + 4D 几何）
| 指标 | 阶段二基线 (`e94a738`) | 消融 1：仅 **3C** (`20k→35k`) | 消融 2：**3A (`0.02`,未隔离)+3C** | 消融 3：**3A-clean (`0.005`,隔离)** |
|---|---:|---:|---:|---:|
| **`N`** | 347,767 | 347,744 | 342,575 | 342,541 |
| **真实体积 (总 bps)** | **3.544 MB (81.53)** | 3.544 MB (81.54) | 3.604 MB (84.17, 负) | 3.511 MB (82.01, 单点增) |
| **PSNR / SSIM / LPIPS** | **31.286 / 0.9217 / 0.1424** | 31.278 / 0.9217 / 0.1424 | 31.155 / 0.9204 / 0.1450 | 31.262 / 0.9213 / 0.1430 |
| `scales` bps / `s_c/r` | **11.37 / 0.301** | 11.38 / 0.305 | **13.02 / 0.377** (暴涨) | 11.65 / 0.315 |
| `features` bps | **29.76** | 29.93 | 30.98 | 29.92 |
| `rotations` bps / `r_c/r` | 14.04 / 0.895 | **13.87 / 0.819** | 13.92 / 0.810 | 14.10 / 0.895 |
| 射线厚度 $\sigma_z/D$ P50 | **3.40%** | 3.39% | 4.30% (变厚) | 4.49% (变厚) |
| 多视角深度误差 P50 | 0.43% | 0.44% | **0.23%** (1.85×↓) | 0.48% (消失) |
| Plane 0 `n_depth < 20°` (P50) | 15.2% (44.7°) | 15.1% (44.8°) | **33.0% (29.0°)** (2.2×↑) | 13.5% (45.5°, 消失) |
| 平面 `v3<20°` / 站立卡 `>60°` | 42.8% / 17.5% | 43.6% / 15.7% | 44.8% / **11.9%** | 41.7% / 16.4% |
| 扁盘占比 / 尺度保序率 | **59.9% / 96.5%** | 59.9% / 96.4% | 51.2% / 92.4% (退化) | 58.1% / 96.0% |
| **结论** | **保留为干净基座** | 收益过小 (`-0.17 bps`)，舍弃 | 尺度/画质副作用过大，舍弃 | 触发止损，证伪 $L_{\text{dn}}$，已回退 |

> **切勿重复的累计证伪方向**：除本轮 3A ($L_{\text{dn}}$) 与 3B/3C 外，前两阶段已证伪方向（见 `02` 号交接文档第 4 节：免费 `xyz` 上下文、保留 `MLP_r` 下的尺度排序、强制圆盘/切向尺度平滑、半球四元数、`surfel_2d+MLP_r`、硬截断 `feat_dim 8→6`）同样严禁重复。

---

## 5. 未解决问题与风险

1. **现有 `e94a738` 的多视角 TSDF / Mesh 真实质量尚未摸底 [待确认信息 / 待补充]**：
   - **[假设]** 多视角 TSDF 融合会天然平滑单视角中心深度微锯齿，真正毁掉 Mesh 的是多层云雾穿透与多视角深度漂移；鉴于 `e94a738` 已将穿透降 `43×`、射线厚度降 `2.2×–7.0×`、多视角深度误差降 `2.0×–4.6×`，其 TSDF/Mesh 可能已经大幅领先 `Smol-GS v3`（需实测验证）。
   - 环境是否已安装 `open3d` 等 Mesh/TSDF 工具库：**待补充**（下一个对话需先 1 行命令检查）。
2. **顶刊投稿的核心卖点取舍尚未定锤 [待确认信息]**：
   - 当前三场景均值相对 `Smol-GS v3` 压缩率为 `-8.8%`（画质全面反超、FPS `+57.3%`、几何多维 `2×–43×` 提升）。需与用户确认：这是已经足够收束进入全 9 场景 + 多码率 RD + Mesh 评测，还是需要继续向更大压缩率差距（`-15% ~ -25%`）冲刺。
3. **旧集成单测的偶发 CUDA 非确定性风险 [已确认事实]**：
   - `tests/test_smol_stage_training_integration.py::test_shortened_stages_transitions_events_and_losses` 在极偶发情况下会因 `diff_gaussian_rasterization` 原子加非确定性导致 4 个远点在 50 步窗口内未触发剪枝（非本阶段引入，5/5 独立复现与当前 `171/171` 均通过；后续如遇偶发失败先独立复跑确认，勿误判回归）。
4. **阶段二 9 场景扩展与旧实验目录清理 [待补充]**：
   - 阶段二成果目前仅完成 `kitchen / room / bicycle` 三场景实测，完整 Mip-NeRF 360 9 场景与多码率 BD-Rate 曲线尚未补齐。

---

## 6. 下一步行动（按优先级列出，执行前须与用户确认）

- **P0 — 路径 1（强烈建议首选，~10 分钟只读摸底）**：
  - 检查 Python 环境几何库（如 `open3d`），对现有 `e94a738` vs `Smol-GS v3`（与 `B0`）做一次 **TSDF/Mesh 融合对比** 及 **白底论文风 2D 深度/误差/切片可视化**，直观评估现有底座在顶刊审稿标准下的几何硬实力。
- **P1 — 路径 2（若用户希望显著拉大压缩率优势）**：
  - 放弃再抠占比仅 17% 的 `rotations.smolac`，转向真正码流大头的零训练诊断：
    1. **进一步无损/低损压低基元数 $N$**（每减少 10% $N$ 同步省 `xyz+feat+scale+rot` 共 `~8 bps` 且涨 FPS）；
    2. **纯外观 `features.smolac`（`29.76 bps`, `36.5%`）压缩空间分析**（移除 `MLP_s/MLP_r` 后外观特征的冗余结构、通道熵分布与量化/正则潜力；注意勿简单硬截断 `feat_dim: 8→6`）。
- **P2 — 路径 3（若 P0 确认现有方法已足够扎实）**：
  - 锁定极简优雅的 `e94a738` 方法架构，系统补齐：Mip-NeRF 360 全 9 场景评测、多码率（$\lambda_q$ 扫描）RD 与 BD-Rate 曲线、消融主表（`Smol-GS v3 → B0 → +Part A → +Part B`）及顶刊级几何/Mesh/视觉对比图（如需接入 DTU / Tanks & Temples 真值几何基准则同步规划）。

---

## 7. 重要上下文 [已确认事实]

- **核心术语**：
  - `B0`：阶段一显式对数尺度基座（4 MLP，无 `MLP_scaling`）。
  - `e94a738`：阶段二完整基座（单层紧致化 `exp_cap + L_depth_var` + 显式经典 Rodrigues 参数 `v_rp` + `O24`，3 MLP）。
  - `r_cond/r_raw` / `s_cond/s_raw`：`MLP_h` 预测条件标准差与量化后全局原始标准差之比。
  - `R_nem`：平行传输后 16-NN 切向主轴的局部向列相序参量（`0` = 纯随机，`1` = 完全顺向一致）。
- **关键文件与产出位置**：
  - 深度紧致化模块：[utils/smol_depth_compactness.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_depth_compactness.py)
  - 旋转量化与 `O24` 规范化：[utils/smol_quantization.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_quantization.py)
  - 熵模型 `MLP_h`：[utils/smol_entropy_model.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_entropy_model.py)
  - 官方 `float16` 无 zip 评测：[scripts/eval_smol_nozip.py](file:///root/autodl-tmp/Geometry-GS/scripts/eval_smol_nozip.py)
  - 阶段二三场景评测脚本：`/root/.gemini/antigravity/brain/f1490c8d-3d6a-472a-a907-efab53fd2d00/scratch/run_scene_exprot_rp.py`
  - 本轮只读归因脚本与 JSON：
    - `/root/.gemini/antigravity/brain/94514bfd-93d9-47cb-95ae-29cc9af981b1/scratch/diag_step0_rotation_attribution.py`
    - `/root/.gemini/antigravity/brain/94514bfd-93d9-47cb-95ae-29cc9af981b1/scratch/step0_rotation_attribution_results.json`
    - `/root/.gemini/antigravity/brain/94514bfd-93d9-47cb-95ae-29cc9af981b1/scratch/summary_kitchen_3C_cohD2_lq2e3.json`
    - `/root/.gemini/antigravity/brain/94514bfd-93d9-47cb-95ae-29cc9af981b1/scratch/summary_kitchen_3A_dn002_3C_cohD2_lq2e3.json`
    - `/root/.gemini/antigravity/brain/94514bfd-93d9-47cb-95ae-29cc9af981b1/scratch/summary_kitchen_3A_clean_dn0005_lq2e3.json`
- **阶段二三场景 Checkpoints（可直接复用做路径 1 评测）**：
  - `kitchen (lq2e3)`：`/root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/kitchen_exprot_E_AB_rp_o24_q008_lq2e3/checkpoints/stage_ckpt_step35000.pth`
  - `room (lq2e3)`：`/root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/room_exprot_E_AB_rp_o24_f8_lq2e3/checkpoints/stage_ckpt_step35000.pth`
  - `bicycle (lq2e3)`：`/root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/bicycle_exprot_E_AB_rp_o24_f8_lq2e3/checkpoints/stage_ckpt_step35000.pth`
  - 基线 `Smol-GS v3`：`/root/autodl-tmp/Geometry-GS/experiments/phase6_refinement/all9_final/p6_smol_base_<scene>/`
  - 基线 `B0`：`/root/autodl-tmp/Geometry-GS/experiments/geometry_gs_step1_routeA_halfinit/geometry_gs_step1_smol_base_<scene>_s0/`
- **环境与回归命令**：
  - Python：`/root/miniconda3/bin/python`（PyTorch `2.1.2+cu118`，RTX 4090 D 48GB）
  - 全量单测：`/root/miniconda3/bin/python -m unittest discover -s /root/autodl-tmp/Geometry-GS/tests -p "test_*.py"`
- **用户偏好与硬约束**：
  - **风格与协作规范**：温和、直接、具体，重视研究主线与理论自洽；偏好简洁优雅表示、排斥复杂补丁；诚实汇报负结果与权衡；**任何改代码或启动实验前必须先讨论对齐，收到用户明确“确认执行”后再行动**。
  - **超参规范**：所有新超参必须无量纲且室内外统一（零 per-scene 调参）。
  - **可视化规范**：仅输出白底论文风 2D PNG，**不导出 `.ply`**。
  - **Git 红线**：严禁修改/提交/合并进 `main`；严禁 `force push`；严禁删除 `main`、开发分支或 `baseline-smol-gs-repro` tag；仅经用户明确确认后在开发分支使用 `-c user.name="jackie" -c user.email="1421259581@qq.com"` 提交；严禁修改 `configs/rd_protocol/methods/smol_gs.yaml` 与 `geometry_gs_step1.yaml`；`/root/autodl-tmp/Geometry-GS-dev` 严格只读。

---

## 8. 需要用户确认的事项 [待确认信息]

下一个对话开场建议先与用户确认以下 3 点再动手：
1. **方向选择**：下一步优先走 **路径 1（先用 10 分钟实测 `e94a738` vs `Smol-GS v3` 的 TSDF/Mesh 与深度可视化差距）**、**路径 2（转向大头 $N$ 或 `features.smolac` 压体积）**，还是直接进入 **路径 3（锁定 `e94a738` 补齐 9 场景与多码率 RD 基准）**？
2. **几何评测目标**：若开展 Mesh / 几何真值评测，除 Mip-NeRF 360 深度/TSDF 对比外，是否计划纳入带真值点云/Mesh 的标准几何数据集（如 DTU / Tanks & Temples，具体数据盘上是否已备好：**待补充**）？
3. **文档归档**：`develop_handoff/` 下未跟踪的 `02` 与 `03` 交接文档是否需要提交到当前开发分支（或继续保持本地未跟踪）。
