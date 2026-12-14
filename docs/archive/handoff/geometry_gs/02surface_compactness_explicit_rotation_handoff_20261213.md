# Geometry-GS 阶段二交接文档：单层表面紧致化与显式经典 Rodrigues 旋转解耦

- **日期**：2026-12-13（由原 `02geom_shape_consistency_handoff_20261212.md` 同步更新并重命名；本阶段完成**单层表面紧致化**与**显式经典 Rodrigues 旋转解耦**，尚未进入下一阶段的**局部几何形状一致性**）
- **仓库路径**：`/root/autodl-tmp/Geometry-GS`
- **当前分支与 HEAD**：
  - **本阶段里程碑归档分支**：`dev/explicit-geom-rodrigues` @ `e94a738`（已推送至 `origin/dev/explicit-geom-rodrigues`，含单层表面紧致化 `8885371` + 显式经典 Rodrigues 旋转 `e94a738`）
  - **下一阶段开发分支（当前检出）**：`dev/geom-shape-consistency` @ `e94a738`（本地新建，尚未推送，用于下一阶段“局部几何形状一致性”研究）
  - **基线保护**：`main` / `origin/main` / tag `baseline-smol-gs-repro` 锁定于 `55de64b689c9c05518212700faed079841569450`（严禁修改）
- **上一份交接文档**：`develop_handoff/01step1_scale_representation_handoff_20261211.md`（记录 Step 1 Route A 基座 `B0`）
- **实验脚本与诊断目录**：
  - M1–M4 与 Module 1：`/root/.gemini/antigravity/brain/f6bdc65f-52c9-4e25-842a-689fd95b440f/scratch/`
  - 显式经典 RP 旋转与三场景泛化：`/root/.gemini/antigravity/brain/f1490c8d-3d6a-472a-a907-efab53fd2d00/scratch/`

> **事实分级约定**：本文明确区分 **[已确认事实]**（有代码/日志/真实码流 JSON 佐证）、**[假设]**（理论推导或待端到端验证）与 **[待确认信息]**（需下一阶段与用户对齐）。

---

## 1. 任务定位与阶段划分

- **研究主线 [已确认事实]**：
  - 核心目标为 **3DGS 压缩编码 + 几何重建质量协同提升**，基于 `/root/autodl-tmp/Geometry-GS`（Smol-GS v3 独立复现 + Step 1 Route A 基座 `B0`）。
  - 总体分三阶段推进：
    1. **阶段一（`dev/canonical-scale-representation`, `5430c5b`）**：移除 `MLP_scaling`，建立显式物理对数尺度基座 `B0`（5 MLP → 4 MLP）。**已完成并推送。**
    2. **阶段二（本阶段，`dev/explicit-geom-rodrigues`, `e94a738`）**：
       - **Part A（沿射线单层表面紧致化，`8885371`）**：`exp_cap` 饱和不透明度正则 + `L_depth_var` 边缘感知对数深度射线方差损失，消除多层半透明云雾，直接压低基元数 $N$ 与射线厚度。
       - **Part B（显式静态朝向解耦 + 经典 Rodrigues 参数 $\mathbf{v}_{rp}$ 熵编码，`e94a738`）**：移除 `MLP_rotation`（4 MLP → 3 MLP），彻底将旋转从 `_feature` 解耦出来，完成 **全显式静态几何（`xyz` + 物理对数尺度 + 经典 RP 朝向 $\mathbf{v}_{rp}$）与纯外观特征（`_feature`）的完全分离**。
       - **→ 阶段二已完成全链路编解码、171/171 单测与三场景零调参验证，并已推送至 `origin/dev/explicit-geom-rodrigues`。**
    3. **阶段三（下一阶段，`dev/geom-shape-consistency`）**：在全显式静态几何底座上，正式开展 **局部几何形状一致性** 研究（面向局部表面法向/朝向/尺度协同一致，重点攻克当前 `rotations.smolac` 的空间可预测性瓶颈 `r_cond/r_raw = 0.89–0.95`）。**尚未开始。**

---

## 2. 当前仓库与测试状态 [已确认事实]

- **Git 提交链（`dev/explicit-geom-rodrigues` & `dev/geom-shape-consistency`）**：
  - `e94a738`：`Add explicit static rotation with Classical Rodrigues Parameters (v_rp) entropy coding`（15 文件：`+1572 / -132`，含 `tests/test_smol_explicit_rotation.py`）
  - `8885371`：`Add Layer 1 single-layer surface compactness (exp_cap + depth_var)`（6 文件：`+685 / -8`，含 `tests/test_smol_surface_compactness.py`）
  - `5430c5b`：`docs: add Step 1 handoff summary and Step 1/2 design plans`
- **工作区状态**：所有跟踪代码文件干净无修改；仅本交接文档为未跟踪文件。
- **回归测试**：在 `e94a738` 上全量单元测试 **`171/171` 全部通过**（`37.97s`），覆盖 `o24`/`d2` 协方差与渲染精确不变性、Stage 4–5 训练、11 通道参考分母 `rate_loss` 及 `float16` 真实 `rotations.smolac` 算术编解码位精确往返。
- **硬件与磁盘**：RTX 4090 D 48GB 空闲，无后台任务运行；`/root/autodl-tmp` 已清理冗余 checkpoint `24.07 GB`，当前剩余 **`41 GB`**（已用 `30G / 70G`, `43%`）。

---

## 3. 阶段二核心方法与实测结论 [已确认事实]

### 3.1 Part A：沿射线单层表面紧致化（`8885371`）
- **机制**：
  - `--smol_opacity_reg_penalty exp_cap --smol_opacity_reg_cap_tau 0.20`：将 Stage 3 L1 不透明度正则改为饱和惩罚 $\tau(1 - e^{-\alpha/\tau})$，停止惩罚已成实心的核心表面高斯，通过遮挡更彻底地剪枝后方多层冗余云雾。
  - `--smol_depth_var_lambda 0.002 --smol_depth_var_start_step 15000 --smol_depth_var_end_step 30000 --smol_depth_var_ramp_steps 500 --smol_depth_var_eps_rel 0.05 --smol_depth_var_alpha_min 0.90 --smol_depth_var_edge_sigma 0.10`：边缘感知对数深度射线方差损失，将多峰云雾拉成单层薄壳。
- **单独叠加在 `B0`（保留 `MLP_r`）上的三场景均值（`E_AB_joint` vs `B0`）**：
  - `N -7.8%`、真实体积 `-5.6%`（`-309 KB`/场景）、PSNR `+0.009 dB`、SSIM `+0.0015`、LPIPS `-0.0026`、FPS `+5.6%`、射线厚度 $\sigma_z/D$ 降 `2.7×–6.5×`、多视角深度误差降 `2.2×–4.2×`、Plane 0 穿透降 `5.1×–29.5×`。

### 3.2 Part B：显式静态朝向 + 经典 Rodrigues 参数 $\mathbf{v}_{rp}$ 熵编码（`e94a738`）
- **设计（方案 A，简洁无奇点）**：
  - **架构解耦**：开启 `--smol_use_explicit_rotation` 后彻底移除 `MLP_rotation`（解码器仅剩 `mlp_opacity`、`mlp_color`、`mlp_oct` 3 个 MLP，权重由原始 5-MLP `181.1 KB` / 4-MLP `140.3 KB` 降至 **`99.4 KB`**）。
  - **Stage 1–3 (`0 -> 20k`)**：每个高斯显式维护静态单位四元数 `_explicit_rotation [N, 4]`（学习率 `0.002 -> 0.001`，完整接入 ADC densify/prune/commit/checkpoint）。
  - **Stage 4 入口 (`step 20k`) 一次性精确 $\Sigma$-不变转换**：采用 Liu et al. (2025) 24-fold **`O24`** 对称规范化（降序重排 3D 对数尺度 $s_0 \ge s_1 \ge s_2$ + $D_2$ 符号翻转取最大 $|w_{reg}| \ge 0.5$），得到**经典 Rodrigues 参数**：
    $$\mathbf{v}_{rp} = \mathbf{n}\tan\left(\frac{\theta}{2}\right) = \left(\frac{x_{reg}}{w_{reg}}, \frac{y_{reg}}{w_{reg}}, \frac{z_{reg}}{w_{reg}}\right) \in [-1, 1]^3$$
    解码仅需 1 行有理逆映射 $q = \operatorname{normalize}([1, v_x, v_y, v_z])$（在 $\mathbb{R}^3$ 上 $C^\infty$ 光滑无奇点；亦保留 `--smol_rotation_canon_domain d2` 供消融）。
  - **Stage 4–5 (`20k -> 35k`) 熵编码**：`MLP_h` 扩展输出 3 维旋转均值/方差与共享自适应步长（`q_base_rotation = 0.08`，步长范围 `(0, 0.16)`），`rate_loss` 采用 `--smol_rate_loss_ref_channels 11` 对齐基线 per-element $\lambda_q$ 斜率，真实算术编码为 `rotations.smolac`（`SMOLAC01`）。

### 3.3 统一配置三场景跨场景实测（零 per-scene 调参）
- **统一超参**：`--smol_feat_dim 8 --smol_use_explicit_rotation --smol_rotation_canon_domain o24 --smol_q_base_rotation 0.08 --smol_rate_loss_ref_channels 11 --smol_lambda_q 0.002` + Part A（`exp_cap τ=0.20` + `depth_var λ=0.002`），仅沿用标准 `indoor / outdoor` profile。
- **真实 `float16` 无 zip 算术码流 + 4D 几何对比**：

| 场景 | 方法 | `N` | 真实体积 (总 bps) | PSNR ↑ | SSIM ↑ | Inria LPIPS ↓ | FPS ↑ | $\sigma_z/D$ ↓ | MV 深度误差 ↓ | 邻域尺度 $R^2$ ↑ | `s_cond/s_raw` ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kitchen`** (室内) | Smol-GS v3 | 364,916 | 3.777 MB (82.81) | 31.262 | 0.9210 | 0.1433 | 78.9 | — | — | — | 0.500 |
| | B0_Step1 | 366,149 | 3.709 MB (81.03) | 31.335 | 0.9204 | 0.1461 | 85.4 | 23.81% | 2.00% | 0.823 | 0.527 |
| | **Ours (`lq2e3`)** | **347,767** | **3.544 MB** (81.53) | 31.286 | **0.9217** | **0.1424** | **113.0** | **3.40%** | **0.43%** | **0.885** | **0.301** |
| | *Ours (`lq5e4`)* | *347,758* | *4.162 MB* (95.75) | *31.505* | *0.9242* | *0.1385* | *108.0* | *3.34%* | *0.42%* | *0.851* | *0.418* |
| **`room`** (室内) | Smol-GS v3 | 270,818 | 2.818 MB (83.24) | 31.977 | 0.9178 | 0.2312 | 113.0 | — | — | — | 0.530 |
| | B0_Step1 | 284,200 | 2.827 MB (79.57) | 31.974 | 0.9165 | 0.2330 | 117.7 | 36.70% | 2.77% | 0.718 | 0.557 |
| | **Ours (`lq2e3`)** | **264,001** | **2.653 MB** (80.40) | **32.087** | **0.9189** | **0.2294** | **155.0** | **8.03%** | **0.83%** | **0.799** | **0.374** |
| **`bicycle`** (室外) | Smol-GS v3 | 766,193 | 7.833 MB (81.78) | 25.218 | 0.7596 | 0.2557 | 78.7 | — | — | — | 0.561 |
| | B0_Step1 | 708,415 | 7.133 MB (80.55) | 25.161 | 0.7554 | 0.2598 | 128.5 | 25.06% | 3.94% | 0.757 | 0.633 |
| | **Ours (`lq2e3`)** | **673,634** | **6.967 MB** (82.74) | **25.219** | **0.7609** | **0.2496** | **157.8** | **11.33%** | **1.96%** | **0.837** | **0.418** |
| **三场景均值** | **Smol-GS v3** | 467,309 | 4.809 MB (总 14.43) | 29.486 | 0.8661 | 0.2101 | 90.2 | — | — | — | — |
| | **B0_Step1** | 452,921 | 4.556 MB (总 13.67) | 29.490 | 0.8641 | 0.2130 | 110.5 | — | — | — | — |
| | **Ours (`lq2e3`)** | **428,467** | **4.388 MB (总 13.17)** | **29.531** | **0.8672** | **0.2071** | **141.9** | **2.2×–7.0×↓** | **2.0×–4.6×↓** | **+0.06~0.08** | **0.30–0.42** |

- **关键结构发现**：
  1. **全维度严格超越两个基线**：三场景均值相对 `Smol-GS v3` 体积 **`-8.8%`**、PSNR **`+0.045 dB`**、SSIM `+0.0011`、LPIPS `-0.0030`、FPS **`+57.3%`**；相对 `B0_Step1` 体积 **`-3.7%`**、PSNR **`+0.041 dB`**、SSIM `+0.0031`、LPIPS `-0.0059`、FPS **`+28.4%`**；且 `kitchen` Plane 0 深度穿透从 `+175.6 mm` 降至 **`+4.1 mm`**（43×↓）。
  2. **码率自洽闭环**：新增的 `rotations.smolac`（`13.89–16.33 bps`）被解耦后的 `features.smolac`（`-9.9 ~ -12.2 bps`）+ `O24` 排序 `scales.smolac`（`-3.5 ~ -4.4 bps`，`93.4%–96.5%` 维持严格尺度降序）+ 去掉 `MLP_rotation`（`-40.9 KB`）+ 更低点数完全抵消并净省体积。
  3. **彻底消除 `MLP_r` 朝向塌缩**：`qSpread P50` 从 `B0` 的 `12.9° / 4.9° / 18.1°` 恢复至真实 3D 多样朝向 `67.5° / 77.6° / 77.3°`，无 clamp 亦数值稳定（`|v_rp| P95 = 0.85–0.92`, `P99 = 0.99–1.03`）。

---

## 4. 已证伪方向与消融教训（下一阶段请勿重复）[已确认事实]

| 方案 | 结论 | 实测证据 |
| :--- | :---: | :--- |
| **1. `hash_grid` 上追加免费 `xyz` 几何上下文预测 `scale/feat`** | **已证伪** | M3 Audit 3：额外可压缩天花板仅 `0.00–0.07 bps`。 |
| **2. 仅对 3D 尺度排序（保留隐式 `MLP_r`）** | **已证伪** | Step 1 v1 引发 $s_1=s_2$ 死锁与特征跳变；M3 Audit 1 净收益 ≤ 0（**注**：配合显式旋转在 Stage 4 一次性做 `O24` 联合排序则是**大胜**，实省 `3.5–4.4 bps` 且无死锁）。 |
| **3. 强制圆形薄盘（$s_1=s_2$）或切向尺度 kNN 平滑** | **已证伪** | M3 Audit 2：PSNR 暴跌 `-5.0 ~ -9.4 dB`（切向各向异性刚需）。 |
| **4. 直接存 3D 半球四元数 `(qx, qy, qz)`** | **已证伪** | M4 E2：需 `18.86 bps` 且在 $q_w \to 0$ 处量化放大；已被 `RP-O24` 全面超越。 |
| **5. `surfel_2d` 2D 薄面元 + 保留隐式 `MLP_r`（`f710134` 已退回）** | **触发止损** | `kitchen 15k` 掉 `-0.347 dB`（隐式旋转挤占 8D `_feature`），已回退。 |
| **6. 硬截断 `smol_feat_dim: 8 -> 6`（`kitchen 0 -> 35k, λ_q=1e-3`）** | **不如 `feat_dim=8`** | `N` 膨胀 `+10.7%`（`385.1k` vs `347.8k`），`3.939 MB @ 31.410 dB` 落后同体积 `feat_dim=8`（`31.430 dB`）且表面更厚（`σ_z/D 4.12%` vs `3.40%`）；保留 `feat_dim=8` 由熵模型自适应压比特更优。 |

---

## 5. 下一阶段起点与核心机会（`dev/geom-shape-consistency`）[已确认诊断 + 假设]

本阶段已把底座打磨为 **“单层薄壳 + 全显式静态几何（`xyz`, 有序 `scale`, 经典 RP `v_rp`）+ 3-MLP 纯外观解码器”**。下一阶段聚焦 **局部几何形状一致性** 时，当前最清晰的量化切入点是：

1. **最大剩余压缩与几何瓶颈：`rotations.smolac` 的空间条件熵比过高 [已确认事实]**
   - 三场景下尺度已高度局部一致：`s_cond/s_raw = 0.301 (kitchen) / 0.374 (room) / 0.418 (bicycle)`，邻域尺度 $R^2 = 0.80–0.89$，`scales.smolac = 11.37–13.83 bps`。
   - 但旋转仍占 **`13.89–16.33 bps`**，且 **`r_cond/r_raw = 0.895 (kitchen) / 0.889 (room) / 0.950 (bicycle)`**（`hash_grid + MLP_h` 对 $\mathbf{v}_{rp}$ 仅压掉 `5%–11%` 的标准差！）。
   - 同时，纯几何平面上的最短轴法向对齐度 `xyz_planar_disk_align (v3 < 20°)` 目前为 `42.8% (kitchen) / 31.4% (room) / 25.5% (bicycle)`，`kitchen Plane 0` 深度法向 `n_depth < 20°` 为 `15.2%`——**表明局部相邻高斯的朝向/形状尚未建立显式一致性约束**。
2. **为什么下一阶段研究闭环极其清晰 [假设，待验证]**：
   - 造成 `r_cond/r_raw` 高的两大物理来源：
     1. 同一局部平面/曲面上的相邻高斯法向不够一致、仍存在 `17%–26%` 站立卡片；
     2. 即使法向一致，面内切向主轴旋转自由度以及近各向同性高斯（$s_0 \approx s_1$ 或 $s_1 \approx s_2$）在 `O24` 排序切换时的离散跳变，会打断 $\mathbf{v}_{rp}$ 的空间连续性。
   - 现在 `v_rp` 与 `scale` 已是显式静态参数且直接进入 `hash_grid + MLP_h` 熵编码，任何有效的 **局部几何形状/朝向一致性约束或连续化表示**，都将同时体现在 **表面法向/形状质量提升** 与 **`rotations.smolac` 真实比特率下降** 上。
3. **可选并行工作**：
   - 将阶段二成果扩展评测至完整 Mip-NeRF 360 9 场景基准与多码率 RD 曲线；
   - 按需清理过期旧实验目录（如已废弃的 `S2_15k`、`kitchen_exprot_base15k`、`kitchen_exprot_E_AB_rp_o24_f6_lq1e3` 等）释放磁盘空间。

---

## 6. 关键接口、Checkpoints 与规范备忘 [已确认事实]

### 6.1 阶段二新增 CLI 参数（均默认关闭，零基线影响）
- **Part A（单层表面紧致化）**：
  - `--smol_opacity_reg_penalty exp_cap --smol_opacity_reg_cap_tau 0.20`
  - `--smol_depth_var_lambda 0.002 --smol_depth_var_start_step 15000 --smol_depth_var_end_step 30000 --smol_depth_var_ramp_steps 500 --smol_depth_var_eps_rel 0.05 --smol_depth_var_alpha_min 0.90 --smol_depth_var_edge_sigma 0.10`
- **Part B（显式经典 Rodrigues 旋转）**：
  - `--smol_use_explicit_rotation`
  - `--smol_rotation_canon_domain {o24, d2}`（默认 `o24`）
  - `--smol_q_base_rotation 0.08`
  - `--smol_rate_loss_ref_channels 11`（在 `per_element` 模式下保持与 11 通道基线一致的每比特梯度斜率）

### 6.2 关键 Checkpoints 与环境
- **Python 环境**：`/root/miniconda3/bin/python`（PyTorch `2.1.2+cu118`）
- **全量回归测试**：
  ```bash
  /root/miniconda3/bin/python -m unittest discover -s /root/autodl-tmp/Geometry-GS/tests -p "test_*.py"
  ```
- **阶段二三场景 Checkpoints（含 `20k` 与 `35k`）**：
  - `kitchen (lq5e4)`：`/root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/kitchen_exprot_E_AB_rp_o24_q008/checkpoints/stage_ckpt_step{20000,35000}.pth`
  - `kitchen (lq2e3)`：`/root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/kitchen_exprot_E_AB_rp_o24_q008_lq2e3/checkpoints/stage_ckpt_step35000.pth`
  - `room (lq2e3)`：`/root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/room_exprot_E_AB_rp_o24_f8_lq2e3/checkpoints/stage_ckpt_step{20000,35000}.pth`
  - `bicycle (lq2e3)`：`/root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/bicycle_exprot_E_AB_rp_o24_f8_lq2e3/checkpoints/stage_ckpt_step{20000,35000}.pth`
- **统一运行与 4D 几何评测脚本**：`/root/.gemini/antigravity/brain/f1490c8d-3d6a-472a-a907-efab53fd2d00/scratch/run_scene_exprot_rp.py`

### 6.3 铁律与用户偏好
- **Git 红线**：绝不修改/提交/合并进 `main`；绝不 `force push`；绝不删除 `main`、开发分支或 `baseline-smol-gs-repro` tag；仅经用户明确确认后在开发分支使用 `-c user.name="jackie" -c user.email="1421259581@qq.com"` 提交；严禁修改 `configs/rd_protocol/methods/smol_gs.yaml` 与 `geometry_gs_step1.yaml`；`/root/autodl-tmp/Geometry-GS-dev` 严格只读。
- **科研规范**：偏好简洁优雅的表示方法（排斥过度复杂编码）；所有新超参必须无量纲且室内外统一（零 per-scene 调参）；任何大改/长训练前先充分讨论对齐，待用户确认后再执行；诚实直陈负结果与码率权衡；可视化仅输出白底论文风 2D PNG（不导出 `.ply`）。
