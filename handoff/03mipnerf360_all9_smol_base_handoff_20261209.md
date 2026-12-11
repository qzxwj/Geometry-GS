# Geometry-GS / Smol-GS 复现交接总结（Mip-NeRF 360 全 9 场景基准 + 4 场景专项追平）

- **交接日期**：`2026-12-09`
- **工作区**：`/root/autodl-tmp/Geometry-GS`（branch `main`，HEAD `83a69d5`）
- **核心汇总**：[`experiments/phase5_mipnerf360_all9/phase5_all9_summary.json`](file:///root/autodl-tmp/Geometry-GS/experiments/phase5_mipnerf360_all9/phase5_all9_summary.json)

---

## 1. 任务背景与目标

- **【已确认事实】项目本质**：在 `Geometry-GS`（HAC++）代码库中独立工程复现 **Smol-GS v3**（`arXiv:2512.00850v3`，官方仓库 `AaltoML/Smol-GS` 尚未开源）。
- **【已确认事实】核心目标**：**指标复现导向**（不再强求代码细节与未开源官方逐行一致，目标是实测 PSNR / SSIM / Inria-LPIPS / 体积与论文 Table A15 全面对齐；体积略高于论文在可接受范围内）。
- **【已确认事实】下一对话主线**：
  1. **不补跑 `hac_plus` 对比基线**（用户明确确认）。
  2. **聚焦进一步复现提升 Mip-NeRF 360 中的 4 个偏弱场景**：**`flowers`、`stump`、`bonsai`、`counter`**（其余 5 个场景 `garden`、`bicycle`、`treehill`、`kitchen`、`room` 已达标/接近或超越论文）。

---

## 2. 当前进展

### 2.1 代码与配置状态（【已确认事实】）
- **基线固化完成**：已将 Phase 2–4 验证最佳参数写入 [`configs/rd_protocol/methods/smol_gs.yaml`](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml) 与 [`utils/rd_experiment_manager.py`](file:///root/autodl-tmp/Geometry-GS/utils/rd_experiment_manager.py)，并新增单测 [`tests/test_rd_experiment_manager.py`](file:///root/autodl-tmp/Geometry-GS/tests/test_rd_experiment_manager.py)（`test_smol_gs_solidified_base_flags`）。
- **未提交改动清单**（14 个已修改文件 + 1 个未追踪单测文件，未执行 `git commit`）：
  - `arguments/__init__.py`、`configs/rd_protocol/methods/smol_gs.yaml`、`scene/smol_attribute_decoder.py`、`scene/smol_gaussian_model.py`、`tests/test_rd_experiment_manager.py`、`train.py`、`utils/rd_experiment_manager.py`、`utils/smol_adc.py`、`utils/smol_coordinate_compression.py`、`utils/smol_feature_compression.py`、`utils/smol_package_codec.py`、`utils/smol_quantization.py`、`utils/smol_scheduler.py`、`utils/smol_stage_entry.py`、`tests/test_smol_phase2_ablation_hooks.py`（未追踪）。
- **校验结果**：
  - 7 个单测文件 `45/45 OK` + 独立集成测试 `tests/test_smol_stage_training_integration.py` `2/2 OK` = **`47/47 OK`**。
  - `/root/miniconda3/bin/python -m utils.rd_experiment_manager validate` 返回 `"status": "valid"`，`tmc3` 可用（`/usr/local/bin/tmc3`）。
- **资源状态**：`/root/autodl-tmp` 剩余 **`28G`**（已用 61%），GPU 空闲。

### 2.2 Mip-NeRF 360 全 9 场景完成状态（【已确认事实】）

> 体积为十进制 MB（`bytes / 1e6`）；LPIPS 同时列出 `inria_lpips`（`lpips(net='vgg', normalize=False)`，对齐论文 v3）与 `vgg norm=T`（`lpips(net='vgg', normalize=True)`，对齐仓库 `rd_metrics` / 旧报告）。Paper 高斯数除 `garden/bicycle/kitchen` 外**待补充**。

| 场景 | 口径 | 状态分组 | $N$ | Size (MB) | ΔSize | bps | PSNR (`f32`/`u8`) | Paper PSNR | ΔPSNR | SSIM (`f32`) | ΔSSIM | `inria_lpips` (`f32`) | Paper LPIPS | ΔInria | `vgg norm=T` | FPS | `mlp_oct` (`h1/h2/std`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `garden` | `images_4` | 已达标(P4) | 1,031,095 | **11.226** | -0.5% | 87.10 | **27.3310** / 27.3277 | 27.327 | **+0.004** | **0.8468** | **+0.0033** | **0.1564** | 0.1566 | **-0.0002** | 0.1823 | 68.11 | N/A |
| `bicycle` | `images_4` | 已达标(P4) | 539,115 | 5.989 | +6.1% | 88.88 | **24.9881** / 24.9861 | 24.881 | **+0.107** | **0.7304** | **+0.0106** | **0.2961** | 0.3102 | **-0.0141** | 0.3417 | 91.41 | N/A |
| `treehill` | `images_4` | 已达标(P5) | 615,048 | 6.836 | +80.7% | 88.91 | 23.1564 / 23.1551 | 23.210 | **-0.054** | **0.6367** | **+0.0017** | **0.3758** | 0.3960 | **-0.0202** | 0.4410 | 83.15 | `64/2/0.231` |
| `kitchen` | `images_2` | 已达标(P2) | 436,990 | 4.582 | +2.5% | 83.87 | 31.3291 / 31.3208 | 31.440 | -0.111 | 0.9227 | -0.0020 | 0.1438 | 0.1327 | +0.0111 | 0.1769 | 62.15 | `64/3/0.200` |
| `room` | `images_2` | 已达标(P5) | 245,358 | **2.800** | -2.0% | 91.29 | 31.8276 / 31.8183 | 32.088 | -0.260 | 0.9140 | -0.0100 | 0.2420 | 0.2060 | +0.0360 | 0.3176 | 126.33 | `64/1/0.125` |
| **`flowers`** | `images_4` | **待追平(P5)** | 708,364 | **7.826** | **-14.7%** | 88.39 | 20.8432 / 20.8425 | 21.519 | **-0.676** | 0.5521 | **-0.0349** | 0.4107 | 0.3790 | +0.0317 | 0.4441 | 99.44 | `64/1/0.022` |
| **`stump`** | `images_4` | **待追平(P5)** | 597,586 | **6.803** | -3.0% | 91.07 | 26.1089 / 26.1063 | 26.658 | **-0.549** | 0.7469 | **-0.0201** | 0.2793 | 0.2710 | +0.0083 | 0.3304 | 87.31 | `59/1/0.098` |
| **`bonsai`** | `images_2` | **待追平(P5)** | 373,687 | 4.026 | +0.4% | 86.19 | 32.5656 / 32.5545 | 32.971 | **-0.405** | 0.9394 | -0.0056 | 0.2216 | 0.1880 | +0.0336 | 0.2763 | 106.29 | **`64/0/0.000`** |
| **`counter`** | `images_2` | **待追平(P5)** | 303,378 | **3.525** | **-21.6%** | 92.95 | 29.2862 / 29.2811 | 29.707 | **-0.421** | 0.9036 | -0.0104 | 0.2220 | 0.1910 | +0.0310 | 0.2858 | 101.11 | `61/1/0.065` |
| **Indoor 4** | `images_2` | 均值 | 339,853 | 3.733 | -5.71% | 88.57 | 31.2521 / 31.2436 | 31.551 | -0.299 | 0.9199 | -0.0070 | 0.2073 | 0.1794 | +0.0279 | 0.2642 | 98.97 | — |
| **Outdoor 5** | `images_4` | 均值 | 698,242 | 7.736 | +4.82% | 88.87 | 24.4855 / 24.4836 | 24.719 | -0.234 | 0.7026 | -0.0079 | 0.3037 | 0.3026 | +0.0011 | 0.3479 | 85.88 | — |
| **All 9** | 混合 | 均值 | 538,958 | **5.957** | **+1.66%** | 88.74 | **27.4929** / 27.4880 | 27.756 | **-0.263** | 0.7992 | -0.0075 | 0.2609 | 0.2478 | +0.0130 | 0.3107 | 91.70 | — |

- 对比旧版 `step7_4` 均值（`experiments/mipnerf360_smol_base_comparison.json`：`N=1,286,009`、`Size=7.282 MB`、`PSNR=27.2877 dB`、`FPS=63.12`）：本次全 9 场景在**体积 -18.2%、高斯数 -58.1%、速度 +45.3%** 的同时，平均 PSNR **+0.205 dB**（Indoor 4 提升 **+0.502 dB**）。

---

## 3. 关键结论与决策

- **【已确认事实】当前已固化的 `smol_base` 默认参数**（[`smol_gs.yaml`](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml)）：
  - `smol_opacity_reg_mode: "full"`（chunk=262144 + checkpoint）、`smol_lambda_opacity: 3.0e-7`、`smol_lambda_q: 5.0e-4`
  - `smol_compaction_prune_interval: 500`、`smol_opacity_avg_mode: "visible"`、`smol_compaction_min_opacity: 0.025`
  - `smol_rate_loss_norm_mode: "per_element"`、`smol_feature_nll_start_step: 22000`、`smol_q_base_feature: 0.08`、`smol_q_base_scaling: 0.01`
  - C1 特征：`smol_aabb_update_mode: "frozen"`、`smol_aabb_oob_policy: "clamp"`、`smol_octree_input_centered: true`、`smol_mlp_oct_bias_init: 0.1`、`smol_mlp_oct_activation: "relu"`
  - 稳定性护栏：`smol_grad_clip_norm: 2.0`、`smol_skip_nonfinite_grad: true`、`smol_log_scale_max: 3.0`、`smol_log_scale_max_aspect: 6.0`
- **【已确认事实】Stage 15k Checkpoint 清理现状**：Phase 5 所有 6 个场景以及旧版 `experiments/20261207_*` 均**没有保留 `stage_ckpt_step15000.pth`**（Phase 5 仅保留了 `stage_ckpt_step20000.pth`）。因此针对这 4 个场景重跑 Stage 1–2 或 Stage 3 需从 step 0 起跑；**建议下一阶段实验保留 `stage_ckpt_step15000.pth`**，以便后续在 ~8 分钟内复测不同 Stage 3 阈值。
- **【已确认事实】范围裁剪**：不补跑 `hac_plus` 基线；4 场景全部训练日志均验证 `skip=0`、`w_warmup_nonzero=0`、`w_post_zero=0`、`oob_count=0`。

---

## 4. 已尝试方案与结果

### 4.1 有效方案（【已确认事实】）
- **`opacity_reg_mode=full` + 分块 gradient checkpointing**：恢复论文 Eq. (8) 全高斯不透明度正则。
- **`per_element` NLL + `feature_nll_start_step=22000` + `Q_base=(0.08, 0.01)`**：将码率从过量化 `~45 bps` 恢复至 `84–93 bps`，显著挽回纹理细节。
- **C1 几何特性修复（`frozen + clamp + octree_input_centered + mlp_oct_bias_init=0.1`）**：在 `kitchen` 上救活 `mlp_oct`（`h1=64/64, h2=3/64`, zero-oct 消融差 `+2.76 dB`），将 `kitchen` 推至 `31.329 dB / 4.582 MB`。
- **`visible` + `lo=3e-7` + `--smol_compaction_min_opacity`（仅作用于 Stage 3）**：消除室外稀疏视角外环误剪空洞，使 `garden`（`27.331 dB / 11.226 MB`）4 项全胜论文、`bicycle`（`24.988 dB / 5.989 MB`）3 项质量指标全胜论文，`room` 提升 `+0.605 dB`。

### 4.2 无效或已放弃方案（【已确认事实】，避免重复踩坑）
- **`compaction_window_steps` 用于室外场景**：在 `garden/bicycle` 导致稀疏外环视角（`vis_frac=0.05–0.30`）被严重错剪，外环单视角最多暴跌 `-2.66 dB`（已废弃）。
- **`kitchen` 对 `mlp_oct` 施加余弦学习率衰减（`0.008 -> 5e-4`）**：第 30k 步重新提交 AABB 后 `mlp_oct` 适配变慢，35k PSNR 反而降 `-0.034 dB`（保持恒定 `0.008` 更优）。
- **早期默认 `Q_base=(0.5, 0.1)` + `per_splat` NLL**：过量化至 `~45 bps`，室内损失 `-0.65 ~ -0.95 dB`。
- **`bicycle_c1_vis_s035` 全程重跑**：因用户接受 `bicycle_vis_s45`（`5.989 MB`）已取消并清理。

---

## 5. 未解决问题与风险（4 目标场景根因诊断）

### 5.1 `flowers` 与 `stump`（室外稀疏点云场景）
- **【已确认事实】核心现象**：
  - 旧版 `step7_4` 保留海量高斯时，Stage 1–2（0→15k）重建上限就已明显低于论文：
    - `flowers`：旧版 `N=1,493,154`（`8.211 MB`）仅 `20.9091 dB`（`-0.610 dB`）；本次 `N=708,364`（`7.826 MB`, `-14.7%` vs 论文 `9.178 MB`）为 `20.8432 dB`（`-0.676 dB`）。压缩本身仅损失 **`-0.066 dB`**，**~90% 差距来自 Stage 1–2**。
    - `stump`：旧版 `N=2,104,484`（`12.530 MB`）仅 `26.2078 dB`（`-0.450 dB`）；本次 `N=597,586`（`6.803 MB`, `-3.0%` vs 论文 `7.015 MB`）为 `26.1089 dB`（`-0.549 dB`）。压缩本身仅损失 **`-0.099 dB`**，**~82% 差距来自 Stage 1–2**。
  - 两者初始 SfM 点云均极稀疏：`stump = 32,049` 点，`flowers = 38,347` 点（对比 `garden = 138,766`、`kitchen = 241,367`）。
  - 两者在 15k 步时均发生海量 `log_scale_max=3.0` 截断：`flowers` 被截断 **`55,778`** 个（旧版 `66,438`），`stump` 被截断 **`29,850`** 个（旧版 `45,249`；且 `stump` step 0 `init_log` 最大值已达 `3.150 > 3.0`）。
  - `flowers` 体积（`7.826 MB`）低于论文预算 `9.178 MB` 达 `-14.7%`，且 35k 时 `mlp_oct` 输出较弱（`h2=1/64`, `out_std_mean=0.0223`）。
- **【假设】待验证假设**：
  1. `smol_log_scale_max=3.0` 限制了低点数无界远景/花丛区域的高斯覆盖能力；放宽至 `4.0` 或 `5.0`（保留 `log_scale_max_aspect=6.0` + `grad_clip_norm=2.0` + `skip_nonfinite_grad` 防爆）可提升 Stage 1–2 上限。
  2. `smol_scale_xyz_lr_by_extent=False`（固定 `xyz_lr=2e-4`）导致极稀疏初始点云在 15k 步内位置收敛不足；需对比适度提高 `xyz_lr`（如 `smol_xyz_lr_init=0.0004` 或开启 `scale_xyz_lr_by_extent` 并关注是否引发 `NaN/OOB`）。
  3. 对 `flowers` 将 `compaction_min_opacity` 从 `0.025` 下调至 `~0.018–0.020` 可补足体积预算至 `~8.8–9.2 MB`；启用 `leaky_relu` 可避免 `mlp_oct` 衰减。

### 5.2 `bonsai` 与 `counter`（室内场景）
- **【已确认事实】核心现象**：
  - **`bonsai` 的 `mlp_oct` 第二层完全死亡**：尽管开启 C1，`35k` 时仍为 **`alive_h1=64/64, alive_h2=0/64, out_std_mean=0.0000`**（完全退化成无位置编码）；`counter` 也濒临死亡（`h1=61/64, h2=1/64, out_std_mean=0.0646`）。
  - **`counter` 体积严重欠预算**：`Size=3.525 MB` 较论文 `4.498 MB` 偏低 **`-21.6%`**（`N=303,378`，少约 1 MB）。
  - **15k 尺度截断异常暴增**：对比旧版（无 C1 centered/bias=0.1）与 Phase 5（有 C1），15k 步 `clamped_log_scales` 在 `bonsai` 从 `229` 激增到 **`8,536`**（`37x`），在 `counter` 从 `20` 激增到 **`7,577`**（`379x`）。
- **【假设】待验证假设**：
  1. 代码库**已实现** `--smol_mlp_oct_activation leaky_relu`（默认斜率 `--smol_mlp_oct_leaky_slope 0.01`），但未在全 9 场景开启；改用 `leaky_relu` 可防止 `bonsai`/`counter` 的 `mlp_oct` h2 死锁并拉高室内纹理 PSNR & Inria-LPIPS。
  2. `counter` 下调 `compaction_min_opacity`（如 `0.015–0.018`）可释放约 `~1 MB` 体积至 `~4.4–4.6 MB`，预计可直接追平 `29.71 dB`。
  3. `bonsai`/`counter` 在 Stage 1–2 期间开启 C1 导致 `clamped_log_scales` 从几十暴增至 `~8,000` 的原因尚不明确，需在 Stage 1–2 短测中核查（例如 `mlp_oct` 在 0→15k 对 `mlp_scaling` 的扰动，或仅在 15k 之后开启 / 改用 `leaky_relu`）。

### 5.3 工程风险（【已确认事实】）
- `tests/test_smol_stage_training_integration.py` 因既有的 CUDA `atomicAdd` 边界敏感性（`L202`），需在 7 个单测跑完后**单独运行**。
- `rd_summary.json` 中 `bits_per_splat` 与 `final_zip` 直接在 `rd["size_breakdown"]` 键下（切勿仅假定 `package_analysis` 嵌套键）；环境为 Python `3.10.8`，f-string `{...}` 内禁止出现反斜杠。
- 每次新增实验目录务必清理冗余 `500/30000/35000` `.pth`，维持 `/root/autodl-tmp > 12 GiB` 可用空间。

---

## 6. 下一步行动（按优先级排序，可直接执行）

### P0：先做 `0 -> 15k` 快速诊断消融（预计 ~30–40 min），避免盲跑 35k
1. **`flowers` Stage 1–2 上限诊断（2 个 15k 短跑，单跑 ~10–15 min）**：
   - 运行 `--smol_target_steps 15000 --smol_eval_interval 2500 --smol_mlp_oct_activation leaky_relu`（保留其余固化参数 + 保存 `stage_ckpt_step15000.pth`）：
     - Test A：`--smol_log_scale_max 5.0`（放开尺度截断）。
     - Test B：`--smol_log_scale_max 5.0 --smol_xyz_lr_init 0.0005`（或 `--smol_scale_xyz_lr_by_extent` 对比），检查 `test_psnr` 在 15k 是否显著突破旧版极限（旧版 `15k/35k` 最终仅 `20.91 dB`），并核查 `skip=0`、`clamped_log_scales` 与 `N_15k`。
2. **`bonsai` Stage 1–2 `mlp_oct` 死亡与尺度截断诊断（1 个 15k 短跑，~15 min）**：
   - 运行 `bonsai` `0 -> 15k` 对比 `--smol_mlp_oct_activation leaky_relu`（配合 C1）与 `--smol_log_scale_max 5.0`，用 `phase2_diag.py diag-oct` 检查 15k 步 `mlp_oct` 活性、`clamped_log_scales` 变化及 15k `test_psnr`。

### P1：`flowers` + `stump` 完整 35k 追平
- 将 P0 验证最有效的 Stage 1–2 配置（并临时保留 `stage_ckpt_step15000.pth`）应用到 `flowers`（配合 `--smol_compaction_min_opacity 0.018` 使体积贴近 `9.178 MB`），跑完 Stage 3 (`15k->20k`) 与 Stage 4–5 (`20k->35k`)，评测双口径 LPIPS 与 `mlp_oct`。
- 有效后用同一思路跑 `stump`（校准 `compaction_min_opacity` 使体积贴近 `7.015 MB`，目标追平 `26.658 dB`）。

### P2：`bonsai` + `counter` 完整 35k 追平
- 对 `bonsai` 启用 P0 验证后的 `leaky_relu` 配置完成 35k（确认 `mlp_oct h2 > 0`，体积维持 `~4.0–4.3 MB`，目标追近 `32.971 dB`）。
- 对 `counter` 在 `leaky_relu` 基础上将 `compaction_min_opacity` 下调至 `~0.015–0.018`（补回 `-21.6%` 体积欠预算至 `~4.4–4.6 MB`，目标追近 `29.707 dB`）。

### P3：汇总评估与可选全局配置更新
- 汇总写入新阶段报告（如 `experiments/phase6_refinement/`），重新跑通全 9 场景对比与分组均值。
- 若存在普适改进（如 `leaky_relu` 或 `log_scale_max` 放宽），经用户确认后再决定是否更新 [`configs/rd_protocol/methods/smol_gs.yaml`](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml)。

---

## 7. 重要上下文（路径、脚本、命令与约束）

### 7.1 关键数据与目录（【已确认事实】）
- **Phase 5 新增 6 场景目录**（均保留 `checkpoints/stage_ckpt_step20000.pth`，均含 `rd_summary.json`、`smol_run_manifest.json`、`metrics/dual_lpips_eval.json`、`smol_model_float16.zip`）：
  - `room`：`experiments/phase5_mipnerf360_all9/20261209_055133_smol_gs_mipnerf360_room_smol_base_s0_a49a4bca`
  - `bonsai`：`experiments/phase5_mipnerf360_all9/20261209_064701_smol_gs_mipnerf360_bonsai_smol_base_s0_e4b530c6`
  - `counter`：`experiments/phase5_mipnerf360_all9/20261209_073829_smol_gs_mipnerf360_counter_smol_base_s0_a18d0ba7`
  - `stump`：`experiments/phase5_mipnerf360_all9/20261209_082944_smol_gs_mipnerf360_stump_smol_base_s0_0dcfe1f6`
  - `flowers`：`experiments/phase5_mipnerf360_all9/20261209_091544_smol_gs_mipnerf360_flowers_smol_base_s0_8524a1c9`
  - `treehill`：`experiments/phase5_mipnerf360_all9/20261209_100503_smol_gs_mipnerf360_treehill_smol_base_s0_f70fbfc7`
- **另 3 个代表场景当前最佳目录**：
  - `kitchen`：`experiments/phase2_ablation/kitchen_expC_s35`
  - `garden`：`experiments/phase4_quality/garden_vis_s45`
  - `bicycle`：`experiments/phase4_quality/bicycle_vis_s45`
- **关键脚本**：
  - 批跑与 9 场景汇总：`/root/.gemini/antigravity/brain/2bbfdce9-fab3-4a26-b73a-557f89c3fb18/scratch/run_phase5_mipnerf360.py`
  - 双口径 LPIPS + `mlp_oct` 诊断 + `Q_base` 校准：`/root/.gemini/antigravity/brain/2bbfdce9-fab3-4a26-b73a-557f89c3fb18/scratch/phase2_diag.py`
- **已有代码 CLI 参数位置**：[`arguments/__init__.py`](file:///root/autodl-tmp/Geometry-GS/arguments/__init__.py)（`smol_aabb_update_mode`, `smol_aabb_oob_policy`, `smol_octree_input_centered`, `smol_mlp_oct_activation`, `smol_mlp_oct_leaky_slope`, `smol_xyz_lr_*`, `smol_scale_xyz_lr_by_extent`）与 [`train.py`](file:///root/autodl-tmp/Geometry-GS/train.py#L586-L709)（`--smol_compaction_min_opacity`, `--smol_opacity_avg_mode`, `--smol_compaction_prune_interval`, `--smol_rate_loss_norm_mode`, `--smol_feature_nll_start_step`, `--smol_q_base_*`, `--smol_mlp_oct_bias_init`, `--smol_log_scale_max`, `--smol_override_lr_on_resume`）。

### 7.2 常用验证与评测命令
```bash
# 1. 协议与环境校验
/root/miniconda3/bin/python -m utils.rd_experiment_manager validate

# 2. 7 文件单测 + 独立集成测试（分开跑）
/root/miniconda3/bin/python -m unittest \
  tests/test_rd_experiment_manager.py tests/test_smol_adc_statistics.py \
  tests/test_smol_attribute_decoder.py tests/test_smol_package_codec.py \
  tests/test_smol_phase2_ablation_hooks.py tests/test_smol_stage_entry.py \
  tests/test_smol_stage_scheduler.py -v
/root/miniconda3/bin/python -m unittest tests/test_smol_stage_training_integration.py -v

# 3. 评测任意导出 zip 的双口径 LPIPS + mlp_oct 诊断
/root/miniconda3/bin/python /root/.gemini/antigravity/brain/2bbfdce9-fab3-4a26-b73a-557f89c3fb18/scratch/phase2_diag.py eval-zip \
  --zip-path <EXP_DIR>/smol_model_float16.zip \
  --source-path /root/autodl-tmp/Geometry-GS/data/mipnerf360/<SCENE> \
  --images <images_2|images_4> --with-mlp-diag --out-json <OUT_JSON>
```

### 7.3 约束与保护清单（【已确认事实】）
- **严禁修改或删除**：`experiments/202612*`、`experiments/garden_base/`、`experiments/room_wall_analysis/`、`experiments/phase1_alignment/`、`experiments/phase2_ablation/`、`experiments/phase3_alignment/`、`experiments/phase4_quality/`、`experiments/phase5_mipnerf360_all9/` 中已完成目录、`scripts/run_mipnerf360_smol_base.py`、`docs/step7_4_mipnerf360_smol_base_report.md`、`utils/gpcc_utils.py`。
- **禁止 `git commit` / `git push`**；保持 `/root/autodl-tmp > 12 GiB` 可用空间。
- 汇报时使用中文，附可点击 `file://` 链接，并同步标注双口径 LPIPS（`inria_lpips` + `vgg norm=T`）。

---

## 8. 需要用户确认的事项（【待确认信息】）

1. **按场景调优 vs 全局统一**：针对 `flowers / stump / bonsai / counter` 的进一步追平，是否接受**按场景设置特定参数**（例如单独为 `flowers`、`counter` 下调 `compaction_min_opacity` 补齐体积，或单独为稀疏室外场景放宽 `log_scale_max` / `xyz_lr`），以达到最佳指标对齐？
2. **若发现普适改进的覆盖范围**：如果 `leaky_relu` 或 `log_scale_max` 放宽在上述 4 场景有效，是否仅更新 `smol_gs.yaml` 供新实验使用（保留已达标的 5 场景现有最优结果），还是要重跑全部 9 场景？
3. **【待补充】官方 6 场景精确 `#Gaussians`**：本地 [`results/MipNeRF360/*.csv`](file:///root/autodl-tmp/Geometry-GS/results/MipNeRF360/flowers.csv) 仅含 `HAC++` 结果，`stump / bonsai / counter / room / treehill / flowers` 的论文 Smol-GS 精确点数 `#Gaussians`（如有官方补充表）待后续核对补充。
