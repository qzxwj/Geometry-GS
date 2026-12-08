# Mip-NeRF 360 全场景 `Smol-GS-base` 复现交接总结文档

---

## 1. 任务背景与目标

- **项目仓库**：`/root/autodl-tmp/Geometry-GS`（基于 HAC++ 独立工程复现 **Smol-GS v3**, `arXiv:2512.00850v3`）。
- **已达成阶段目标**：在单场景 [garden_base_handoff_20261206.md](file:///root/autodl-tmp/Geometry-GS/handoff/garden_base_handoff_20261206.md) 的基础上，解决跨场景训练稳定性问题，完成 **Mip-NeRF 360 全 9 场景 `Smol-GS-base`（`35,000` 步）端到端复现与论文 Appendix B.5 Table A15 指标对齐**。
- **后续长期目标**（【待确认信息】具体优先级）：
  - 针对室内/室外体积与 LPIPS 偏移决定是否继续做 Table A15 精对齐；
  - 基于 [smol_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml) 推进 Track A（`smol_small` / `smol_base` / `smol_large`）或 Track B（`lq_4e-3` / `2e-3` / `1e-3` / `1e-4`）多码率 R-D 实验，并与 `standard_3dgs` / `hac_plus` 计算 BD-rate。

---

## 2. 当前进展（【已确认事实】）

**Mip-NeRF 360 全部 `9 / 9` 场景 `Smol-GS-base` 已完成 35,000 步训练及隔离进程 `eval-zip` 评测**，全程零崩溃、零非有限梯度跳过（`skipped_nonfinite_grad_steps = 0`），无后台任务运行。

### 2.1 全 9 场景实测 vs 论文 Table A15（来源：[step7_4_mipnerf360_smol_base_report.md](file:///root/autodl-tmp/Geometry-GS/docs/step7_4_mipnerf360_smol_base_report.md)）

| 场景 | 口径 | $N$ | Ours PSNR (`f32`/`u8`) | Paper PSNR | ΔPSNR | Ours SSIM (`f32`/`u8`) | Paper SSIM | Ours LPIPS (`f32`/`u8`) | Paper LPIPS | Ours Size (MB / MiB) | Paper Size (MB) | ΔSize | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `garden` | `images_4` | 2,040,301 | 27.2943 / 27.2911 | 27.327 | -0.0327 | 0.8471 / 0.8468 | 0.844 | 0.1730 / 0.1724 | 0.157 | 11.3649 / 10.8384 | 11.283 | +0.73% | 42.09 |
| `bicycle` | `images_4` | 2,150,310 | 25.1331 / 25.1310 | 24.881 | +0.2521 | 0.7412 / 0.7409 | 0.720 | 0.3018 / 0.3012 | 0.310 | 12.4197 / 11.8444 | 5.644 | +120.05% | 32.41 |
| `stump` | `images_4` | 2,104,484 | 26.2078 / 26.2053 | 26.658 | -0.4502 | 0.7514 / 0.7511 | 0.767 | 0.3086 / 0.3079 | 0.271 | 12.5303 / 11.9498 | 7.015 | +78.62% | 44.86 |
| `bonsai` | `images_2` | 658,519 | 32.0199 / 32.0102 | 32.971 | -0.9511 | 0.9346 / 0.9338 | 0.945 | 0.2818 / 0.2741 | 0.188 | 3.3990 / 3.2415 | 4.010 | -15.24% | 85.53 |
| `counter` | `images_2` | 544,629 | 28.9651 / 28.9604 | 29.707 | -0.7419 | 0.8994 / 0.8986 | 0.914 | 0.2893 / 0.2841 | 0.191 | 3.2861 / 3.1339 | 4.498 | -26.94% | 87.73 |
| `kitchen` | `images_2` | 629,336 | 30.7919 / 30.7848 | 31.440 | -0.6481 | 0.9156 / 0.9151 | 0.925 | 0.1866 / 0.1835 | 0.133 | 3.3797 / 3.2231 | 4.470 | -24.39% | 64.02 |
| `room` | `images_2` | 497,634 | 31.2222 / 31.2139 | 32.088 | -0.8658 | 0.9087 / 0.9076 | 0.924 | 0.3207 / 0.3129 | 0.206 | 2.5580 / 2.4395 | 2.858 | -10.50% | 96.69 |
| `treehill` | `images_4` | 1,455,714 | 23.0459 / 23.0446 | 23.210 | -0.1641 | 0.6303 / 0.6300 | 0.635 | 0.4338 / 0.4331 | 0.396 | 8.3869 / 7.9984 | 3.782 | +121.76% | 45.55 |
| `flowers` | `images_4` | 1,493,154 | 20.9091 / 20.9084 | 21.519 | -0.6099 | 0.5545 / 0.5543 | 0.587 | 0.4330 / 0.4324 | 0.379 | 8.2113 / 7.8310 | 9.178 | -10.53% | 69.21 |

### 2.2 分组均值对比（`float32` 口径 vs Table A15）

- **Indoor 4 (`images_2`)**：平均 $N = 582,530$，PSNR **`30.7498`** vs `31.551`（**`-0.8017`**），SSIM `0.9146` vs `0.927`（`-0.0124`），LPIPS `0.2696` vs `0.179`（`+0.0901`），Size **`3.1557 MB`** / `3.0095 MiB` vs `3.959 MB`（**`-20.29%`**），平均 `83.49 FPS`。
- **Outdoor 5 (`images_4`)**：平均 $N = 1,848,793$，PSNR **`24.5181`** vs `24.719`（**`-0.2009`**），SSIM `0.7049` vs `0.711`（`-0.0057`），LPIPS `0.3300` vs `0.303`（`+0.0274`），Size **`10.5826 MB`** / `10.0924 MiB` vs `7.380 MB`（**`+43.39%`**），平均 `46.82 FPS`。
- **All 9 均值**：平均 $N = 1,286,009$，PSNR **`27.2877`** vs `27.756`（**`-0.4680`**），SSIM `0.7981` vs `0.807`（`-0.0087`），LPIPS `0.3032` vs `0.248`（`+0.0553`），Size **`7.2818 MB`** / `6.9444 MiB` vs `5.860 MB`（**`+24.27%`**），平均 `63.12 FPS`。

### 2.3 代码、测试、清理与 Git 状态

- **单元测试**：7 个 Smol-GS 相关测试模块（`46` 个用例）在 `da33a88` 改动后全部通过（`Ran 46 tests in 8.162s - OK`）。
- **磁盘清理**：4 个历史失败/中止实验目录（旧 `room` `20261206_150121`、死锁 `kitchen` `20261207_035819`、高剪枝/针状退化 `kitchen` `20261207_074354`、中止 `bicycle` `20261207_050355`）均已删除；`/root/autodl-tmp`（`70G`）当前已用 `44G`，**剩余 `26.97 GiB`**。
- **Git 提交记录（`main` 分支）**：
  - `4618ddc`：锁定 `images_4`/`images_2`、`visible_only` 与基础防护。
  - `da33a88`（已推送到 `origin/main`）：包含各向异性投影、解码尺度下界、批量脚本 [run_mipnerf360_smol_base.py](file:///root/autodl-tmp/Geometry-GS/scripts/run_mipnerf360_smol_base.py)、`.gitignore` 等。
  - `d1a695f`（**仅本地提交，未 `git push`**）：归档全 9 场景报告 [step7_4_mipnerf360_smol_base_report.md](file:///root/autodl-tmp/Geometry-GS/docs/step7_4_mipnerf360_smol_base_report.md)。写本交接文档前工作区干净。

---

## 3. 关键结论与决策

1. **【已确认事实】各向异性针状高斯是 `kitchen` / `bicycle` / `counter` 梯度爆炸的根本原因**：
   - 正常场景（`garden`、`bonsai`、`counter`、`room`）中 `>99.98%` 的高斯其 `_scaling_controller` 轴间跨度 `max(log_s) - min(log_s) <= 6.0` 且解码尺度 `log(scaling)` 跨度也 `<= 6.0`。
   - `kitchen` 在未限制各向异性时于 15k 步积累了 `5,884` 个 `log_s = [+2.7..+3.0, -11.8..-12.0, -11.8..-12.0]`（长短轴比 `3e6 : 1`、投影半径 `14k–51k px`）的针状高斯，单步反向传播产生 `mlp_rotation = 12,005,633`、`scaling_controller = 7,996,634`、`xyz = 1,832,389` 的极端梯度；全局裁剪 `--smol_grad_clip_norm 2.0` 将其余 ~60 万正常高斯的更新量等比例缩放到 `1e-7`，直接导致重建崩塌（`25.79 dB`）。
   - 在同一 `kitchen_15k` 检查点上做对照测试：将 `log_s` 跨度上限压至 `6.0` 后，完全相同视角的梯度立即从 `1.20e7` 降至 `0.133`（`xyz <= 0.30`、`scaling_controller <= 0.28`）。
2. **【已确认决策】当前稳态工程防护配置（全部论文超参保持不变）**：
   - 论文超参锁定不变：$\lambda_o = 3\times10^{-7}$、$\lambda_q = 5\times10^{-4}$、$n_f = 8$、$R = 16$ 及 Table A5 学习率；
   - [smol_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml) 锁定：`smol_opacity_reg_mode: "visible_only"`、`smol_grad_clip_norm: 2.0`、`smol_mlp_grad_clip_norm: 0.0`、`smol_skip_nonfinite_grad: true`、`smol_grad_spike_skip_norm: 0.0`、`smol_log_scale_max: 3.0`、`smol_log_scale_max_aspect: 6.0`；
   - [smol_gaussian_model.py](file:///root/autodl-tmp/Geometry-GS/scene/smol_gaussian_model.py) `project_log_scaling_controller` 每步执行范围 `[min_log, max_log]` 与轴间跨度 `max_log_aspect` 投影；
   - [smol_attribute_decoder.py](file:///root/autodl-tmp/Geometry-GS/scene/smol_attribute_decoder.py) `decode()` 对 `raw_scaling` 限幅 `[-10.0, 10.0]`，并施加解码尺度下界 `min(s_ctrl, max(max_axis / 500.0, 1e-6))`，严格保持 `0 < scaling <= s_ctrl`。
3. **【已确认事实】`eval-zip` 隔离评测 OOM 修复**：
   - [smol_stage_entry.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_stage_entry.py) 在启动隔离 `eval-zip` 子进程前释放父进程的 `trainer` / `model` / `train_cams` / `test_cams` 并执行 `gc.collect(); torch.cuda.empty_cache(); torch.cuda.ipc_collect()`，使 9 个场景均顺利完成隔离评测。
4. **【已确认事实 + 假设】室内/室外呈相反体积偏移**：
   - **已确认事实**：室内 4 场景模型体积一致比论文小 **`20.29%`**（PSNR 低 `0.80 dB`、LPIPS 高 `+0.090`），而室外 `bicycle`（`+120.05%`）、`stump`（`+78.62%`）、`treehill`（`+121.76%`）体积显著大于论文（PSNR 仅差 `-0.20 dB`）。
   - **假设**（未经消融验证）：Stage 3 使用 `visible_only` 近似 Eq. (8) 时，室外 360° 大场景单帧可见比例远低于室内围合场景，导致室外各高斯接收到的 $\mathcal{L}_o$ 累计梯度显著弱于论文全量求和、剪枝偏少；而室内单帧可见率高且 `visible_only` 叠加微调步数/LPIPS 特征差异导致留存点数略少。待补充验证实验。

---

## 4. 已尝试方案与结果

| 阶段 / 方案 | 配置与改动 | 实测结果 | 判定与原因 |
|---|---|---|---|
| **方案 1**：仅加 `--smol_grad_spike_skip_norm 5.0` | Stage 2 之后单组梯度超 `5.0` 时跳过 `optimizer.step()`（无各向异性投影） | `room` 续训恢复至 `31.2222 dB`（1 次 skip）；`bonsai` `32.0199 dB`（1 次 skip）；`counter` `28.9651 dB`（**725 次 skip**）；`kitchen` 死锁（**16,755 次 skip → `20.13 dB`**）；`bicycle` 在 `33,434` 步连续 `10^8–10^9` 跳过卡死 | **部分无效/高风险**：跳过更新使已形成的秩-1 针状高斯永远得不到修正，一旦每帧触发即陷入永久跳过死锁 |
| **方案 2**：`raw_scaling [-15,15]` + `min(s_ctrl,1e-6)` + `--smol_mlp_grad_clip_norm 0.5` + `grad_spike_skip_norm=0.0` | 在 `decode()` 兜底极小尺度，并对 `mlp_*` 组单独做 `0.5` 梯度裁剪 | `kitchen` 无死锁跑通 35k，但 **`PSNR = 25.7936 dB`**（`N=505,281`，`3.0044 MB`），`Stage 1–2` 期间 `15,234` 步触发梯度裁剪，`l1_loss` 在 15k 回升至 `0.0488` | **失败**：① `_scaling_controller` 自身依然演化出 `5,884` 个 `span>12` 的针状高斯；② `mlp_opacity` 正常梯度为 `2.2–3.8`，`0.5` 裁剪扼杀了 MLP 正常学习 |
| **方案 3（最终采用）**：`--smol_log_scale_max_aspect 6.0` + `raw_scaling [-10,10]` + `aniso_floor max_axis/500` + `mlp_grad_clip_norm=0.0` | 在参数空间与解码器双端限制长短轴比（`<= e^6 ≈ 403` / `500:1`），恢复放开 MLP 裁剪 | `kitchen` 20 分钟抽检 `avg_clip_grps=0.000`、`l1=0.0177`，完赛达 **`30.7919 dB`**（`+5.00 dB`）；随后 `bicycle`（`25.1331`）、`stump`（`26.2078`）、`treehill`（`23.0459`）、`flowers`（`20.9091`）全部一次跑通 | **成功**：从源头消除百万级梯度污染，不误伤正常高斯更新 |

---

## 5. 未解决问题与风险

1. **9 个已完成场景的运行版本存在前后异构（【已确认事实】）**：
   - `garden`、`room`、`bonsai`、`counter` 运行于 `log_scale_max_aspect=6.0` 上线之前（其中 `counter` 发生过 `725` 次 `grad_spike_skip`，`room` 为 `30k->35k` 断点续训 + `1` 次 skip）；
   - `kitchen`、`bicycle`、`stump`、`treehill`、`flowers` 运行于最终稳定配置（`da33a88`）。
2. **指标对齐残余偏差（【已确认事实】）**：
   - 室外 `bicycle`（`+120%`）、`stump`（`+79%`）、`treehill`（`+122%`）体积明显高于 Table A15；
   - 室内 4 场景 LPIPS 仍偏高（`0.270` vs `0.179`），PSNR 略低 `0.80 dB`、体积偏小 `20.3%`。
3. **存储预算约束**：
   - 当前 `/root/autodl-tmp` 剩余 `26.97 GiB`。每个 35k 实验目录含 5–6 个里程碑 `.pth` 检查点（室外单目录约 `1.7–2.5 GiB`，室内约 `0.8–1.0 GiB`），若不清理中间检查点（保留 `20k` 和 `35k` 即可支持 Track B），直接跑多码率全场景会再次逼近空间上限。
4. **上游代码未开源**：`AaltoML/Smol-GS` 官方仓库仍为 `"Codes to be released"`，官方代码发布前无官方实现逐行核对基线。
5. **本地提交未推送**：commit `d1a695f` 领先 `origin/main` 1 个提交，且本交接文档尚未提交。

---

## 6. 下一步行动（按优先级）

- **P0：向用户确认后续研究主线与 Git 推送**
  - 先向用户确认：是否推送 `d1a695f`（以及本交接文档）至 `origin/main`，并二选一明确主线（**A 路线：对齐调优** vs **B 路线：RD 曲线与 Baseline 对比**）。
- **P1（若用户选 A 路线 — 缩小与 Table A15 的体积/LPIPS 偏差）**：
  1. 用现有 9 场景 `da33a88` 统一跑通基线重测 `counter`（消除历史 `725` 次 spike skip 影响，验证纯正配置下的室内表现）；
  2. 设计并小规模验证（先选 `bicycle` 与 `kitchen`/`counter`）`visible_only` 的密度补偿（例如按 `N_total / N_vis` 或基于可见频率对 $\mathcal{L}_o$ 做尺度标定，或分块 `mode="full"`）以测试能否把 `bicycle`/`stump`/`treehill` 体积压回 `5–7 MB` 且保留画质；
  3. 排查室内 LPIPS 偏高来源（参考此前 `garden` 结论，LPIPS 差异在 15k 阶段即已出现，需排查 Stage 1–2 的 `grad_threshold`、`max_sampling_scale`、预过滤或抗锯齿/光栅化设置，**待补充诊断**）。
- **P2（若用户选 B 路线 — 推进完整 RD 实验与论文表格）**：
  1. 对 `Mip-NeRF 360`（全场景或代表场景）执行 Track A（`smol_small` $\lambda_o=4\times10^{-7}$、`smol_large` $\lambda_o=1\times10^{-7}$）与 Track B（`lq_4e-3/2e-3/1e-3/1e-4` —— **可直接复用现有各场景 `checkpoints/stage_ckpt_step20000.pth` 从 20k 分叉，每个码点节省前 20k 步耗时**）；
  2. 运行 `standard_3dgs` 与 `hac_plus` baseline（通过 [rd_experiment_manager.py](file:///root/autodl-tmp/Geometry-GS/utils/rd_experiment_manager.py)），汇总生成 RD 曲线与 BD-rate 对比表。

---

## 7. 重要上下文

### 7.1 关键文件与路径
- 协议与配置：[configs/rd_protocol/methods/smol_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml)、[docs/step7_2_rd_experiment_protocol.md](file:///root/autodl-tmp/Geometry-GS/docs/step7_2_rd_experiment_protocol.md)
- 核心模型与解码器：[scene/smol_gaussian_model.py](file:///root/autodl-tmp/Geometry-GS/scene/smol_gaussian_model.py)、[scene/smol_attribute_decoder.py](file:///root/autodl-tmp/Geometry-GS/scene/smol_attribute_decoder.py)
- 训练调度与入口：[utils/smol_scheduler.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_scheduler.py)、[utils/smol_stage_entry.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_stage_entry.py)、[train.py](file:///root/autodl-tmp/Geometry-GS/train.py)
- 实验管理与批跑汇总：[utils/rd_experiment_manager.py](file:///root/autodl-tmp/Geometry-GS/utils/rd_experiment_manager.py)、[scripts/run_mipnerf360_smol_base.py](file:///root/autodl-tmp/Geometry-GS/scripts/run_mipnerf360_smol_base.py)
- 全 9 场景最终交付报告：[docs/step7_4_mipnerf360_smol_base_report.md](file:///root/autodl-tmp/Geometry-GS/docs/step7_4_mipnerf360_smol_base_report.md)、[experiments/mipnerf360_smol_base_comparison.json](file:///root/autodl-tmp/Geometry-GS/experiments/mipnerf360_smol_base_comparison.json)

### 7.2 已完成 9 场景实验目录（**切勿误删**）
- `garden` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261206_131615_smol_gs_mipnerf360_garden_smol_base_s0_32f3c879`
- `bicycle` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_104947_smol_gs_mipnerf360_bicycle_smol_base_s0_97173eee`
- `stump` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_122742_smol_gs_mipnerf360_stump_smol_base_s0_2ecd8338`
- `bonsai` (`images_2`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_020520_smol_gs_mipnerf360_bonsai_smol_base_s0_473906f8`
- `counter` (`images_2`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_030301_smol_gs_mipnerf360_counter_smol_base_s0_1b70eb44`
- `kitchen` (`images_2`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_094251_smol_gs_mipnerf360_kitchen_smol_base_s0_fe1d407b`
- `room` (`images_2`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_015210_smol_gs_mipnerf360_room_smol_base_s0_cc5d78ca`
- `treehill` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_134915_smol_gs_mipnerf360_treehill_smol_base_s0_f3567375`
- `flowers` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_150510_smol_gs_mipnerf360_flowers_smol_base_s0_9d7234b5`
- 早期单场景留档目录：`/root/autodl-tmp/Geometry-GS/experiments/garden_base/`（用户明确要求保留）。

### 7.3 常用命令与运行环境约束
- **Python 与 Sandbox**：标准沙箱受限（`fork/exec ... operation not permitted`），运行脚本与测试需使用 **`BypassSandbox: true`** + `/root/miniconda3/bin/python`；环境为 Python `3.10.8`（f-string `{...}` 内禁止出现反斜杠）。
- **7 组单元测试（46 用例）**：
  ```bash
  /root/miniconda3/bin/python -m unittest tests/test_smol_attribute_decoder.py tests/test_smol_quantization_and_nll.py tests/test_rd_experiment_manager.py tests/test_smol_opacity_regularization.py tests/test_smol_stage_scheduler.py tests/test_smol_stage_entry.py tests/test_smol_rd_readiness.py -v
  ```
- **单场景运行 / 批跑续跑 / 仅刷新报告**：
  ```bash
  /root/miniconda3/bin/python -u -m utils.rd_experiment_manager run --method smol_gs --dataset mipnerf360 --scene <scene> --rate-point smol_base
  /root/miniconda3/bin/python -u /root/autodl-tmp/Geometry-GS/scripts/run_mipnerf360_smol_base.py
  /root/miniconda3/bin/python -u /root/autodl-tmp/Geometry-GS/scripts/run_mipnerf360_smol_base.py --report-only
  ```
- **Git 作者信息**：容器无全局 git user 配置，提交时使用 `git -c user.name="jackie" -c user.email="1421259581@qq.com"`（`experiments/` 已写入 `.gitignore`）。
- **操作约束**：删除任何实验目录、`git push`、或更改论文固定超参前必须经用户明确确认；长任务使用 `NotificationTimeoutSeconds` 等后台通知唤醒，不写 `sleep` 轮询。

---

## 8. 需要用户确认的事项

1. **Git 提交与推送**：是否将本交接文档也提交到本地 `main`，并执行 `git push` 将 `d1a695f` 推至 `origin/main`？
2. **下一阶段任务优先级**：
   - 选项 A：优先做 Table A15 精对齐优化（`visible_only` 室外体积压缩与室内 LPIPS/PSNR 排查）；
   - 选项 B：接受当前全 9 场景 `smol_base` 基线（均值 `-0.47 dB`），直接推进 Track A/B 多码率 RD 曲线与 `standard_3dgs` / `hac_plus` 对比实验。
3. **版本一致性重跑**：是否需要用当前 `da33a88` 统一配置重跑历史跑在旧版上的 `counter`（曾有 725 次 spike skip）以及 `room` / `bonsai`？
4. **中间检查点清理策略**：后续做大规模多码率实验前，是否允许删除已完成场景目录中除 `step20000`（Track B 分叉起点）和 `step35000` 之外的中间 `.pth` 文件以释放磁盘空间？
