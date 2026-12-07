# Smol-GS 论文复现项目交接总结文档

---

## 1. 任务背景与目标

- **项目仓库**：`/root/autodl-tmp/Geometry-GS`（基于 HAC++ 复现 **Smol-GS v3**, `arXiv:2512.00850v3`）。
- **本阶段目标**：暂不开展多场景与完整 RD 曲线扫描，先完成 **单场景单工作点端到端复现与论文指标对齐**：
  - 数据集：`Mip-NeRF 360 / garden`（`/root/autodl-tmp/Geometry-GS/data/mipnerf360/garden`）
  - 变体与步数：`Smol-GS-base`，`35,000` iterations（五阶段：`0-500` Warm-up、`500-15k` Densification、`15k-20k` Compaction、`20k-30k` Feature Compression、`30k-35k` Coordinate Compression）
  - 论文 Table A15 参考目标：`PSNR = 27.327 dB`、`SSIM = 0.844`、`LPIPS = 0.157`、`Size = 11.283 MB`。
- **最终愿景**：确认单场景端到端训练、真实 `.zip` 压缩与独立解码完全可靠后，再推进多场景与完整 RD 曲线 / BD-rate 实验。

---

## 2. 当前进展（【已确认事实】）

**单场景 `garden` (`Smol-GS-base`, 35k) 的 Phase 1–6 已全部完成，判定为「工程层面单场景初步复现成功」**，无任何后台任务运行。

- **Phase 1（配置审计）**：已完成 [01_config_audit.md](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/01_config_audit.md)（0 个 P0 阻塞项，记录 8 个 P1 工程假设与 3 个 P2 差异，确认 `161` 训练 / `24` 测试 `llffhold=8` 零泄漏划分，分辨率按仓库锁定协议 `--images images -r -1` 缩放至 `1600×1036`，初始 SfM 点 `138,766`）。
- **Phase 2（短程 Smoke Test）**：已完成 [smoke_test_report.json](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/smoke_test/smoke_test_report.json)（80 步缩短五阶段，全部 7 模块梯度正常，`.zip` 编解码往返误差 `0.0`，`PASS`）。
- **Phase 3–4（正式 35k 训练 + 真实 `.zip` 编解码）**：已完成 [run_safe_vis_35k_20261206_172230](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230)：
  - 全部 5 个阶段里程碑 Checkpoint 已保存：`stage_ckpt_step{500,15000,20000,30000,35000}.pth`。
  - 全程零崩溃、零非有限梯度跳过（`skipped_nonfinite_grad_steps = 0`）、训练峰值显存 `14,339.5 MB`（`14.34 GB`）。
  - 独立子进程解码 [smol_garden_base_35k_float16.zip](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/bitstreams/smol_garden_base_35k_float16.zip)（`ZIP_DEFLATED, level=6`）往返误差严格为 **`0.0`**，结果如下：
    - `N`: `138,766` (500) → `3,510,048` (15k) → `2,058,877` (20k, `-41.3%`) → `2,058,877` (30k) → **`2,053,867`** (35k, 去重 `5,010` 点)
    - **独立解码 FP16 `.zip` (`float32` / `png_uint8`)**：
      - `PSNR`：**`27.1950 dB`** / `27.1918 dB`（论文 `27.327 dB`，差 **`-0.1320 dB`**）
      - `SSIM`：**`0.8356`** / `0.8353`（论文 `0.844`，差 **`-0.0084`**）
      - `LPIPS (VGG)`：**`0.1937`** / `0.1929`（论文 `0.157`，差 **`+0.0367`**）
      - 真实 `.zip` 体积：**`11,776,090 B`** = **`11.776090 MB`**（`+4.37%`） / **`11.230555 MiB`**（`-0.46%`）
    - 编码前 35k 未量化连续模型：`PSNR = 27.3885 dB`、`SSIM = 0.8420`、`LPIPS = 0.1873`；编码前 35k 硬量化 (`eval_hard`)：`PSNR = 27.1947 dB`、`SSIM = 0.8356`、`LPIPS = 0.1938`。
    - 独立解码性能：`encode = 19.70s`、`decode = 33.06s`、`render = 39.60 FPS`、解码峰值显存 `1.59 GB`。
- **Phase 5–6（全部 10 项交付物）**：均已生成并验收完毕，见 §7。

---

## 3. 关键结论与决策

1. **【已确认事实】Stage 3 崩溃的完整双层根因**：
   - **问题 A（原版 `mode="full"` 梯度失衡）**：在 Garden `N = 3,510,048` 下，全量求和 $\mathcal{L}_o = \sum_{i=1}^N |\mathrm{MLP}_o(\mathbf{f}_i^*)|$ 使约 60%（~200 万）视锥外无光度梯度的点对共享 `mlp_opacity` 和 `mlp_oct` 产生同向累加惩罚，梯度范数分别高达 `recon_loss` 的 **`65.74×`** 与 **`78.99×`**（而逐点 `_feature` 仅 `0.25×`），75 步内引发全局透明度塌缩（`0.252 -> 0.034`）、尺度膨胀 `11.7×`、Tile 交集数暴涨 `11,600×` 至 OOM。
   - **问题 B（协方差尺度梯度尖峰导致 `exp_avg_sq NaN/Inf`）**：原默认 `log_scale_max = 5.0`（`exp(5) = 148.4`，为 Garden 场景半径 `4.92` 的 30 倍），Stage 3 拉伸尺度补偿光度时，极易使巨型/极扁退化高斯触发光栅化反向求逆矩阵 `10^6–10^19` 梯度尖峰。对比 `stage_ckpt_step15000.pth` 与方案 B `stage_ckpt_step16000.pth` 实证显示：**`mlp_scaling` 的 Adam `exp_avg_sq` 在 1,000 步内暴涨 `7.4×10¹¹×`（`2.11e-3 -> 1.56e9`）**，`scaling_controller` 暴涨 `3.5×10¹²×`（`3.26e-7 -> 1.15e6`），最终溢出 `Inf/NaN` 并在剪枝校验时触发 `AssertionError: Optimizer state 'exp_avg_sq' contains NaN or Inf.`。
2. **【已确认决策】当前采用且已跑通 35k 的工程配置（全部为显式 opt-in 参数，不改默认行为和论文超参数）**：
   - 保持 $\lambda_o=3\times10^{-7}, \lambda_q=5\times10^{-4}, n_f=8, R=16$ 及 Table A5 全部学习率完全不变；
   - 正式 35k 运行启用：`--smol_opacity_reg_mode visible_only --smol_grad_clip_norm 2.0 --smol_skip_nonfinite_grad --smol_log_scale_max 3.0`。
   - **注意**：`visible_only` 属于对论文 Eq. (8) 全量求和的工程近似（已在报告中显式标注）。
3. **【已确认事实】LPIPS `+0.0367` 差距并非压缩模块造成**：
   - 早在未压缩的 `step 15,000` 时 `LPIPS (VGG)` 已为 `0.1881`，且 `35k` 未量化连续模型 PSNR（`27.3885 dB`）已反超论文终值而 `LPIPS (VGG)` 仍为 `0.1873`（量化仅增加 `+0.0065`）。

---

## 4. 已尝试方案与结果

| 实验目录 / 诊断 | 配置要点 | 结果 | 结论与原因 |
|---|---|---|---|
| [run_20261206_132145](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_20261206_132145) | 默认 `mode="full"`, `log_scale_max=5.0` | **失败**：`0->15k` 达 `27.2544 dB`（`N=3.51M`），**`15,150` 步 OOM**（`Tried to allocate 29.71 GiB`）；开启 `use_checkpoint` 重放于 `15,100` 步报 `exp_avg_sq NaN/Inf` | 共享 `mlp_opacity` 受 `65.74×` 惩罚瞬间塌缩 + 尺度爆炸 |
| [option_a/b 300 步诊断](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/diagnostics/stage3_ab_300step/option_a.json) | 方案 A（`full` + 冻结 `mlp_opacity/oct`）vs 方案 B（`visible_only`） | 均通过 300 步（`peak=14.34 GB`）；A 仅剪枝 `1,595` 点（`26.55 dB`），B 剪枝 `206,094` 点（`26.48 dB`） | 验证两者均可避开 15,150 步立即 OOM |
| [run_option_a_20261206_142730](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_option_a_20261206_142730) | `--smol_opacity_reg_detach_shared_mlps`（无梯度裁剪） | **失败**：1,100 步仅剪枝 `2,674` 点（`0.076%`），**`16,199` 步报 `exp_avg_sq NaN/Inf`** | ① `mlp_opacity` 自我抵消导致几乎不剪枝；② 无尺度/梯度防护在 `15,987` 步触发尖峰 |
| [probe_report.json](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/diagnostics/step15985_collapse_probe/probe_report.json) | 方案 A `15000->16200` 只读探针 | 排除了 `L_o->_xyz` 与 `dynamic AABB` 跳变；定位无衰减 MLP（`mlp_oct/scaling/rotation`）单步跳变 `0.02–0.03` | 再次确认方案 A 1,200 步仅剪枝 `0.077%` 无实用紧凑化能力 |
| [run_option_b_20261206_150715](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_option_b_20261206_150715) | `--smol_opacity_reg_mode visible_only`（无梯度裁剪、`log_scale_max=5.0`） | **失败**：有效剪枝至 `2.37M`，但 **`16,999` 步报 `exp_avg_sq NaN/Inf`** | 对比 `step 15k` 与 `16k` 检查点直接捕获 `mlp_scaling exp_avg_sq = 1.56e9` 根因 |
| **[run_safe_vis_35k_20261206_172230](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230)** | **`visible_only` + `grad_clip_norm=2.0` + `skip_nonfinite_grad` + `log_scale_max=3.0`** | **成功**：完整跑通 `35,000` 步，`27.1950 dB / 0.8356 / 0.1937 / 11.776 MB`，零跳过、零往返误差 | 有效阻断协方差尖峰并完成全部 Phase 4–6 |

---

## 5. 未解决问题与风险

- **【待确认信息】LPIPS 评测 backbone 与数据集分辨率口径**：
  - 当前使用 `LPIPS(net="vgg")` 且分辨率 `1600×1036`（`--images images -r -1`）。
  - **【假设】** 若论文在 Garden 上采用 `LPIPS(net="alex")` 或 Mip-NeRF 360 户外标准 `images_4`（`1297×840`），实测 LPIPS 可能与论文 `0.157` 显著更接近（尚未做对照验证）。
- **【待确认信息】原版 `mode="full"` 在加上新数值防护后的表现**：
  - 尚未测试“保留论文全量 `mode="full"` + `grad_clip_norm=2.0` + `log_scale_max=3.0` + `skip_nonfinite_grad`”能否稳定通过 Stage 3（之前推测 65× `mlp_opacity` 梯度仍可能导致全局透明，待实测确认）。
- **【已确认差异 / 潜在风险】其他 P1 工程假设**：
  - `hash.smolhash`（`0.220 MB`）+ FP16 MLPs（`0.226 MB`）合计 `0.446 MB`，而论文 Table A1 中 `Others` 仅汇报 `0.013 MB`；几乎解释了全部 `+0.493 MB` 体积差。
  - `smol_scale_xyz_lr_by_extent = False`（未按 `spatial_lr_scale = 4.923` 缩放 `_xyz` 学习率），可能在超大场景上偏慢或偏密。
  - 在多场景扩展时，不同场景半径差异大，`log_scale_max = 3.0` 宜改为与 `scene_radius` 挂钩（如 `log(4 * scene_radius)`）而非写死常数。
- **【环境踩坑提示】**：当前机器标准沙箱执行命令会报 `fork/exec ... operation not permitted`，终端命令需使用 `BypassSandbox: true`。
- **【Git 工作区状态】**：本轮新增了 6 个已修改追踪文件（见 §7），**尚未提交 git commit**。

---

## 6. 下一步行动（按优先级）

1. **P0（5 秒只读核验）**：基于已生成的 24 张解码图（`run_safe_vis_35k_20261206_172230/renders/decoded_float16/`）对比 GT，计算 `lpips.LPIPS(net="alex")` 并与 `vgg` (`0.1937`) 对照，立刻查清 `+0.0367` LPIPS 差距是否主要来自评测 backbone。
2. **P1（协议与稳定性定型）**：
   - 若用户需要对齐论文原版 `mode="full"` 或 `images_4`（`1297×840`），可在独立目录各做一次短程对照验证；
   - 将已验证的数值安全防护（`grad_clip_norm`、`skip_nonfinite_grad`、按场景半径自适应的 `log_scale_max`）整理成清晰的实验配置规范并视用户意愿提交 git commit。
3. **P2（横向扩展）**：确认上述协议与默认稳定配置后，再推进多场景（Mip-NeRF 360 其余场景 / Tanks & Temples / Deep Blending）及多工作点（`small / base / large`）RD 曲线与 BD-rate 实验。

---

## 7. 重要上下文

### 7.1 关键环境与仓库状态
- **Git**：分支 `main`，基准 commit `0787c0864b45441ebd620ae892dbc89c2ac50419`。
- **Python / GPU**：`/root/miniconda3/bin/python`（Python `3.10.8`），PyTorch `2.1.2+cu118`，CUDA `11.8`，RTX 4090 D（`49140 MiB`）。
- **本轮修改的源码文件（全部 opt-in，回归单测 `28/28` 全过）**：
  - [train.py](file:///root/autodl-tmp/Geometry-GS/train.py)：新增 `--smol_eval_interval`、`--smol_opacity_reg_mode`、`--smol_opacity_reg_detach_shared_mlps`、`--smol_grad_clip_norm`、`--smol_skip_nonfinite_grad`、`--smol_log_scale_max`。
  - [utils/smol_adc.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_adc.py)：`SmolOpacityRegularizationConfig` 新增 `detach_shared_mlps: bool = False`。
  - [utils/smol_scheduler.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_scheduler.py)：新增每步耗时/显存日志、detach 共享 MLP 分支、按参数组梯度裁剪与非有限梯度跳过保护。
  - [utils/smol_stage_entry.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_stage_entry.py)：接入上述参数、保留 RNG 的周期 `test_psnr` 评估、支持显式 `--smol_log_scale_max` 断点覆盖。
  - [tests/test_smol_opacity_regularization.py](file:///root/autodl-tmp/Geometry-GS/tests/test_smol_opacity_regularization.py)、[tests/test_smol_stage_scheduler.py](file:///root/autodl-tmp/Geometry-GS/tests/test_smol_stage_scheduler.py)：新增对应单元测试。

### 7.2 全部 10 项核心交付物路径
1. [01_config_audit.md](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/01_config_audit.md)
2. [resolved_config.json](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/config/resolved_config.json)
3. [commands.sh](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/config/commands.sh)
4. [training_log.csv](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/logs/training_log.csv)
5. [stage_metrics.csv](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/metrics/stage_metrics.csv)
6. [final_metrics.json](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/metrics/final_metrics.json)
7. [per_view_metrics.csv](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/metrics/per_view_metrics.csv)
8. [compression_breakdown.csv](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/metrics/compression_breakdown.csv)
9. [paper_comparison.md](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/reports/paper_comparison.md)
10. [reproduction_report.md](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/run_safe_vis_35k_20261206_172230/reports/reproduction_report.md)

### 7.3 可复现主命令（已固化于 `commands.sh`）
- **评估与打包脚本**：[eval_and_package.py](file:///root/autodl-tmp/Geometry-GS/experiments/garden_base/eval_and_package.py)
- **回归测试命令**：
  ```bash
  /root/miniconda3/bin/python -m unittest tests/test_smol_opacity_regularization.py tests/test_smol_stage_scheduler.py tests/test_smol_stage_entry.py tests/test_smol_rd_readiness.py -v
  ```

### 7.4 用户核心约束（必须继续遵守）
- 唯一目标论文版本：**Smol-GS v3**；禁止修改论文核心算法刷指标、禁止自动超参数搜索、禁止用测试集反复挑参。
- 严格区分**论文规定 / 当前源码实现 / 工程假设**；任何影响算法行为的改动须先说明依据与影响。
- **严禁覆盖已有实验目录与 Checkpoint**（尤其是 `run_20261206_132145/`、`run_safe_vis_35k_20261206_172230/`）；遇到严重错误须停机报告而非关闭模块掩盖。

---

## 8. 需要用户确认的事项

1. **LPIPS 核验与分辨率口径**：是否先对现有 24 张解码渲染图补测 `LPIPS(net="alex")`（5 秒只读），以及后续多场景实验是继续沿用仓库默认 `--images images -r -1`（`1600×1036`）还是切到 Mip-NeRF 360 户外标准 `images_4`（`1297×840`）？
2. **是否补测“原版 `mode="full"` + 新数值防护”**：以确认最终多场景流水线是统一使用 `visible_only`，还是进一步尝试修复 `mode="full"`？
3. **代码提交与下一阶段范围**：是否将本轮通过 28 项单测的日志与数值安全防护改动提交为一个 git commit，以及下一步目标是否为“多场景 `base` 对齐”或“Garden 多工作点 RD 曲线”？
