# Geometry-GS 研发交接总结：无 Hash 轻量化快速底座（`v3` Core-3 定型）与 `L0 → L1` 显式几何上下文接入准备

- **日期**：2026-12-17
- **仓库路径与分支**：`/root/autodl-tmp/Geometry-GS`，当前检出分支 `dev/l0-l1-explicit-geom-context`（已 merge 新底座 `main` @ `b512fb3` / `tag: v2.0-geometry-gs`；旧底座保留于 `tag: v1.0-geometry-gs` @ `7ec069e`）
- **上份交接文档（`L0/L1` 分层与检索前置调研）**：[l0_l1_explicit_geom_context_handoff_20261216.md](file:///root/autodl-tmp/Geometry-GS/handoff/l0_l1_explicit_geom_context_handoff_20261216.md)
- **工作区代码状态**：`v3` 新底座已作为 **`main` / `tag: v2.0-geometry-gs`（`b512fb3`）** 提交并推送至 GitHub，且已 merge 到 `dev/l0-l1-explicit-geom-context` 并推送；工作区干净，13 项核心单测全部通过
- **硬件与磁盘状态**：RTX 4090 D 48GB 空闲（`1 MiB / 49140 MiB`, `0%`）；`/root/autodl-tmp` 剩余 **`12G`**（`39G / 50G`, `78%` 已用）

> **事实分级约定**：本文严格区分 **`[已确认事实]`**（有代码/日志/实测 JSON 佐证）、**`[假设]`**（推论或待实验验证）与 **`[待确认信息]`**（需下一对话与用户对齐）；信息不足处标注 **待补充**。

---

## 1. 任务背景与目标

- **总目标 `[已确认事实]`**：在 `Geometry-GS` 上构建**彻底无 `Binary Hash Grid`** 的显式几何 `L0 → L1` 层次上下文熵编码框架（复用上份交接锁定的 `T0=12, tmin=2, medoid` + 双平移 Morton `W=32×2` Top-8），使无 Hash 架构在码率、重建质量、训练速度与显存上全面超越原 `Geometry-GS v1.0 (geometry_base)`。
- **本会话解决的前置子目标 `[已确认事实]`**：
  1. 实测彻底移除 `Binary Hash Grid + MLP_h + 2-GMM`、退化为 **No-Hash Global 1-GMM**（三流各 1 个全局可学习标量步长，共 31 个标量参数 / `107 B`）的真实码率与重建底线。
  2. 解决原 `Smol-GS` 底座 `0–20k` 训练过慢（`30–42 min`）与显存峰值过高（`12–16 GiB alloc`、`30–40 GiB reserved`）的瓶颈，迁移 3DGS `clone+split`、Stage 2 定期温和 CUDA $D_{L1}$ 剪枝与稀疏 `depth_var`，并将其直接定型为当前分支**唯一默认实现（不保留旧开关）**。
  3. 精细诊断并迭代 `v1 → v2 → v3`，使新无 Hash 快速底座在保持低峰值点数与低显存的前提下，Core-3（`room / kitchen / bicycle`）重建指标（PSNR / SSIM / Inria LPIPS）达到并反超原 `geometry_base` 水准，产出干净的 `20k` checkpoints 供下一阶段 `L0 → L1` 上下文熵建模直接 `20k → 35k` 快速续训。

---

## 2. 当前进展 `[已确认事实]`

1. **已完成底座重构（已设为分支唯一默认实现，无历史开关）**：
   - **熵模型无 Hash 化**：移除 `Binary Hash Grid + MLP_h`，改为 `SmolGlobalEntropyParams`（1-GMM，31 个 fp16 标量参数，`SMOLGE01` 自包含序列化 `107 B`，`hash_bytes = b""`，三流 CUDA 算术编解码与整包 100% bit-exact）。
   - **ADC 与训练效率重构**：
     - `smol_append` → 3DGS 风格 **`clone + split`**（`percent_dense=0.01`, `split_num_children=2`, `split_scale_factor=1.6`, 分裂后删除父点，ADC 后显式 `torch.cuda.empty_cache()`）；
     - 去掉会误杀墙面/背景大高斯的 `big_world_scale_ratio` 硬剪枝；
     - **`max_sampling_scale` 从 `2.0 * radius` 收紧为 `0.25 * radius`**（根治背景大点分裂甩出百米飞点撑爆 16-bit AABB）；
     - 新增 **Stage 2 定期温和 CUDA $D_{L1}$ 剪枝**（替代 3DGS `reset_opacity()`）：默认 `start=2000, interval=1500, stop=12500`（8 轮，留 2500 步抛光至 15k）、`threshold=2e-8`、`max_round_prune_frac=0.35`、剪后 `empty_cache()`；
     - `depth_var` 默认稀疏化 **`interval=4`**（按 `(completed_step - start_step) % 4 == 0` 对齐 `log_interval=50`），`lambda=0.002`；
     - `skip_nonfinite_grad` 合并为单次 GPU 归约同步，Stage 1–5 统一稀疏日志采样（`log_interval=50`），新增 `gpu_memory_reserved_mb` 与 `peak_gpu_memory_reserved_mb` 追踪。
2. **已完成 4 轮受控实验（Round 1 / v1 / v2 / v3）与 `v3` Core-3 全场景定型**：
   - 用户已明确**接受当前 `v3` 配置**，且 `room`、`kitchen`、`bicycle` 全部完成 `0 → 35k` 训练与无 zip 硬量化评估。
   - 三场景 `v3` 的 **`stage_ckpt_step20000.pth`** 与 **`stage_ckpt_step35000.pth`** 均已保存就绪（中间 500/15k/30k ckpt 已自动清理省磁盘）。
3. **当前所处节点**：
   - `v3` 新底座 Core-3 验收完成，已作为 **`v2.0-geometry-gs`（`main` @ `b512fb3`）** 推送至 GitHub，并已合入 `dev/l0-l1-explicit-geom-context`；
   - **准备正式切入核心主线**：基于 `v3` `20k` checkpoints 在 `dev/l0-l1-explicit-geom-context` 上设计并实现无 Hash 的 **`L0 → L1` 显式几何层次上下文熵模型**。

---

## 3. 关键结论与决策

### 3.1 `[已确认事实]`（均有实验 JSON 与逐视角/checkpoint 诊断支撑）

1. **去掉 `Hash Grid + MLP_h + 2-GMM` 的真实底线（Round 1，复用原 `geometry_base` 20k ckpt 续训 `20k → 35k`）**：
   - Core-3 均值：PSNR `29.461 → 29.423`（`-0.038 dB`），SSIM `0.8551 → 0.8551`（持平），码率 `100.18 → 103.33 bps`（`+3.15 bps`），体积 `3.466 → 3.597 MB`（`+3.8%`）。
   - 账本拆解：白省 `hash + mlp_h` 共 `300.1 KB`（均值 `-9.57 bps`），三流属性净增 `+12.72 bps`（`feature +6.16`, `scaling +4.18`, `rotation +2.38`）。
   - **全局标量步长的关键瓶颈**：`scaling` 步长在三场景全部顶到上限 `0.0800`，而 `rotation` 步长全部塌缩到 **`0.0109–0.0209`**（为了保护少数强各向异性高斯，全局标量被迫压极细，造成大量各向同性点浪费码率——这正是下一步 `L0 → L1` 条件熵模型与局部自适应步长的高价值突破口）。
2. **`v3` 新底座全面达标并反超 `geometry_base`**：
   - 即使尚无任何上下文（仅 Global 1-GMM），`v3` 在 Core-3 上达到 **`PSNR 29.548` (`+0.087`)、`SSIM 0.8612` (`+0.0061`)、`Inria LPIPS 0.2212` (`-0.0090`)、`FPS 170.2` (`+23.8%`)**，三场景**逐一反超**原 `Hash+2-GMM` 的 `geometry_base`。
   - 效率大幅改善：峰值点数 `2.79M → 1.77M`（**`-36.6%`**），峰值分配显存 `14.27 → 9.91 GiB`（**`-30.6%`**，reserved `18.19 GiB`），总训练时间 `61.3 → 40.4 min`（**`-34.1%`**；`20k → 35k` 仅 `15.8 min`）。
   - 每点码率 `101.83 bps` 甚至比同熵模型的 `r1` (`103.33 bps`) 更低 `-1.50 bps`，仅比 `Hash+2-GMM` (`100.18 bps`) 高 `+1.65 bps`；因 `stage3_d1_threshold = 6.5e-8` 略宽，最终点数 `314.3k` 比 `base 276.7k` 多 `+13.6%`（`4.032 MB` vs `3.466 MB`），用户已确认接受该工作点。
3. **三条已证实的几何/训练机制教训（严禁踩回坑里）**：
   - **教训 A（已证伪 `big_world_scale_ratio = 0.1`）**：硬删世界尺度大高斯会摧毁室内大墙面与室外天空/远树，使碎片化小高斯单点 $D_{L1}$ 被稀释，在 Stage 3 被成片误删（`v1` `room` 跌 `-0.31 dB`，`DSCF4955` 掉 `-2.92 dB`）。
   - **教训 B（已验证 `max_sampling_scale = 0.25 * radius` 的决定性作用）**：原 `2.0 * radius`（`10–13m`）会导致背景大高斯在 `split` 时把子点随机甩到 `r = 128–133m`，把 `room` 16-bit AABB 撑爆 `4.5×`（`[142.6, 81.6, 114.6]`），使量化冲击暴增 8 倍（`-0.005 → -0.040 dB`）并造成 `geometry bps` 虚低。收紧至 `0.25 * radius` 后，三场景 AABB 全部恢复紧凑（`kitchen` 与 `bicycle` 甚至比 `base` 更紧），还顺带将 `room` 15k PSNR 抬高 `+0.22 dB`。
   - **教训 C（已证伪 `depth_var` 稀疏步直接加倍 `lambda = 0.004`）**：`interval=4` 时若把 `lambda` 翻倍到 `0.004`，激活步 `weighted_depth_var_loss` 飙到 `base` 的 `2.2–2.8×`，在 `bicycle` 上产生脉冲过压，把 16-bit 体素碰撞拉高 3 倍（`284 → 927`）、压低 SSIM（`0.7308 → 0.7278`）并导致 `30k→35k` 崩跌 `-0.095 dB`。回调 `lambda = 0.002` 后彻底恢复。

### 3.2 `[假设]`（下一阶段 `L0 → L1` 上下文开发的核心预期）
- 在 `v3` 当前 `101.83 bps`（三流属性占 `79.11 bps`：`f=40.76, s=17.81, r=20.54`）上接入无 Hash 的 **`L0 → L1` 显式几何层次上下文 + 局部自适应量化步长**，预计可在**不引入 221 KB Hash 表、网络头权重控制在 `10–25 KB`（`< 0.8 bps`）**的前提下，把三流属性码率压低 **`10–18 bps`**（总码率降到 **`~84–91 bps`**），在 `PSNR / SSIM / LPIPS / Size(MB) / FPS / 训练耗时` 全维度碾压 `geometry_base`。

---

## 4. 已尝试方案与结果 `[已确认事实]`

### 4.1 历次实验核心对比表（Core-3 均值与逐场景）

| 方案 | 关键配置 | 场景 | PSNR ↑ | SSIM ↑ | Inria LPIPS ↓ | FPS ↑ | Final N | Size (MB) | bps (g/f/s/r/hm) | Peak N | VRAM alloc (resv) | 总耗时 (0-20k/20-35k) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`geometry_base`** | Hash+MLP_h+2-GMM, `smol_append`, `d1=9e-8` | `room` | 31.919 | 0.9128 | 0.2456 | 140.2 | 177,283 | 2.235 | 100.86 (23.3/28.1/13.8/17.7/13.6) | 1.52M | 11.76 G | 65.5m (36.2/29.4) |
| | | `kitchen` | 31.361 | 0.9195 | 0.1483 | 109.1 | 269,204 | 3.325 | 98.81 (17.5/37.5/13.8/18.1/8.9) | 2.00M | 15.01 G | 69.4m (41.9/27.5) |
| | | `bicycle` | 25.103 | 0.7329 | 0.2966 | 163.2 | 383,633 | 4.838 | 100.88 (19.5/37.1/14.9/21.1/6.3) | 4.86M | 16.03 G | 49.0m (30.0/19.0) |
| | | **Core-3 均值** | **29.461** | **0.8551** | **0.2302** | **137.5** | **276,707** | **3.466** | **100.18** | **2.79M** | **14.27 G** | **61.3m (36.0/25.3)** |
| **`r1` (No-Hash)** | 复原 20k ckpt + Global 1-GMM (`20k→35k`) | **Core-3 均值** | 29.423 | 0.8551 | 0.2304 | 137.8 | 276,720 | 3.597 | 103.33 (20.1/40.4/18.3/21.3/0.0) | 2.79M | 14.27 G | 61.1m |
| **`v1`** | `clone+split` + `big_scale=0.1` + S2 4轮(`3e-8`) + `dv(int=4,0.002)` + `d1=9e-8` | **Core-3 均值** | 29.328 | 0.8544 | 0.2326 | 194.3 | 270,582 | 3.522 | 103.66 | 2.18M | 10.74 (22.44) G | 38.7m (23.3/15.2) |
| **`v2`** | 去 `big_scale` + S2 8轮(`2e-8`) + `dv(int=4,0.004)` + `d1=9e-8` + `ms=2R` | `room` | 31.757 | 0.9120 | 0.2487 | 241.4 | 155,455 | 1.919 | 98.75 (19.1/36.9/17.3/20.3/0.0) | 0.77M | 9.06 (12.58) G | 37.3m (21.5/15.5) |
| | *(仅跑 room+bicycle)* | `bicycle` | 25.009 | 0.7278 | 0.3030 | 182.5 | 361,916 | 4.784 | 105.74 (18.9/44.2/18.6/21.9/0.0) | 3.46M | 11.18 (20.58) G | 31.7m (20.7/10.7) |
| **`v3` (当前定型)** | 去 `big_scale` + **`ms=0.25R`** + S2 8轮(`2e-8`) + **`dv(int=4,0.002)`** + **`d1=6.5e-8`** | `room` | **31.933** | **0.9158** | **0.2404** | **223.3** | 185,891 | 2.326 | **100.10** (21.9/36.5/17.3/20.1/0.0) | **0.76M** | **9.05 (11.98) G** | **40.4m** (23.3/16.8) |
| | | `kitchen` | **31.512** | **0.9222** | **0.1425** | **124.9** | 316,446 | 3.931 | 99.37 (17.6/41.9/17.6/19.8/0.0) | **1.04M** | **9.52 (22.16) G** | **47.4m** (28.5/18.5) |
| | | `bicycle` | **25.201** | **0.7457** | **0.2805** | 162.3 | 440,590 | 5.839 | 106.01 (20.0/43.9/18.6/21.8/0.0) | **3.50M** | **11.17 (20.42) G** | **33.4m** (21.2/12.0) |
| | | **Core-3 均值** | **29.548** | **0.8612** | **0.2212** | **170.2** | **314,309** | **4.032** | **101.83** (19.9/40.8/17.8/20.5/0.0) | **1.77M** | **9.91 (18.19) G** | **40.4m (24.4/15.8)** |

### 4.2 有效性总结
- **有效**：`3dgs_clone_split` + `empty_cache`、Stage 2 8 轮 `D_L1 (2000:1500:12500 @ 2e-8)`、`max_sampling_scale=0.25*radius`、`depth_var(interval=4, lambda=0.002)`、批处理非有限梯度检查、稀疏日志采样、`stage3_d1_threshold=6.5e-8`。
- **无效/有害**：`big_world_scale_ratio=0.1` 硬剪枝；`max_sampling_scale=2.0*radius`；`depth_var(interval=4, lambda=0.004)` 脉冲翻倍。

---

## 5. 未解决问题与风险

1. **`[未解决 — 下一阶段核心课题]` 无 Hash `L0 → L1` 显式几何上下文模型尚未设计定稿与实现**：
   - 需在 `v3` 35k 硬量化态（或 `20k` 底座）上明确：
     - **`L0`（~19.3%）自身无 `L0` 邻居如何预测**：仅用免费几何先验（局部点间距/八叉树深度/局部点云协方差形态）预测，还是配合极轻全局先验？
     - **`L1`（~80.7%）如何利用 `L0` 显式上下文同时预测 `scaling / rotation / feature` 三流**（注意 `feature` 占 `40.8 bps`，是三流最大头，是否同步把 `L0` 的硬量化 `feature` 也作为 `L1` 上下文？）；
     - **`rotation` 编码**：全局 `v_rp` 配合局部条件分布 vs `L0` 局部参考架相对旋转 $\delta \mathbf{v}_{rp}$（需保证特征向量符号消歧与编解码 100% bit-exact）；
     - **局部自适应量化步长**：解除全局 3 标量步长下 `rotation` 塌缩到 `0.014–0.021` 和 `scaling` 顶死 `0.08` 的瓶颈；
     - **严格控制模型权重税**：上下文融合头总权重建议控在 `10–25 KB`（`fp16`）以内，避免吃掉无 Hash 省出的 `300 KB`。
2. **`[工程注意]` 历史旧单测未更新**：仓库中依赖旧 `Hash Grid` / `smol_append` / `depth_var interval=1` 的旧测试（如 `test_smol_surface_compactness.py` 中的 ramp 测试）因用户明确要求直接替换默认实现未再维护，跑单测请以 7.3 节核心测试集为准。
3. **`[资源风险]` 磁盘空间仅余 `12G`**：`/root/autodl-tmp` 已用 78%。后续实验请继续在跑完评估后删除 `500 / 15000 / 30000` 中间 checkpoint（只留 `20k` 和 `35k`），必要时经用户确认后可清理早期的 `fast_adc_no_hash_1gmm_core3`（v1）和 `fast_adc_v2_no_hash_1gmm`（v2）实验目录腾空间。

---

## 6. 下一步行动（按优先级，改动代码或正式实验前均须先获用户“确认执行”）

1. **P0（核心，先只读摸底 ~20 秒再设计方案）—— 在 `v3` 35k 硬量化 checkpoints 上做 `L0 → L1` 三流理论压缩潜力摸底**：
   - 复用上份交接中已验证的 [eval_partition_and_vis.py](file:///root/.gemini/antigravity/brain/281c4ffc-330a-411f-b77d-0a6656c425df/scratch/eval_partition_and_vis.py)（`T0=12, tmin=2, medoid` + 双平移 Morton `W=32×2` Top-8），在 `v3` 三个 35k checkpoint 上快速测算：
     - `L0` 局部几何统计（距离、层深、纯方向共面角 $|\hat{\mathbf{r}}_{ij}\cdot\mathbf{e}_{3,j}|$，**避开椭球马氏距离吞噬偏置**）+ `L0` 已解码 `(s, r, f)` 对 `L1` 三流（`scaling / rotation / feature`）各自能带来多少 bps 的条件熵下降；
     - 量化分析 `rotation` 局部参考架 vs 全局条件的真实增益，以及各向异性自适应步长的潜在收益。
2. **P1 —— 与用户对齐 `L0 → L1` 架构设计细节并落地实现 + `20k → 35k` Core-3 真实续训**：
   - 直接从 `v3` 现成的三场景 `stage_ckpt_step20000.pth` 真实续训 `20k → 35k`（每场景仅 ~15–18 分钟，Core-3 整轮不到 1 小时），端到端验证 bit-exact 往返、实际总 MB（含上下文头 fp16 字节）与 PSNR/SSIM/LPIPS。

---

## 7. 重要上下文

### 7.1 `v3` 唯一默认配置速查
- **ADC**：`3dgs_clone_split`（`percent_dense=0.01`, `split_num_children=2`, `split_scale_factor=1.6`, `max_sampling_scale=0.25*radius`, 无 `big_world_scale` 硬剪枝, ADC 后 `empty_cache()`）
- **Stage 2 定期剪枝**：CUDA `d_l1_abs`，`start=2000, interval=1500, stop=12500`（8 轮），`threshold=2e-8`，`max_round_frac=0.35`，剪后 `empty_cache()`
- **Stage 3 剪枝与深度紧致化**：CUDA `d_l1_abs`，`threshold=6.5e-8`（CLI 传参），`stop=19500`，`max_round_frac=0.35`；`depth_var` 默认 `interval=4`（对齐 `completed_step`），`lambda=0.002`（CLI 传参）
- **Stage 4–5 熵模型（当前占位基线）**：No-Hash Global 1-GMM（`SmolGlobalEntropyParams`, 31 params, `SMOLGE01` 107B, `lambda_q=5e-4`, `q_base=(0.11, 0.04, 0.08)`, `dedup_policy=first`）

### 7.2 `v2.0-geometry-gs`（`main` @ `b512fb3`）核心改动文件清单
- 修改（10 个）：
  - [utils/smol_entropy_model.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_entropy_model.py)（`SmolGlobalEntropyParams`）
  - [utils/smol_attribute_codec.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_attribute_codec.py)（`SMOLGE01` 107B 序列化）
  - [utils/smol_package_codec.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_package_codec.py)、[utils/smol_feature_compression.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_feature_compression.py)、[scripts/eval_smol_nozip.py](file:///root/autodl-tmp/Geometry-GS/scripts/eval_smol_nozip.py)（无 Hash 编解码与评估）
  - [utils/smol_adc.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_adc.py)（3DGS `clone+split` + `empty_cache`）
  - [utils/smol_depth_compactness.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_depth_compactness.py)（`interval=4` + `completed_step` 对齐）
  - [utils/smol_scheduler.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_scheduler.py)、[utils/smol_stage_entry.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_stage_entry.py)、[train.py](file:///root/autodl-tmp/Geometry-GS/train.py)（Stage 2 $D_{L1}$、批处理 grad 检查、稀疏日志、`max_sampling_scale=0.25*radius`、reserved VRAM 统计）
- 新增（2 个）：
  - [tests/test_global_gmm_entropy.py](file:///root/autodl-tmp/Geometry-GS/tests/test_global_gmm_entropy.py)
  - [tests/test_fast_adc_and_stage2_d1.py](file:///root/autodl-tmp/Geometry-GS/tests/test_fast_adc_and_stage2_d1.py)

### 7.3 关键数据、Checkpoints 与常用命令
- **核心单测命令（13/13 已通过）**：
  ```bash
  /root/miniconda3/bin/python -m pytest \
    tests/test_fast_adc_and_stage2_d1.py \
    tests/test_global_gmm_entropy.py \
    tests/test_smol_stage3_pruning.py \
    tests/test_smol_explicit_rotation.py -v
  ```
- **汇总 JSON**：
  - `geometry_base` 基线：[core3_geometry_base_summary.json](file:///root/autodl-tmp/Geometry-GS/results/geometry_gs_mipnerf360/core3_geometry_base_summary.json)
  - Round 1（No-Hash 1-GMM）：[core3_no_hash_1gmm_summary.json](file:///root/autodl-tmp/Geometry-GS/experiments/no_hash_1gmm_core3/core3_no_hash_1gmm_summary.json)
  - **`v3` 定型 Core-3**：[fast_adc_v3_summary.json](file:///root/autodl-tmp/Geometry-GS/experiments/fast_adc_v3_no_hash_1gmm/fast_adc_v3_summary.json)
- **可直接用于 `20k → 35k` 续训的 `v3` Checkpoints**：
  - `room`：`experiments/fast_adc_v3_no_hash_1gmm/fast_adc_v3_room_s0/checkpoints/stage_ckpt_step{20000,35000}.pth`
  - `kitchen`：`experiments/fast_adc_v3_no_hash_1gmm/fast_adc_v3_kitchen_s0/checkpoints/stage_ckpt_step{20000,35000}.pth`
  - `bicycle`：`experiments/fast_adc_v3_no_hash_1gmm/fast_adc_v3_bicycle_s0/checkpoints/stage_ckpt_step{20000,35000}.pth`
- **参考运行脚本（scratch）**：
  - [run_fast_adc_v3_room_bicycle.py](file:///root/.gemini/antigravity/brain/c219a08c-33e4-483c-8c97-761fca9bc8ca/scratch/run_fast_adc_v3_room_bicycle.py)、[run_fast_adc_v3_kitchen.py](file:///root/.gemini/antigravity/brain/c219a08c-33e4-483c-8c97-761fca9bc8ca/scratch/run_fast_adc_v3_kitchen.py)
- **运行环境**：`/root/miniconda3/bin/python`（PyTorch `2.1.2+cu118`，RTX 4090 D 48GB；未安装 `fused_ssim` 与 `SparseGaussianAdam`）。

### 7.4 用户偏好与硬约束
- **协作铁律**：修改业务代码或启动正式实验前，必须先理清思路、分点列出待确认项，等用户明确回复 **“确认执行”** 后再动手；汇报必须坦诚呈现负面结果与真实权衡。
- **方法原则**：所有超参必须**无量纲、全场景统一**（绝不按室内/室外分场景硬调参）；追求结构简洁与几何原理清晰；**不要保留旧实现开关**，新方案验证通过后直接作为当前分支唯一默认实现。
- **Git 红线**：严禁未经用户明确授权修改/提交/合并 `main`（当前 `main` 已在用户授权下推进至 `v2.0-geometry-gs` @ `b512fb3`），严禁 `force push`，严禁删除 `main` / 开发分支 / `baseline-smol-gs-repro` / `v1.0-geometry-gs` / `v2.0-geometry-gs` tag，严禁改动冻结配置 `smol_gs.yaml` 与 `geometry_gs_step1.yaml`；提交时统一使用 `-c user.name="jackie" -c user.email="1421259581@qq.com"`。
- **文件与可视化**：可视化只输出白底 2D PNG（不导 `.ply`）；临时脚本放会话 `scratch/` 目录，勿污染仓库根目录。

---

## 8. 需要用户确认的事项（下一对话开场对齐）

1. **磁盘清理（可选）**：当前 `/root/autodl-tmp` 余 `12G`，是否需要清理过渡实验目录 `experiments/fast_adc_no_hash_1gmm_core3`（v1）与 `experiments/fast_adc_v2_no_hash_1gmm`（v2）以释放空间？
2. **`L0 → L1` 上下文第一步范围**：是否先在 `v3` 三个 35k checkpoint 上跑 ~20 秒的只读三流条件熵摸底（同时测 `scaling / rotation / feature`），再根据真实摸底数据定稿网络头与 `L0` 预测方案？
3. **`L0 → L1` 覆盖范围偏好（待补充）**：`L0 → L1` 上下文是计划**同时覆盖 `feature + scaling + rotation` 三条流**并引入**局部自适应步长**（彻底替代 Hash Grid + MLP_h），还是先只做几何流（`scaling + rotation`）分阶段验证？
