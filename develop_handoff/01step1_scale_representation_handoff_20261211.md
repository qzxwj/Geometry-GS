# Geometry-GS Step 1 交接总结文档

- **交接日期**：2026-12-11
- **工作仓库**：`/root/autodl-tmp/Geometry-GS`（远程 `git@github.com:qzxwj/Geometry-GS.git`）
- **当前分支**：`dev/canonical-scale-representation`（HEAD：`e695284a76ba939bdeb5811848c29c4954926989`，已推送至远程）
- **基线保护**：`main` / `origin/main` / 稳定标签 `baseline-smol-gs-repro` 均锁定在 `55de64b689c9c05518212700faed079841569450`（未做任何改动）
- **标签约定**：本文严格区分 `[已确认事实]`、`[假设]`、`[待确认]`、`[待补充]`。

---

## 1. 任务背景与目标

- `[已确认事实]` 本仓库基于 HAC++ 框架完成了 **Smol-GS v3** 的独立复现（Phase 6 全 9 场景基准结果在 [phase6_all9_summary.json](file:///root/autodl-tmp/Geometry-GS/results/smol_gs_mipnerf360/phase6_all9_summary.json)）。
- `[已确认事实]` 改进路线规划在两份本地未跟踪文档中：
  - Step 1：[plan/step1_canonical_scale_representation.md](file:///root/autodl-tmp/Geometry-GS/plan/step1_canonical_scale_representation.md)（重构尺度表示、消除 `MLP_s` 尺度职责分裂、探索规范有序尺度与熵模型适配）
  - Step 2：[plan/step2_hierarchical_scale_prior_coding.md](file:///root/autodl-tmp/Geometry-GS/plan/step2_hierarchical_scale_prior_coding.md)（基于密度自适应八叉树 `L0/L1` 分层与宏-微融合局部先验的条件尺度熵编码）
- `[已确认事实]` **用户核心硬指标**：Step 1 改进在室内/室外场景上 **PSNR 和码率基本都要与 Phase 6 基线持平甚至更好**，且**自己新引入的改进超参（如 `q_base_scaling`）必须全场景统一**，不能按室内外挑参；同时为 Step 2 提供干净的真实物理尺度底座。

---

## 2. 当前进展

- `[已确认事实]` **基线隔离与分支创建已完成**：
  - 在 `55de64b` 上创建并推送附注标签 `baseline-smol-gs-repro`；
  - 新建并推送改进分支 `dev/canonical-scale-representation`（含两次提交：`cbcd569` Step 1 初版实现 + `e695284` Step 1 路线 A 最终定稿与全部消融/修复）。
- `[已确认事实]` **Step 1 代码落地、实测收敛与远程推送已完成**：
  - 经过 `room`（室内）和 `bicycle`（室外）系统单变量拆因与多轮实测，Step 1 主方案已定稿为 **路线 A**：彻底移除 `MLP_s`（4 个活跃解码 MLP）+ 直接存储真实物理对数尺度 $(\log s_1, \log s_2, \log s_3)$ + 初始物理半径等价对齐基线（`0.5 * r0`）+ 全场景统一 `smol_q_base_scaling = 0.04`（上限由 `0.05` 放宽至 `0.08`）。
  - 所有探索过的原文档机制（`canonical_ordered` $(\ell_1, \Delta_{12}, \Delta_{23})$、双步长 $(Q_{s1}, Q_\Delta)$、48 重 $\Sigma$-不变尺度-旋转联合规范化 + 纯 MLP 蒸馏、可见集平滑软排序正则）均完整保留为可切换 CLI/YAML 消融开关，默认方法配置落在独立文件 [geometry_gs_step1.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/geometry_gs_step1.yaml)，原基线 [smol_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml) 零改动。
  - 全量单元测试 `python -m unittest discover -s tests -p "test_*.py"` **`163/163 OK`**（含 10 个新增 Step 1 单元与 CUDA 端到端测试）。
- `[已确认事实]` **当前阶段**：Step 1 代码定稿、双场景（`room` + `bicycle`）验证与推送均已完成，正处于 **Step 1 收口 → 准备进入 Step 2** 的交接节点。

---

## 3. 关键结论与决策

1. `[已确认事实]` **彻底移除 `MLP_s` 是纯正收益（无需 Plan B 视角因子）**
   - `room` 上仅移除 `MLP_s`（`A1.1`）即可直接把 PSNR 提到 `32.06 dB`（超越基线 `31.98 dB`）且总码率低于基线，彻底消除了 Smol-GS 的“尺度职责分裂”（`decoder_mlps.pt` 直降 `-22.5% / -41 KB`）。
2. `[已确认事实]` **为什么放弃在 Smol-GS 中强制全局 3 轴排序 $s_1 \ge s_2 \ge s_3$（重要架构发现）**
   - 显式 3DGS（如 *Eliminating Geometric Representation Redundancy for 3D Gaussian Splat Coding*）每个高斯存独立四元数 $\mathbf{q}_i$，重排尺度并右乘 $P_\pi^\top$ 严格无损（已在 CUDA 光栅化器上实测验证到 `1e-6 dB`：`31.580152` vs `31.580153 dB`）。
   - 但 **Smol-GS 的旋转 $\mathbf{q}_i = \text{MLP}_r(\mathbf{f}^*_i)$ 耦合在共享 8 维 `_feature` 与平滑 MLP 中**：
     - 训练期无论硬截断 `clamp(min=0)` 还是软正则 $\mathcal{L}_{\text{order}}$，凡逼迫轴重排必经过 $s_i = s_j \implies \partial \Sigma / \partial R = 0$ 退化边界，压制各向异性与增密，Step 5000 PSNR 随有序率单调恶化（`16.7% -> 28.41 dB`, `41.9% -> 28.00 dB`, `83.1% -> 27.68 dB`, `100% -> 27.56 dB`）。
     - 后期在 Step 18k 做精确 $\Sigma$-不变尺度-旋转联合规范化 + 蒸馏，虽恢复了尺度各向异性，但把不连续跳变转嫁进了 `_feature` 流形（相邻特征粗糙度 `f_adj_rms/f_std` 从 `0.820` 恶化到 `0.879`，`features.smolac` 反涨 `+62 KB`），PSNR 仍落后 `-0.38 dB`。
   - 信息论实测补充（`room` 35k）：
     - 在模拟 `hash(x)` 的局部 3D Morton 邻域条件残差下（$K=8/16/32$），有序 $(\log s_1, \log s_2, \log s_3)$ 与有序差分 $(\ell_1, \Delta_{12}, \Delta_{23})$ 的独立高斯条件熵差仅 **`0.155 ~ 0.286 bits/splat`**（`~5–10 KB`），且差分形式条件数 `25.5` 并会在 $\log \hat{s}_3$ 级联累积 3 路量化噪声。
     - 对数域 `log(s)`（`skew=0.42, kurt=2.8`，近似标准高斯）远优于线性域 `s`（`skew=39.4, kurt=1842`，均匀量化 `Q=0.005/0.01` 会将 `15%~31%` 轴直接归零），因此坚持物理对数尺度 $(\log s_1, \log s_2, \log s_3)$。
3. `[已确认事实]` **全场景统一 `smol_q_base_scaling = 0.04` 是跨室内外的“免费午餐”**
   - 相对 `0.025`，`0.04` 在 `room` 和 `bicycle` 上 PSNR 变化均为 **`-0.003 dB`（零画质损失）**，而 `scaling.smolac` 统一再省 **`-10.1% ~ -10.6%`**（约 `-2.05 bps`：`room -71 KB`，`bicycle -204 KB`）。
4. `[已确认事实]` **`use_mlp_scaling=False` 时必须对齐初始物理半径 `0.5 * r0`**
   - 基线（含 `MLP_s`）初始渲染半径为 $r_0 \cdot \sigma(\text{MLP}_s \approx 0) = 0.5\, r_0$；去掉 `MLP_s` 后直接用 `log(r0)` 会使初始高斯胖 2 倍，导致 `bicycle` Stage 2 高峰增密被砍 40%（`4.08M` vs 基线 `6.77M`）。
   - 在 [smol_gaussian_model.py](file:///root/autodl-tmp/Geometry-GS/scene/smol_gaussian_model.py#L534-L545) 对齐为 `0.5 * r0` 后，`bicycle` 立即从 `25.01 dB / 8.013 MB` 跃升至 **`25.16 dB / 7.133 MB`（比基线小 `-8.94% / -700 KB`，FPS `+63.3%`）**。
5. `[已确认事实]` **修复 Stage 4 前续训覆盖 `compression_hooks.config` 的隐蔽 Bug**
   - 此前 `trainer.load_checkpoint()` 会原地改写同一个 `compression_hooks` 对象的 `.config`；已在 [smol_stage_entry.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_stage_entry.py) 用 `copy.deepcopy` 修复，确保在 `restored <= compaction_end` 且尚未初始化 `entropy_context` 时保留当前 CLI 的 Stage 4–5 压缩参数。

---

## 4. 已尝试方案与结果

### 4.1 `room`（室内，`images_2`，35k 步，float16 no-zip）

| 方案 | 关键配置 | Test PSNR (`f32`) | SSIM / Inria LPIPS | 总体积 (`bps`) | `geo` / `feat` / `scale` / `mlp` (KB) | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Phase 6 基线 | 含 `MLP_s`, `q_s=0.025` | `31.98 dB` | `0.9178 / 0.2312` | `2.818 MB` (`83.24`) | `655.9 / 1087.2 / 606.1 / 181.1` | 对照基线 |
| Step 1 v1 (naive) | 无 `MLP_s`, 0 步硬有序 $(\ell_1,\Delta)$, 双步长 `0.025/0.025` | `31.54 dB` (`-0.44`) | `0.9131 / 0.2408` | `2.763 MB` (`81.22`) | `607.6 / 1184.5 / 543.2 / 140.3` | 无效：`clamp` 暴涨 18.5×，各向异性萎缩，掉点过多 |
| A1.1 单变量拆因 | 无 `MLP_s`, 无序 `log_s`, `q_s=0.025`, `1.0*r0` | **`32.06 dB`** (`+0.084`) | `0.9160 / 0.2343` | **`2.795 MB`** (`80.94`) | `573.0 / 1160.0 / 634.0 / 140.3` | 有效：证明去 `MLP_s` 无害且双赢基线 |
| Step 1 v2 (18k 蒸馏) | 18k 联合规范化 (`canonical_qw_max`) + 800 步蒸馏 | `31.68 dB` (`-0.30`) | `0.9137 / 0.2378` | `2.781 MB` (`82.15`) | `565.7 / 1222.3 / 564.8 / 140.3` | 无效：18k 太晚 + Klein-4 跳变打乱 `_feature`（`+62 KB`） |
| 软排序探针 #1/#2 | 无序 `log_s` + $\mathcal{L}_{\text{order}}$ (`all 5e-7` / `vis 1e-7`, 5k 步) | 5k: `27.68` / `28.00 dB` (vs A1.1 `28.41`) | — | — | — | 无效：有序率与 PSNR 呈单调权衡 |
| **路线 A (`q_s=0.04`)** | 无 `MLP_s`, 无序 `log_s`, 统一 `q_s=0.04` (`1.0*r0` 续训) | **`32.07 dB`** (`+0.095`) | `0.9160 / 0.2342` | **`2.726 MB`** (`78.96`, `-3.25%`) | `573.0 / 1158.7 / 567.0 / 140.3` | **有效（已采纳）**：PSNR 与码率双优基线 |

### 4.2 `bicycle`（室外，`images_4`，35k 步，float16 no-zip）

| 方案 | 关键配置 | Test PSNR (`f32`) | SSIM / Inria LPIPS | 总体积 (`bps`) | `geo` / `feat` / `scale` / `mlp` (KB) | FPS | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Phase 6 基线 | 含 `MLP_s`, `q_s=0.025` | `25.22 dB` | `0.7596 / 0.2557` | `7.833 MB` (`81.78`) | `1847.4 / 3711.0 / 1805.8 / 181.1` | `78.7` | 对照基线 |
| 路线 A (`1.0*r0, 0.04`) | 无 `MLP_s`, `1.0*r0`, `q_s=0.04` | `25.01 dB` (`-0.21`) | `0.7450 / 0.2699` | `8.013 MB` (`80.89`) | `1851.6 / 4011.4 / 1722.3 / 140.3` | `110.2` | Stage 2 增密少 40% 导致草地细节偏粗 |
| 路线 A (`1.0*r0, 0.025`) | 同上 20k 续训改 `q_s=0.025` | `25.01 dB` (`-0.21`) | `0.7451 / 0.2697` | `8.217 MB` (`82.95`) | `1851.4 / 4021.7 / 1916.3 / 140.3` | `108.7` | 证明 `q_s=0.04` 无画质损失且省 `204 KB` |
| **路线 A (`0.5*r0, 0.04`)** | **最新定稿：`0.5*r0` 对齐 + 统一 `q_s=0.04`** | **`25.16 dB`** (`-0.057`) | **`0.7554 / 0.2598`** | **`7.133 MB`** (`80.55`, **`-8.94%`**) | **`1675.3 / 3494.2 / 1535.9 / 140.3`** | **`128.5` (`+63%`)** | **有效（已采纳）**：全子流低于基线，体积省 `700 KB` |

---

## 5. 未解决问题与风险

1. `[待确认]` **`room` 尚未用最新 `0.5 * r0` 初值代码重跑完整 0→35k**：当前 `room` 的 `32.07 dB / 2.726 MB` 来自 `1.0 * r0` 的 20k 续训；`[假设]` 在 `0.5 * r0` 下 `room` 也会因更干净的增密/剪枝获得持平甚至更优的 R-D，但需补跑确认。
2. `[已确认事实]` **Step 2 文档与当前代码存在两处前置缺口（下一步必须先处理）**：
   - **缺口 A（缺失依赖文件）**：[plan/step2_hierarchical_scale_prior_coding.md](file:///root/autodl-tmp/Geometry-GS/plan/step2_hierarchical_scale_prior_coding.md#L60-L64) 引用了旧开发仓的 `utils/smol_local_geometry.py` 与 `utils/smol_neighborhood.py`，**已核实当前仓库 `utils/` 下不存在这两个文件**，进入 Step 2 需全新实现或确认是否有现成源码可迁入。
   - **缺口 B（Step 1→Step 2 接口适配）**：Step 2 原文档假定 Step 1 码流直接存有序 $(\ell_1, \Delta_{12}, \Delta_{23})$；现 Step 1 定稿为无序物理对数尺度 $(\log s_1, \log s_2, \log s_3)$。`L0` 解码后可通过单行 `torch.sort(..., descending=True)` 零成本算出完全等价的旋转不变形态统计 $G_{\text{scale}}(L0) = (\bar{\ell}_1, \bar{\Delta}_{12}, \bar{\Delta}_{23})$ 与标准差；但对 `L1` 三通道无序尺度的条件预测收益需辩证评估（实测 `room` 相邻高斯自然同轴序率 `adj_same_perm = 44.3%`，可将原始通道均值/方差与排序形态统计拼接输入 `MLP_h_scale_L1`）。
3. `[已确认事实]` **磁盘空间偏紧**：`/root/autodl-tmp` 当前已用 `49G / 70G`（仅剩 **`22G` 空闲**）。跑多场景实验前建议清理诊断目录（如 `experiments/geometry_gs_step1_diag/`、`experiments/geometry_gs_step1_smoke/`、`experiments/geometry_gs_step1_v2/` 及其大 checkpoint）。
4. `[已确认事实]` **偶发单测非确定性**：`tests/test_smol_stage_training_integration.py::test_shortened_stages_transitions_events_and_losses` 第 202 行因 CUDA rasterizer `atomicAdd` 非确定性偶发过 1 次 `num_pruned > 0` 失败，重跑通过（属于原基线测试，未修改）。
5. `[待补充]` 其余 7 个 Mip-NeRF 360 场景及多码率点（`smol_small` / `smol_large` / `lq_*`）的 Step 1 泛化结果尚未测试。

---

## 6. 下一步行动（按优先级）

1. **P0 — 确认 Step 1 收口范围与 Step 2 入口方案**：与用户确认是否先补跑一轮 `0.5 * r0` 的 `room` 0→35k（~45 分钟）凑齐同版双场景终表，以及是否直接转入 Step 2（同时清理过期诊断实验释放磁盘）。
2. **P1 — 辩证审阅并修订 Step 2 实施方案**（先出简洁实施计划、获用户“确认执行”后再改代码）：
   - 完整阅读 [plan/step2_hierarchical_scale_prior_coding.md](file:///root/autodl-tmp/Geometry-GS/plan/step2_hierarchical_scale_prior_coding.md)；
   - 明确缺失的 `smol_local_geometry.py` / `smol_neighborhood.py` 是新建实现还是外部迁入；
   - 针对 Step 1 路线 A（无序真实物理 `log_s`），敲定 `L0 -> L1` 的 `G_scale(L0)` 聚合特征设计（排序形态统计 + 原始通道局部均值/标准差）与 `MLP_h_scale_L0` / `MLP_h_scale_L1` / `MLP_h_feat` 三头因果编解码接口。
3. **P2 — 实施 Step 2 并通过全量单元测试 + `room` / `bicycle` 双场景真实验证**：严格以 **PSNR 持平/优于基线、总码率明显低于 Step 1 与 Phase 6 基线** 为验收标准；视结果扩展至全 9 场景 R-D 曲线。

---

## 7. 重要上下文

### 7.1 关键代码与文档位置
- **方法配置**：
  - Step 1 主配置：[configs/rd_protocol/methods/geometry_gs_step1.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/geometry_gs_step1.yaml)
  - Phase 6 只读基线配置（**禁改**）：[configs/rd_protocol/methods/smol_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml)
- **Step 1 核心改动文件**：
  - [scene/smol_attribute_decoder.py](file:///root/autodl-tmp/Geometry-GS/scene/smol_attribute_decoder.py)（`use_mlp_scaling=False` 时 `mlp_scaling=None`，4 MLP 架构）
  - [scene/smol_gaussian_model.py](file:///root/autodl-tmp/Geometry-GS/scene/smol_gaussian_model.py)（`0.5 * r0` 初值对齐、`activate_scaling_raw`、7 组优化器）
  - [utils/smol_quantization.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_quantization.py)（规范有序投影与激活函数）
  - [utils/smol_entropy_model.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_entropy_model.py)（`scale_step_mode: shared | dual`，24/25 维输出）
  - [utils/smol_canonicalization.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_canonicalization.py)（48 重 $\Sigma$-不变尺度-旋转联合规范化 + 纯 MLP 协方差加权蒸馏，供消融使用）
  - [utils/smol_scheduler.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_scheduler.py)、[utils/smol_stage_entry.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_stage_entry.py)、[train.py](file:///root/autodl-tmp/Geometry-GS/train.py)、[utils/rd_experiment_manager.py](file:///root/autodl-tmp/Geometry-GS/utils/rd_experiment_manager.py)
  - [tests/test_smol_step1_canonical_scale.py](file:///root/autodl-tmp/Geometry-GS/tests/test_smol_step1_canonical_scale.py)（10 项 Step 1 单元测试）
- **关键实验产物目录**：
  - Phase 6 基线汇总：[results/smol_gs_mipnerf360/phase6_all9_summary.json](file:///root/autodl-tmp/Geometry-GS/results/smol_gs_mipnerf360/phase6_all9_summary.json)
  - Step 1 `room` 定稿验证：[experiments/geometry_gs_step1_routeA/room_qbs004_v2_s0/metrics/nozip_rd_eval.json](file:///root/autodl-tmp/Geometry-GS/experiments/geometry_gs_step1_routeA/room_qbs004_v2_s0/metrics/nozip_rd_eval.json)
  - Step 1 `bicycle` 定稿验证：[experiments/geometry_gs_step1_routeA_halfinit/geometry_gs_step1_smol_base_bicycle_s0/metrics/nozip_rd_eval.json](file:///root/autodl-tmp/Geometry-GS/experiments/geometry_gs_step1_routeA_halfinit/geometry_gs_step1_smol_base_bicycle_s0/metrics/nozip_rd_eval.json)

### 7.2 常用命令与运行环境
- **环境**：`/root/miniconda3/bin/python`（PyTorch `2.1.2+cu118`，RTX 4090 D 48GB）；容器无全局 git 身份，提交时须加 `-c user.name="jackie" -c user.email="1421259581@qq.com"`。
- **全量回归测试（带 `pipefail`）**：
  ```bash
  bash -c 'set -o pipefail; python -m unittest discover -s tests -p "test_*.py" 2>&1 | grep -E "^Ran |^OK$|^FAILED|^ERROR"'
  ```
- **端到端训练 + 无 zip 实测码率评测**：
  ```bash
  python -u scripts/run_mipnerf360_smol_nozip.py \
    --method geometry_gs_step1 --rate-point smol_base \
    --scenes room bicycle \
    --output-root experiments/geometry_gs_step1_final --keep-checkpoints
  ```

### 7.3 用户偏好与硬性约束
- **Git 红线**：所有提交与推送**只允许**在改进分支上进行（当前为 `dev/canonical-scale-representation`；如新开 Step 2 分支须先询问）；**禁止**修改或合并到 `main`，**禁止** `force push`，**禁止**删除 `main`、改进分支或标签 `baseline-smol-gs-repro`。
- **研究规范**：改进引入的超参全场景统一；先给简洁实施计划并经用户确认后再大规模改代码；不做过于细碎冗余的微消融，聚焦对 R-D 有决定性影响的验证。

---

## 8. 需要用户确认的事项

1. `[待确认]` **是否补跑 `room`（`0.5 * r0` 同版代码 0→35k，约 45 分钟）** 以获得完全同版本的 `room + bicycle` 双场景终表，还是直接进入 Step 2？
2. `[待确认]` **Step 2 的开发分支策略**：继续在 `dev/canonical-scale-representation` 上推进，还是从当前 `e695284` 新建 Step 2 独立分支（如 `dev/hierarchical-scale-prior`）？
3. `[待确认]` **Step 2 文档引用的 `utils/smol_local_geometry.py` 与 `utils/smol_neighborhood.py` 来源**：是否另有旧仓库路径可直接迁入参考，还是在本仓库中按文档规格从零实现？
4. `[待确认]` **磁盘空间清理许可**：当前 `/root/autodl-tmp` 仅剩 `22G`，是否允许清理中间诊断目录（`experiments/geometry_gs_step1_diag/`、`geometry_gs_step1_smoke/`、`geometry_gs_step1_v2/` 及旧 `1.0*r0` 的 `bicycle` 目录）以腾出空间供 Step 2 实验使用？
5. `[待确认]` **是否将 `develop_handoff/` 与 `plan/` 保持未跟踪**，还是希望提交到当前开发分支？
