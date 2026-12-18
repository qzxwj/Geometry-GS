# 交接总结：Phase 2 三层 Q-K-V 显式几何上下文验证与下一步推进（2026-12-17）

> **交接定位**：本文档承接已全部落地并验证通过的 **Phase 1（`local_pos_geom / geom13`，4 场景）** 与 **Phase 2（`hier_qkv_geom`，三层 Q-K-V `K_nbr=8`，`room + bicycle`）**。下一对话读取本文档后，需先与用户对齐“待确认信息”中的下一阶段优先级与具体设计，**务必在用户明确回复“确认执行”后再修改业务代码或启动正式实验**。

---

## 1. 已确认事实（Confirmed Facts）

### 1.1 仓库、分支、环境与磁盘现状
- **仓库**：`/root/autodl-tmp/Geometry-GS`
- **当前分支**：`dev/l0-l1-explicit-geom-context`
  - 最新已提交快照：`024a38a`（已完整 commit Phase 1 `geom13` 干净基线；**严禁触碰 `main`**）。
  - 当前工作区未提交改动均为 **Phase 2 (`hier_qkv_geom`)** 完整实现与测试（共 11 个修改文件 + `tests/test_hier_qkv_geom_context.py`，另有前序文档 `handoff/qkv_hierarchical_geom_context_handoff_20261217.md` 未追踪）。
- **Python 与硬件**：`/root/miniconda3/bin/python`（PyTorch `2.1.2+cu118`）；RTX 4090 D 48GB。
- **磁盘空间**：`/root/autodl-tmp` 剩余约 **`9.5 GB`**（用户暂不清理旧目录；每次实验评测后必须继续自动删除 `stage_ckpt_step30000.pth` 以控体积）。
- **已就绪的 `v3` `20k` 复训起点（4 场景全齐）**：
  - `experiments/fast_adc_v3_no_hash_1gmm/fast_adc_v3_{room,kitchen,bicycle,garden}_s0/checkpoints/stage_ckpt_step20000.pth`
  - 统一从 `20k -> 35k` 严格受控续训对比；`room/kitchen` 用 `images_2`（室内），`bicycle/garden` 用 `images_4`（室外）。

### 1.2 已落地的核心代码与测试验证
- **单元测试（23/23 PASSED，4.70s）**：
  ```bash
  /root/miniconda3/bin/python -m pytest \
    tests/test_hier_qkv_geom_context.py \
    tests/test_local_geom_context.py \
    tests/test_fast_adc_and_stage2_d1.py \
    tests/test_global_gmm_entropy.py \
    tests/test_smol_stage3_pruning.py \
    tests/test_smol_explicit_rotation.py -v
  ```
- **Phase 2 已锁定的最终架构（方案 K-B + S1 + 3A）**：
  - **零边信息三层自适应八叉树划分**（[utils/smol_geom_context.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_geom_context.py)）：
    - `L0 (~10%)`：`(T0=24, t_min=3)` → `MLP_0`
    - `L1 (~27%)`：`(T0=8, t_min=1) \ L0` → 跨层查询 `L0`（独立模块 0）
    - `L2 (~63%)`：剩余点 → 跨层查询 `L0 ∪ L1`（独立模块 1）
  - **跨层确定性 Top-$K_{\text{nbr}}$ 检索**：在低层有序 Morton 数组上 `searchsorted` + 双偏移窗口（原始 16-bit + `0x5555` 17-bit，`W = max(32, 2*K_nbr)`）+ `float64` 稳定欧氏排序。
  - **共享双编码器（`d=16`）**：
    - `PositionEncoder`（Phase 1 `geom13`）：13D 点级局部几何（6D 二阶对称散度 $\mathbf{C}_i$ + 2D 闭式谱不变量 $\operatorname{tr}(\mathbf{C}_i^2), 27\det(\mathbf{C}_i)$ + 3D 一阶偏移 $\bar{\mathbf{u}}_i$ + 相对密度 + 稳健间距展宽，使用有界权重 $\tilde{w}_{ik} = \frac{\mathbb{I}(d_{i,k}>10^{-12})}{1+d_{i,k}/\bar{d}_i}$）→ `13 -> 32 -> 16 + LN(16)` → $\mathbf{h}^{\text{pos}}$。
    - `DecShapeEncoder`：9D 已解码形状 $\mathbf{f}_j^{\text{dec}} = [\operatorname{vec}_{\text{sym}}(\tilde{\mathbf{E}}_j)\,(6\text{D}),\; \tanh(\operatorname{sort}_{\downarrow}(\hat{\mathbf{s}}_j) - \bar{\ell}_{d,j})\,(3\text{D})]$，其中 $\tilde{\mathbf{E}}_j = \hat{\Sigma}_j / \operatorname{tr}(\hat{\Sigma}_j) = \sum_a \operatorname{softmax}_a(2\hat{s}_{j,a})\hat{\mathbf{e}}_{j,a}\hat{\mathbf{e}}_{j,a}^\top$（处处光滑、无 `argmin`、严格 `O24`/`D_2` 不变，统一支持圆盘/细针/球体）→ `9 -> 32 -> 16 + LN(16)` → $\mathbf{h}_j^{\text{dec}}$。
  - **跨层模块 `SmolCrossLayerGeomBlock`（`L1 / L2` 各独立一套，方案 3A）**：
    - `Q`：$Q_i = W_Q \mathbf{h}_i^{\text{pos}}$
    - `K`（方案 K-B，不含 `h_j^pos`，低层已解码输入在 `K` 分支 `.detach()`）：$K_{ij} = \text{LN}(W_K \mathbf{h}_j^{\text{dec}} + \text{MLP}_{K,g}(\mathbf{g}_{ij}))$，其中 `MLP_{K,g}: 6 -> 16 -> 16`；6D 旋转不变有界成对特征 $\mathbf{g}_{ij} = [\tanh(\log(d_{ij}/\bar{d}_i)),\; \hat{\mathbf{u}}_{ij}^\top \mathbf{C}_i \hat{\mathbf{u}}_{ij},\; \hat{\mathbf{u}}_{ij}^\top \tilde{\mathbf{E}}_j \hat{\mathbf{u}}_{ij},\; \operatorname{tr}(\mathbf{C}_i\tilde{\mathbf{E}}_j),\; \hat{\mathbf{u}}_{ij}\cdot\bar{\mathbf{u}}_i,\; \tanh(\max(\hat{\mathbf{s}}_j) - \bar{\ell}_{d,i})]$。
    - 距离先验偏置：有界稳健 $-\tau \log(1 + d_{ij}/\bar{d}_i)$（$\tau = \operatorname{softplus}(\text{raw}_\tau),\; \tau_{\text{init}}=1.0$，防极近点单点垄断）。
    - `V`（允许梯度回传低层）：$\mathbf{V}_{ij} = W_{V,\text{dec}}\mathbf{h}_j^{\text{dec}} + W_{V,g}\mathbf{g}_{ij}$（通过线性因式分解避免构造 `[B, K, d]` 边激活），$\mathbf{c}_i = \text{LN}(\mathbf{h}_i^{\text{pos}} + W_O \sum_j \alpha_{ij}\mathbf{V}_{ij})$。
    - 预测头 `MLP (16 -> 32 -> 14)`（末层零初始化）：`Scale` 均值锚定在共享权重参考 $\bar{\mathbf{s}}_i^{\text{ref}} = \sum_j \alpha_{ij}\hat{\mathbf{s}}_j + \Delta\mu_s$（方案 S1）；`Rotation` 本阶段直接预测全局 `O24`（暂未引入 `R_loc` 局部参考系）；`Feature` 保持全局 1-GMM 未动。
  - **码流与 CLI**：
    - 权重格式 `SMOLGE03`（`54 B` header + `8,221 × 2 B` = **`16,496 B ≈ 16.11 KB`** `fp16`），保留 `SMOLGE01 / SMOLGE02` 向后兼容；`scaling` / `rotation` 内部用 20 字节 `SMOLHL01` 帧头封装 `L0 / L1 / L2` 三段严格因果算术子流（[utils/smol_attribute_codec.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_attribute_codec.py)）。
    - 已接入 CLI 开关（无需改代码即可跑消融）：`--smol_entropy_context_mode hier_qkv_geom`、`--smol_cross_k <8|12|16>`、`--smol_cross_attn_mode <qkv|fixed_dist>`、`--smol_pos_hidden_dim 16`、`--smol_topology_refresh_interval 500`。
    - 现成运行脚本：[run_hier_qkv_p2_room_bicycle.py](file:///root/.gemini/antigravity/brain/a8a88ec4-da14-41fd-a281-5e31aa61f89b/scratch/run_hier_qkv_p2_room_bicycle.py)（支持 `--cross-k`、`--cross-attn-mode`、`--out-name`）。

### 1.3 完整受控实测结果（`20k -> 35k`，无压缩实测码流，全部 100% 逐比特无损往返）

数据文件：
- `v3`（4 场景）：[fast_adc_v3_summary.json](file:///root/autodl-tmp/Geometry-GS/experiments/fast_adc_v3_no_hash_1gmm/fast_adc_v3_summary.json)
- `Phase 1 geom13`（4 场景）：[local_pos_geom_p1_summary.json](file:///root/autodl-tmp/Geometry-GS/experiments/local_pos_geom_p1_d16/local_pos_geom_p1_summary.json)
- `Phase 2 hier_qkv K=8`（`room + bicycle`）：[hier_qkv_p2_k8_d16_summary.json](file:///root/autodl-tmp/Geometry-GS/experiments/hier_qkv_p2_k8_d16/hier_qkv_p2_k8_d16_summary.json)

| 场景 | 方案 | PSNR ↑ | SSIM ↑ | Inria LPIPS ↓ | Size (MB) | Total bps | `scaling` bps | `rotation` bps | `mlp_h` | `s_cond/raw` ↓ | `r_cond/raw` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `room` | `v3` (`1-GMM`) | 31.933 | 0.9158 | 0.2404 | 2.326 | 100.10 | 17.28 | 20.09 | 107 B | 0.993 | 0.999 |
| `room` | `Phase 1 geom13` | 31.942 | 0.9157 | 0.2408 | 2.284 | 98.30 | 15.41 | 19.97 | 4.02 KB | 0.638 | 0.982 |
| `room` | **`Phase 2 hier_qkv (K=8)`** | **31.973** | **0.9158** | 0.2407 | **2.254** (-72 KB) | **97.01** (-3.09) | **14.46** (-2.83) | **19.10** (-0.99) | 16.11 KB | **0.531** | **0.939** |
| `bicycle` | `v3` (`1-GMM`) | 25.201 | 0.7457 | 0.2805 | 5.839 | 106.01 | 18.55 | 21.75 | 107 B | 0.999 | 0.999 |
| `bicycle` | `Phase 1 geom13` | 25.212 | 0.7459 | 0.2805 | 5.670 | 102.94 | 16.04 | 21.07 | 4.02 KB | 0.553 | 0.984 |
| `bicycle` | **`Phase 2 hier_qkv (K=8)`** | **25.203** | 0.7456 | **0.2804** | **5.613** (-226 KB) | **101.91** (-4.10) | **15.30** (-3.25) | **20.63** (-1.13) | 16.11 KB | **0.478** | **0.945** |
| `kitchen` | `v3` (`1-GMM`) | 31.512 | 0.9222 | 0.1425 | 3.931 | 99.37 | 17.58 | 19.79 | 107 B | 0.992 | 0.999 |
| `kitchen` | `Phase 1 geom13` | 31.524 | 0.9223 | 0.1425 | 3.786 | 95.73 | 14.51 | 19.13 | 4.02 KB | 0.503 | 0.958 |
| `garden` | `v3` (`1-GMM`) | 27.517 | 0.8482 | 0.1620 | 7.020 | 102.08 | 17.65 | 21.14 | 107 B | 0.998 | 1.000 |
| `garden` | `Phase 1 geom13` | 27.511 | 0.8482 | 0.1621 | 6.883 | 100.09 | 16.00 | 20.72 | 4.02 KB | 0.692 | 0.992 |

### 1.4 Phase 2 关键诊断与“总 Size 降幅不大”的实证拆解
- **三层因果阶梯完全成立**：
  - `room`：`scaling` `L0 (10.35%)=15.60 → L1 (27.18%)=14.95 → L2 (62.47%)=14.05 bps`；`rotation` `19.93 → 19.22 → 18.91 bps`；`l1_tau=1.16, l2_tau=1.61`；`attn_top1 ≈ 0.32~0.33`。
  - `bicycle`：`scaling` `L0 (10.57%)=16.07 → L1 (26.79%)=15.70 → L2 (62.63%)=15.00 bps`；`rotation` `20.95 → 20.67 → 20.55 bps`；`l1_tau=0.51, l2_tau=1.55`；`attn_top1 ≈ 0.24~0.29`。
- **为何用户直观感到总 Size 降幅偏小（`room -72 KB / -3.1%`、`bicycle -226 KB / -3.9%`）**：
  - `scaling` 自身其实已狂降 **`-16.4%` (`room`) / `-17.5%` (`bicycle`)**，但总文件里 **`62%~65%` 的字节尚未进入上下文压缩**：
    - **`feature`（8 维外观特征）占总文件 `37.6%`（`room 848 KB`）~ `43.0%`（`bicycle 2,415 KB`）**，目前仍是裸奔全局 1-GMM（`f_cond/raw ≈ 0.96~0.97`）；
    - `geometry`（16-bit 八叉树坐标）占 `20%~23%`（固定）；`decoder_mlps` 占 `1.8%~4.4%`（固定）；
    - `rotation` 占 `~20%`（`room 444 KB / bicycle 1,136 KB`），因未加 `R_loc` 局部参考系，仅降了 `-4.9% ~ -5.2%`（`r_cond/raw ≈ 0.94`）；
    - `room` 点数少（18.6 万点），`16.5 KB` 的 `SMOLGE03` 权重吃掉了 `+0.71 bps`（在 `bicycle` 44 万点上仅占 `0.30 bps`）。
- **算力与显存实测健康**：`room` 峰值显存 `7.97 GB`（保留 `8.56 GB`）、上下文前向 `0.71 s`；`bicycle` 峰值显存 `5.81 GB`（保留 `6.30 GB`）、上下文前向 `1.38 s`；`20k->35k` 单场景训练 `~25~27 min`。

---

## 2. 待验证假设（Hypotheses）

- **H2（Q-K-V 动态筛选 vs 固定距离加权）**：同三层底座、同 `K_nbr` 下，`--smol_cross_attn_mode qkv` 预期优于 `--smol_cross_attn_mode fixed_dist`（已具备零改代码消融条件，尚未实测）。
- **H3（邻居数 `K_nbr` 敏感性）**：放大 `--smol_cross_k` 至 `12`（或 `16`）时，带距离偏置的 Q-K-V 能否在 `room / bicycle` 进一步压低 `scaling` 和 `rotation` 码率（尚未实测）。
- **H5（Phase 3：将三层 Q-K-V 扩展至 `feature` 流 — 最大体积增长点）**：复用已验证的三层几何划分与跨层几何注意力权重 $\alpha_{ij}$（可叠加低层已解码 `feature` 聚合与 `Feature reference`），对占文件 `38%~43%` 的 8 维 `feature` 做跨层上下文预测，预期能将总文件体积从 `-3%~-4%` 拉升至显著两位数级别降幅。
- **H6（`rotation` 局部参考系 `R_loc`）**：对占文件 `~20%`、当前 `r_cond/raw ≈ 0.94` 的 `rotation` 流引入局部旋转参考系 $\mathbf{R}_{\text{loc}, i}$（编码残差 $\delta\mathbf{v}_{rp}$），预期可消除 `O24` 离散跳变、再压低 `rotation` 约 `1~2+ bps`（但会增加确定性特征分解与编解码变换复杂度，需权衡 ROI）。
- **H7（`SMOLGE03` 权重轻量化）**：在 `room` 等小场景上，`L1/L2` 共享 Q-K-V 或适度收窄隐层可减少 `~5 KB` 权重开销，但需确认不损伤 `L1` vs `L2` 不同的距离衰减分布（实测 `bicycle` 上 `l1_tau=0.51` vs `l2_tau=1.55` 差异很大，至少 `tau` 和预测头建议独立）。

---

## 3. 待确认信息（Pending Alignment）

下一对话启动后，**先不要改代码或开训**，按以下问题与用户对齐下一步主线：

1. **主线优先级拍板（3 选 1，或排先后顺序）**：
   - **路线 A（补齐 Phase 2 消融）**：先在 `room + bicycle` 上跑 `fixed_dist` 对照与 `K_nbr = 12` 消融（无需改代码，直接复用 [run_hier_qkv_p2_room_bicycle.py](file:///root/.gemini/antigravity/brain/a8a88ec4-da14-41fd-a281-5e31aa61f89b/scratch/run_hier_qkv_p2_room_bicycle.py)），验证 H2 / H3；
   - **路线 B（直击最大体积大头：Phase 3 扩展到 `feature` 流）**：优先把占文件 `38%~43%` 的 8 维 `feature` 纳入同一套三层分层上下文（需先一步步对齐：`feature` 是否复用几何注意力权重 $\alpha_{ij}$、是否把低层已解码 `feature` 放入 `V` / `K`、`Feature reference` 均值锚点、以及 `L0` 的 `feature` 用全局 1-GMM 还是 `PositionEncoder`）；
   - **路线 C（继续深挖 `rotation`：补 `R_loc` 局部参考系）**：先攻 `rotation` 的 `r_cond/raw ≈ 0.94` 瓶颈，再做 `feature`。
2. **Phase 2 当前工作区是否先 commit 留档**：
   - 当前 Phase 2 代码已通过全部 `23/23` 单测并完成 `room + bicycle` 验证；开始路线 B 或路线 C 改代码之前，建议先在 `dev/l0-l1-explicit-geom-context` 提交一个干净的 Phase 2 checkpoint commit。
3. **是否需要补齐 Phase 2 的 `kitchen + garden`**：
   - 可等主方案（含消融或 `feature`）定型后再一次性补齐 4 场景，节省 GPU 时间和磁盘空间（当前剩余 `9.5 GB`）。

---

## 4. 直接开工参考与硬性约束

- **直接运行 Phase 2 消融命令（仅在用户回复“确认执行”后执行）**：
  - `fixed_dist` 对照（H2）：
    ```bash
    /root/miniconda3/bin/python -u /root/.gemini/antigravity/brain/a8a88ec4-da14-41fd-a281-5e31aa61f89b/scratch/run_hier_qkv_p2_room_bicycle.py \
      --cross-k 8 --cross-attn-mode fixed_dist --out-name hier_fixed_p2_k8_d16
    ```
  - `K_nbr = 12` 消融（H3）：
    ```bash
    /root/miniconda3/bin/python -u /root/.gemini/antigravity/brain/a8a88ec4-da14-41fd-a281-5e31aa61f89b/scratch/run_hier_qkv_p2_room_bicycle.py \
      --cross-k 12 --cross-attn-mode qkv --out-name hier_qkv_p2_k12_d16
    ```
- **协作铁律**：未收到用户明确回复 **“确认执行”** 前，严禁修改业务代码或启动正式训练；设计讨论保持冷静克制、一次聚焦一个核心设计点、如实汇报负面结果与真实瓶颈。
- **方法原则**：所有超参数必须无量纲、全场景统一（绝不按场景调参）；编解码必须 `allow_tf32=False`、`autocast=False`、先 `fp16` 权重往返再算 CDF，确保 `torch.equal` 100% 逐比特一致。
- **Git 与磁盘红线**：严禁修改/提交/合并 `main`；严禁 `force push` 或删除分支/tags；严禁改动冻结配置 `smol_gs.yaml` / `geometry_gs_step1.yaml`；提交使用 `-c user.name="jackie" -c user.email="1421259581@qq.com"`；未经用户同意不得删除旧实验目录。
