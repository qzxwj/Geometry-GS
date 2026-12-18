# 交接总结：基于 Q-K-V 跨层注意力的显式分层几何上下文设计（2026-12-17）

> **交接定位**：本文档聚焦于 **Phase 2（跨层 Q-K-V 几何上下文）的设计对齐与实验推进**，衔接已完成验证的 Phase 1（纯位置局部几何编码 + `MLP_0`）。下一对话读取本文档后，应先与用户完成“待确认信息”中的剩余对齐项，**务必在用户明确回复“确认执行”后再修改业务代码或启动正式实验**。

---

## 1. 已确认事实（Confirmed Facts）

### 1.1 仓库、分支与运行环境
- **仓库**：`/root/autodl-tmp/Geometry-GS`
- **当前分支**：`dev/l0-l1-explicit-geom-context`（基于 `v2.0-geometry-gs` / `b512fb3`，最新提交 `afb10aa`）。
- **工作区现状**：Phase 1 代码已在工作区落地但**尚未 commit**（用户审查中）：
  - 新增：`utils/smol_geom_context.py`、`tests/test_local_geom_context.py`
  - 修改：`utils/smol_entropy_model.py`、`utils/smol_attribute_codec.py`、`utils/smol_coordinate_compression.py`、`utils/smol_feature_compression.py`、`utils/smol_package_codec.py`、`scene/smol_gaussian_model.py`、`scripts/eval_smol_nozip.py`、`train.py`、`utils/smol_stage_entry.py`
- **单元测试**：`18 passed`（覆盖 8-NN 确定性、重合点保护、多 chunk 比特精确、30k `O24` 等价重排、CUDA 算术编解码往返比特精确）。
- **底座 `20k` 复训起点（已就绪）**：`experiments/fast_adc_v3_no_hash_1gmm/fast_adc_v3_{room,kitchen,bicycle}_s0/checkpoints/stage_ckpt_step20000.pth`（可统一从 `20k -> 35k` 做严格受控对比）。
- **硬件与磁盘**：RTX 4090 D 48GB；`/root/autodl-tmp` 剩余约 `11.8 GB`（用户暂不清理磁盘；单次实验评估后需继续清理 `stage_ckpt_step30000.pth` 以控体积）。

### 1.2 Phase 1 已落地的底座实现与实测结果（作为 Phase 2 直接基线）
- **现有前端模块**（[utils/smol_geom_context.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_geom_context.py)）：
  - `All -> All` 确定性 8-NN（双偏移 Morton 窗口 `W=32×2`，`float64` 稳定排序）。
  - **13D 无量纲局部点云几何描述子 `pos_feats`**（`L369-L434`）：二阶方向散度矩阵 `C_i`（6D：`c_xx..c_yz`）、旋转不变量 `tr(C_i^2)` 与球度 `27·det(C_i)`（2D）、一阶加权平均方向 `u_bar_i`（3D，刻画边界/角点偏心）、相对密度 `tanh(bar_ell_d - log_d_med)`（1D）、局部间距离散度 `feat_spread`（1D）。
  - **`SmolLocalPositionEncoder`**（`d=16`）：`Linear(13 -> 32) -> ReLU -> Linear(32 -> 16) -> LayerNorm(16)`，输出所有点的 **`h_pos`（16D）**。
  - **`SmolLocalGeomPredictorMLP0`**：`16 -> 32 -> 14`（末层零初始化），对 100% 高斯直接预测 `Scale`（7D：`bar_ell_d + out_mu_s`, `std_s`, `q_s`）与 `Rotation`（7D：`mu_r`, `std_r`, `q_r`）；`Feature` 暂保持全局 1-GMM 不动。
  - 30k 坐标锁定处已接入精确 `\Sigma` 不变的 `recanonicalize_rodrigues_o24`（恢复 `s0 >= s1 >= s2` 与 `v_rp ∈ [-1, 1]^3`）。
- **Phase 1 受控实测结果（`20k -> 35k`，`d=16`，`local_pos_geom` vs `v3` 无哈希 1-GMM 基线）**：

| 场景 | 方案 | PSNR (f32) | 总大小 (MB) | 总 bps | `scaling` bps | `rotation` bps | `mlp_h` | `20k->35k` | 比特精确 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **room** | `v3` 基线 | 31.933 | 2.326 | 100.10 | 17.28 | 20.09 | 107 B | 16.8 min | True |
| **room** | **Phase 1** | **31.942** | **2.284** | **98.30 (-1.80)** | **15.41 (-1.87)** | **19.97 (-0.12)** | 4,114 B | 20.1 min | True |
| **bicycle** | `v3` 基线 | 25.201 | 5.839 | 106.01 | 18.55 | 21.75 | 107 B | 12.0 min | True |
| **bicycle** | **Phase 1** | **25.212** | **5.670** | **102.94 (-3.07)** | **16.04 (-2.51)** | **21.07 (-0.68)** | 4,114 B | 14.3 min | True |

> 结论：纯位置局部编码对 `Scale` 已有显著增益（`-1.87 / -2.51 bps`），但 `Rotation` 条件标准差仅降 `1.6%~1.8%`（`r_cond_raw_ratio ≈ 0.983`），且 `L0/L1` 尚未利用**已解码邻居的真实几何属性**——这正是 Phase 2 跨层 Q-K-V 上下文要攻克的核心空间。

### 1.3 已对齐并锁定的架构与数学共识
1. **分阶段目标**：Phase 2 仍聚焦 **`Scale + Rotation`** 的跨层上下文预测（`Feature` 延后至下一阶段验证）。
2. **简化范围（已砍掉的复杂度）**：**不做**复杂的 `Rotation reference` 局部旋转参考系变换（不跑 Jacobi 特征值分解，不做 `\delta v_rp` 往返坐标变换）；改为跨层 Q-K-V 聚合后，由轻量 MLP **直接预测全局 `O24` 空间下的 `(\mu, \sigma, q)`**。
3. **保留 Q-K-V 跨层注意力的原因（目标导向）**：
   - 用户明确指出“不是越简单越好，要以当前步骤目标为依据”。
   - 本步目标是从 `K_nbr` 个已解码邻居中**筛选同表面/同结构邻居、抑制跨表面/墙角/飞点干扰**，并在放大 `K_nbr` 时不变糊；纯固定距离加权无法区分“空间近”与“同一表面”，且浪费了 Phase 1 算好的 `h_pos`。
4. **三层自适应八叉树划分（0 字节边信息，严格互斥）**：
   - 由无量纲点数阈值 `(T0, tmin)` 自适应涌现比例，编码端/解码端 100% 确定一致：
     - **`L0`（`~10%`）**：粗档 `(T0=24, tmin=3)` 代表点（三场景实测：`kitchen 10.00%`, `room 10.40%`, `bicycle 10.60%`）。
     - **`L1`（`~25%`）**：中档 `(T0=8, tmin=1)` 代表点集合差 `M_mid \ L0`（三场景 `L0 ∪ L1` 实测：`34.27%~34.91%`）。
     - **`L2`（`~65%`）**：剩余点 `All \ (L0 ∪ L1)`。
   - **因果解码顺序**：`L0`（用 Phase 1 `MLP_0`）→ `L1`（查询 `L0` 的 `K_nbr` 近邻）→ `L2`（查询 `L0 ∪ L1` 的 `K_nbr` 近邻）。
5. **训练与编码时机（参考 ContextGS 并已对齐）**：
   - `22k–30k` 每 `500` 步刷新一次拓扑/近邻缓存；`30k` 坐标提交并做 `O24` 规范化后锁定拓扑直至 `35k`；训练全程不停止上下文（训练期使用噪声/STE，编解码期使用真实量化解码值并严格按层因果传递）。
6. **已证伪/明确排除的设计**：
   - 原始三维旋转 `v_rp`、有符号 9D 旋转矩阵 `R_j`、有符号单一法向 `e_min` 均因 `D_2` 符号等价/分支跳变，**不可**直接线性加权聚合；旋转在 `Value` 中的安全表征为 **6D 符号不变对称外积** `vec_sym(e_min @ e_min^T) ∈ [-1, 1]^6`（或结合规范主轴描述）。
   - 马氏椭球距离加权已证伪（大高斯吞噬小高斯）。
   - 原始单位方向 `u_ij` 若直接进单层线性 `W_K`，会产生奇对称（`+u` 得分高则 `-u` 必为负）陷阱，破坏同平面两侧对称性。

---

## 2. Q-K-V 核心设计方案与待验证假设（Design & Hypotheses）

### 2.1 当前正在对齐的 Q-K-V 主体方案

$$Q_i = W_Q h_i^{\text{pos}}, \qquad K_{ij} = W_K [h_j^{\text{pos}}, g_{ij}], \qquad \text{logit}_{ij} = \frac{Q_i^\top K_{ij}}{\sqrt{d}} - \tau \log\frac{d_{ij}}{d_{i,1}}$$
$$\alpha_{ij} = \text{softmax}_{j \in \mathcal{N}(i)}(\text{logit}_{ij}), \qquad c_i = h_i^{\text{pos}} + W_O \sum_{j \in \mathcal{N}(i)} \alpha_{ij} V_{ij}$$

- **`Q`（已确认）**：`Q_i = W_Q h_i^pos`（`16 -> 16`），表达目标点 `i` 的局部点云几何结构。
- **`K`（最新提案，待用户确认）**：输入 `[h_j^pos (16D), g_ij (5D)]` 共 `21D`，单层线性 `Linear(21 -> 16)`（`352` 参数 / `704 B`），并叠加可学习距离先验偏置 `-\tau \log(d_{ij}/d_{i,1})`（`\tau` 初始化为 `1.0`，保证起步下限不劣于纯距离加权）。其中 **5D 旋转不变、无量纲、有界成对几何标量 `g_ij`** 为：
  1. `tanh(log(d_ij / bar_d_i))`（1D）：邻居距离相对目标局部间距的倍数；
  2. `u_ij^T C_i u_ij ∈ [0, 1]`（1D，偶对称）：复用 `pos_feats[0:6]`，判断 `j` 是否在 `i` 的局部切平面内；
  3. `u_ij · u_bar_i ∈ [-1, 1]`（1D，奇对称）：复用 `pos_feats[8:11]`，边界处区分内侧/跨空隙邻居，平滑内部自动归零；
  4. `diskness_j · |u_ij · e_min,j| ∈ [0, 1]`（1D，邻居已解码）：判断 `i` 是否落在扁平邻居 `j` 的切平面内；**门控必须用 `diskness_j = tanh(max(s_mid,j - s_min,j, 0))`**（同时屏蔽球体与细长针状体的法向噪声）；
  5. `tanh(mean(s_j) - bar_ell_d_i) ∈ (-1, 1)`（1D，邻居已解码）：识别异常巨大的背景飞点（floater）。
- **`V` 与 MLP 输出（待下一步对齐）**：
  - `V_ij` 拟包含邻居相对尺度（如 `\hat{s}_j - \bar{\ell}_{d, i}` 或 `\hat{s}_j`）、无符号旋转几何描述（6D `vec_sym(e_min,j e_min,j^T)` 等）以及必要的相对几何标量。
  - `c_i` 直接输入 2 层轻量 MLP（`16 -> 32 -> 14`，末层零初始化）输出 `(\mu, \sigma, q)`（`Scale` 均值可锚定在注意力加权邻域均值 `\sum \alpha_{ij}\hat{s}_j` 或 `bar_ell_d_i` 上做残差预测）。

### 2.2 待实验验证的核心假设（Hypotheses）
- **H1（三层密度增益）**：三层（`~10% / ~25% / ~65%`）在 `L2` 拥有 `~35%` 稠密已解码邻居池，预期较两层（`~19% / ~81%`）在 `Scale` 和 `Rotation` 码率上均更优（基于离线敏感度测算：`room` `Scale` 理论净增益 `+15%`，`bicycle` `+14%`）。
- **H2（注意力筛选 vs 固定距离加权）**：带距离先验的 Q-K-V 在墙角、细长结构（如 `bicycle` 辐条/草叶）和较大 `K_nbr`（`12/16`）下能显著抑制跨表面邻居，预期优于固定距离加权。
- **H3（邻居数 `K_nbr` 敏感性）**：用户明确提出 `K_nbr` 取值（`8` vs `12` vs `16`）应通过受控实验确定，而非拍脑袋锁定。
- **H4（已解码特征进 `K` 的净收益与梯度稳定性）**：`g_ij` 第 4、5 项引入已解码属性可识别飞点与垂直薄片，但需观察梯度回传到低层 `L0/L1` 时是正向正则还是引入扰动（必要时可对 `K` 分支内该两项做 `.detach()` 对比）。

---

## 3. 待确认信息（Pending Alignment — 按顺序逐项与用户对齐）

> 遵循“一步步对齐、不堆砌问题”的原则，当前恰好停在第 1 项等待用户答复：

1. **【当前卡点】`K` 的输入方案确认**：
   - 是否同意用上述 **3 个纯位置旋转不变标量** 替代原始 `u_ij`？
   - 是否同意将 **2 个邻居已解码兼容标量**（`diskness_j · |u_ij · e_min,j|` 与 `tanh(mean(s_j) - bar_ell_d_i)`）保留在 `K` 中？训练期对这两项是允许梯度流回低层（同 ContextGS），还是在 `K` 分支单独 `.detach()`？
2. **`V`（Value）的输入与 `Scale/Rotation` 均值锚点确认**：
   - `V` 里输入哪些特征：邻居已解码尺度（相对 `\bar{\ell}_{d,i}` 还是绝对 `\hat{s}_j`）+ 旋转用 **6D 最短轴外积 `vec_sym(e_min e_min^T)`** 还是需要补充最大轴（应对细长针状高斯）？是否需要把 `g_ij` 同步给 `V`？
   - `Scale` 预测均值 `\mu_s` 是否锚定在 **注意力共享权重聚合的邻居尺度均值** `\sum \alpha_{ij}\hat{s}_j + \Delta\mu_s`（类似 `Scale reference`），还是锚定在 `bar_ell_d_i`？
   - `Rotation` 直接预测全局 `O24` 空间的 `\mu_r, \sigma_r, q_r` 时，是否先不加参考系旋转、观察实际 `rotation bps` 降幅后再决定是否引入局部参考系？
3. **三层网络参数共享与码流组织**：
   - `L1` 与 `L2` 的 Q-K-V 与预测头：是**独立两套极小权重**（参考 ContextGS `ModuleList`，适应 `L1` 稀疏邻域 vs `L2` 稠密邻域的分布差异，每层仅增约 `~2–3 KB`），还是**共享一套权重**（加 1 bit 层级条件）？
   - 码流格式：在 `smol_attribute_codec.py` 新增 `SMOLGE03`（保留 `SMOLGE01/02` 兼容），`L0 / L1 / L2` 的 `Scale`、`Rotation` 严格按因果分层顺序编解码。
4. **实验矩阵确认（用户回复“确认执行”后启动）**：
   - 场景：优先 `room + bicycle`（从 `v3` `20k` ckpt 续训至 `35k`，每场景约 `15–20 min`）。
   - 核心消融建议：
     1. 主方案：三层 + Q-K-V（`K_nbr = 12` 或先测 `8 / 12 / 16`）；
     2. 关键对照：同三层底座下的 **固定距离加权 vs Q-K-V**（验证 H2）及 **`K_nbr` 消融**（验证 H3）。

---

## 4. 下一对话直接推进清单与约束红线

### 4.1 推进顺序
1. **先完成设计对齐**：顺着第 3 节的顺序，先请用户确认 **`K` 输入** → 再逐项对齐 **`V` 与均值锚点** → **`L1/L2` 参数共享** → **实验矩阵**。
2. **等待明确指令**：收到用户明确回复 **“确认执行”** 后，再开始代码实现与正式训练。
3. **实现与必过验证**：
   - 修改 `utils/smol_geom_context.py`（三层自适应八叉树 + 跨层确定性 Top-`K_nbr` 检索 `L1->L0`、`L2->L0∪L1` + Q-K-V 与预测模块）、`utils/smol_entropy_model.py`、`utils/smol_attribute_codec.py`（`SMOLGE03` fp16 序列化）、`utils/smol_package_codec.py`、`scripts/eval_smol_nozip.py`。
   - 严格保证编解码确定性：`allow_tf32=False`、固定分块计算、零 `atomicAdd`、编码前先做 `fp16` 权重往返再算概率、三层因果算术编解码 `torch.equal` 100% 比特精确。
   - 跑通全部 `pytest` 后，再启动 `room + bicycle` 的 `20k -> 35k` 受控实验，并与 `v3` 及 Phase 1（`local_pos_geom_p1_d16`）横向对比。

### 4.2 协作与工程红线
- **协作铁律**：未收到用户“确认执行”前，**严禁**修改业务代码或跑正式实验；沟通保持冷静克制、一次聚焦一个核心设计点、如实汇报负面结果与潜在风险。
- **方法原则**：所有超参数必须**无量纲、跨室内/室外场景通用**；拒绝盲目堆特征与黑盒参数。
- **Git 规范**：禁止未经授权向 `main` 提交/合并/推送，禁止 `force push`，禁止删除已有分支与 tags，禁止修改冻结配置 `smol_gs.yaml` / `geometry_gs_step1.yaml`；提交时使用 `-c user.name="jackie" -c user.email="1421259581@qq.com"`。
