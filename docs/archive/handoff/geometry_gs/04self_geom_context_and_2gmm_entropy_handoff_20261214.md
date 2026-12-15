# Geometry-GS 研发交接文档 04：零边信息自几何上下文与 2-Component GMM 熵模型

- **生成时间**：2026-12-14
- **承接文档**：`develop_handoff/03rotation_attribution_and_ldn_stoploss_handoff_20261213.md`
- **仓库路径与分支**：`/root/autodl-tmp/Geometry-GS`，分支 `dev/geom-shape-consistency`，基线 commit `e94a738`（**当前有未提交的本地代码改动与 2 个新测试文件，未 commit**）
- **当前运行状态**：GPU（RTX 4090 D 48GB）完全空闲，无后台任务；`/root/autodl-tmp` 剩余空间 `40 GB`（45% 已用）

---

## 1. 任务背景与目标

### 1.1 研究主线与底座（`[已确认事实]`）
- **项目定位**：**Geometry-GS**，面向顶会发表的「3DGS 压缩与几何重建双向协同提升」框架。
- **底座 `e94a738`**（已在前序交接文档 02/03 中锁定）：
  1. **模块 1（单层表面紧致性）**：`--smol_opacity_reg_penalty exp_cap --smol_opacity_reg_cap_tau 0.20` + 深度方差约束 `--smol_depth_var_lambda 0.002`（15k–30k），几何误差与射线厚度较 Smol-GS v3 提升 `2×–43×`。
  2. **模块 2（显式静态几何 + 纯外观解码）**：`xyz` + 显式物理 `log_s` + $O_{24}$ 规范化古典罗德里格斯旋转 `v_rp`（3 维）+ 纯外观 3-MLP 解码器（`mlp_c, mlp_o, mlp_oct`，约 `97 KB fp16`）。三场景（`kitchen/room/bicycle`）均值较 Smol-GS v3：**体积 `-8.8%`（`4.809 → 4.388 MB`）、PSNR `+0.045 dB`、FPS `+57.3%`（`90.2 → 141.9`）**。

### 1.2 本阶段问题与新明确的北极星目标
- **本阶段探索问题（`[已确认事实]`）**：在**解码端零额外边信息**的前提下，既然显式 `(scale, rotation)` 已经优先解码，如何构建因果上下文建模与更强的概率分布模型，进一步压缩 `features.smolac`（占总码流 `26.5%–36.5%`）以及 `scales/rotations` 码流？
- **用户最新明确的核心导向（`[已确认事实]`）**：
  > **「我希望在占用体积小的时候，把 PSNR 尽可能提高。」**
  - 即优先追求**低体积区间的等体积高 PSNR（把 R-D 曲线左段向上抬）**，同时保持几何紧致性与高 FPS 不回退。
  - **具体目标体积档位（`[待确认信息]` / 待补充）**：用户尚未敲定目标体积是停留在当前 `~2.5–3.5 MB`（室内）/ `~6.5–7.0 MB`（室外）拉高 PSNR，还是压至更低档位（如室内 `1.5–2.2 MB`）。

---

## 2. 当前进展

### 2.1 代码实现（`[已确认事实]`，全部向后兼容、默认关闭、未 commit）
已修改 8 个受追踪文件 + 新增 2 个单元测试文件：

| 文件 | 变更内容 |
|---|---|
| `utils/smol_entropy_model.py` | ① 新增 $O_{24}/D_2$/圆盘自旋严格不变的自几何上下文 `compute_self_geometry_context`（9 维：`0.25 * clamp(sort_desc(log_s), -12, 6)` + `triu(tilde_Sigma)`）；② 新增 `--smol_feat_geom_ctx` 三种模式：`film`、`res_mlp`（`h2.detach()`）、`split_film`（64/64 双支路）；③ 新增全 3 流 `gmm_components ∈ {1, 2}`（`dist_params_per_channel = 3K-1`，`K=2` 时末层输出 `73` 维，`+5,418` 参数 / `+10.6 KB fp16`，带核/尾对称破缺偏置初始化 `std2_bias=+1.0, w1_bias=+0.85`），并完全支持与 `feat_geom_ctx` 组合；④ `predict_feature_entropy_parameters`（确定性分块、`allow_tf32=False`）。 |
| `utils/smol_quantization.py` | ① `prepare_compression_batch` 支持因果 Pass 1（`scale/rot`）→ `detach()` → Pass 2（`feature`），关闭时保持原有 RNG 抽样顺序不变；② `compute_gaussian_likelihood` 与 `compute_gaussian_nll_rate_loss` 原生支持 2-Component GMM 精确对称左尾 `erfc` 混合似然。 |
| `utils/smol_attribute_codec.py` | ① `build_gaussian_cdf_block` 支持 2-GMM 精确解析闭式混合 CDF（两次调用 `arithmetic.calculate_cdf` 后凸组合 + `cummax` 保单调，零新 CUDA kernel）；② `encode_attributes` / `decode_attributes` 及 bundle 接口全面透传 `mean2/std2/weight1` 与因果解码顺序。 |
| `utils/smol_package_codec.py` | `export_smol_package` / `decode_smol_package` 完整支持因果 `feat_geom_ctx` 与 2-GMM 打包及 `float16` 无损往返。 |
| `scripts/eval_smol_nozip.py` | 支持 `feat_geom_ctx` 与 `gmm_components=2` 实测编码 + 全流 bit-exact 解码往返校验（`feat_geom_ctx_bitexact_roundtrip`、`gmm_bitexact_roundtrip`）+ 2-GMM 分量分化统计（`w1, std1, std2, |mu1-mu2|`）。 |
| `utils/smol_feature_compression.py` / `utils/smol_stage_entry.py` / `train.py` | 透传 CLI 参数：`--smol_feat_geom_ctx`、`--smol_feat_geom_ctx_mode {film,res_mlp,split_film}`、`--smol_feat_geom_ctx_hidden`（默认 `32`）、`--smol_gmm_components {1,2}`（默认 `1`）。 |
| `tests/test_smol_feat_geom_ctx.py` | **9 项单元测试全通过**：$O_{24}/D_2$/圆盘自旋不变性、零初始化等价性、参数量、`film`/`res_mlp`/`split_film` 梯度隔离与 `h2.detach()` 证明、`float16` zip 打包 bit-exact 往返与 CDF SHA-256 一致性。 |
| `tests/test_smol_gmm2_entropy.py` | **4 项单元测试全通过**：参数量 `+5,418` 与对称破缺初始化、退化极限、2-GMM 似然与 CUDA 混合 CDF 误差 `< 1e-5`、全 3 流反向梯度流、纯 2-GMM 与 `2-GMM + film/res_mlp` 联合 `float16` zip 往返 bit-exact 校验。 |

### 2.2 已完成实验清单（`[已确认事实]`）
- **D1–D5 只读信息论诊断**：覆盖 3 场景（`kitchen/room/bicycle`），脚本与结果在 scratch 目录。
- **13 组完整 35k `float16` 端到端受控实验**（全部从 `e94a738` 共享 20k 断点恢复，训练 20k→35k，通过官方 `eval_smol_nozip.py` 无损校验 + 4D 几何评估 + 分面积桶 `Q_f` 诊断），保存在 `experiments/geom_feat_ctx_v1/`。

---

## 3. 关键结论与决策

### 3.1 `[已确认事实]`（全部有端到端或只读实测支撑）
1. **复杂空间邻域上下文（`L0→L1` 八叉树邻域）无效 / 负 ROI**：
   - D1（邻域几何→几何）仅 `+0.014 ~ +0.021 bps`；D4（几何亲和邻域外观→外观）叠加在 D3 之上仅 `+0.092 bps`，远低于额外头权重成本（`~25 KB ≈ 0.4–0.6 bps`）。`Binary Hash Grid` 已饱和空间平滑性，**已彻底排除**。
2. **体素内混叠是单高斯下的核心瓶颈，自几何上下文（Link 3-self：`self (log_s, tilde_Sigma) → feature`）真实有效且已定型收口**：
   - `film h=16`（`+4,512` 参数 / `+8.8 KB fp16`）在 `room` 与 `kitchen` 均达成相对 `e94a738` 的**严格 Pareto 支配**：`room` 体积 `-0.98%` 且 PSNR `+0.004 dB`，`kitchen` 体积 `-2.00%` 且 PSNR `+0.002 dB`；
   - `res_mlp h=32`（`+4,977` 参数 / `+9.7 KB fp16`，`h2.detach()`）是**护 PSNR 零干扰稳健派**：3/3 组实测 PSNR 全正（`room +0.027 dB`、`kitchen qf=0.11 +0.003 dB`、`kitchen qf=0.20 +0.034 dB`），训练仅慢 `+3.0%`；在 `room` 上 R-D 效率甚至略高于 `film h=16`，但在高混叠的 `kitchen` 上少省 `0.81 bps`（因 `h2.detach()` 阻止 `hash_grid` 学习体素内多尺度解复用编码）。
   - `split_film h=16`（把 `fc2` 从 `128` 拆成 `64/64`）证实了两件事：① `fc2` 宽度 `128` 不可削瘦（拆成 `64/64` 使 `kitchen` 三流共损失 `+0.83 bps`）；② `film` 在 `room` 上让 `scale` 微涨 `+0.10~+0.15 bps` 的根因是 1-bit `Binary Hash Grid` 的容量再分配（用 `+0.10 bps` `scale` 换 `-1.16 bps` `feat`，属正收益权衡），而非 `fc2` 冲突。
   - **决策**：Link 3-self 已摸清边界（净省 `~1%–2%`），**不再继续微调接法**；`film h=16` 与 `res_mlp h=32` 均保留在代码中，待后续大目标定型时择优留用。
3. **`Q_f` 硬天花板饱和现象已证实**：
   - 基线默认 `--smol_q_base_feature 0.11` 的步长上限为 `2 × 0.11 = 0.2200`，导致 `room` 上 `98.2%–100%`、`kitchen` 上 `90.9%–93.5%` 的高斯被顶死在上限；
   - 解锁至 `q_base_feature = 0.20`（上限 `0.40`）时，无上下文对照（`CTRL`）虽然体积降 `-6.4%`，但 PSNR 骤降 `-0.121 dB`（斜率差于调 `λ_q`）；而加上 `res_mlp h=32` 后自发涌现出面积自适应量化（`Q1` 最小高斯放粗至 `0.392`，`Q3/Q4` 大中面片收紧至 `0.345–0.357`），相对同条件 `CTRL` 同时实现**体积 `-18 KB (-0.42 bps)` + PSNR `+0.034 dB`**（等效 BD-rate `-2.5% ~ -3.4%`）。
4. **2-Component GMM 是本轮单变量压缩收益最大的突破（超越 D5 离线预估 `3×–4×`）**：
   - 纯单变量 `--smol_gmm_components 2`（仅 `+5,418` 参数 / `+10.6 KB fp16`，无几何上下文）：
     - `room`：**体积 `-131 KB / -3.98 bps / -4.95%`**（`2.653 → 2.522 MB`，较 Smol-GS v3 `-10.5%`），PSNR `32.087 → 32.081`（`-0.006 dB`），LPIPS 变优（`0.2294 → 0.2293`），训练仅慢 `+2.7%`；
     - `kitchen`：**体积 `-112 KB / -2.57 bps / -3.16%`**（`3.544 → 3.432 MB`），PSNR `31.286 → 31.262`（`-0.024 dB`），LPIPS 变优（`0.1424 → 0.1422`），几何 `rel_sigma 3.40%` 不变，训练仅慢 `+2.3%`。
   - **机理**：端到端联合训练使三条显式流全部学出真实双峰分离（`|\mu_1-\mu_2| ≈ 0.69–1.13`），尤其将此前最难压的 `rotations.smolac` 条件标准差砍半（`0.45 → 0.20–0.28`），单流暴降 `-1.05 ~ -1.32 bps`（`-7.5% ~ -9.5%`）。
   - **关于 $K$-GMM 的 $K$ 值**：并非越大越好；每增 1 个 $K$ 线性增加 `+10.6 KB` 权重税，`K=4` 时输出维数 `157 > 128` 撞隐层低秩瓶颈且增加尖峰拉扯 PSNR 的风险，甜点必在 `K=2` 或 `K=3`。
5. **速度影响（`[已确认事实]`）**：
   - 渲染 FPS：**严格 `0%` 减弱**（所有熵模型修改仅在训练和离线编解码运行）。
   - 训练耗时（`20.1k→35k`）：`2-GMM` 仅 `+2.3%–2.7%`；`res_mlp` 仅 `+3.0%–3.1%`；`film` 室内 `+4.2%–6.7%`，大点数低分辨率的 `bicycle`（`674k`）为 `+26.7%`（全程 `0→35k` 约 `+10%`）。

### 3.2 `[工作假设]`（尚未端到端验证）
1. **正交叠加假设**：D5 只读显示在 D3 自几何上下文之上再加 2-GMM，`features` 可额外多省 `+0.34 bps`；端到端联合 `2-GMM + res_mlp h=32`（或 `film h=16`）预期可叠加至 `-4 ~ -5 bps` 降幅，且 `res_mlp` 有望补回 `kitchen_gmm2` 的 `-0.024 dB`。
2. **小体积高 PSNR 四大正交杠杆**（围绕用户新目标提出，均尚未实测）：
   - **杠杆 1（零字节 `+0.000 KB`）**：Stage 4–5 全程用均匀噪声训练，从未对齐硬量化格点与 `fp16` 权重（日志可见 `kitchen` `32.5k→35k` 掉 `-0.014 ~ -0.027 dB`，`bicycle` `30k→35k` 掉 `-0.070 dB`）；冻结最终离散符号后微调 `97 KB` 外观解码器（`mlp_c, mlp_o, mlp_oct`）或末段 STE，预期可零成本回收 `+0.08 ~ +0.20 dB`。
   - **杠杆 2（小体积最大 PSNR 杠杆）**：用跨视角像素混合权重 $\sum_p w_{p,i}$ 做光度重要性剪枝，削减四条流并回投更细 `Q_f/Q_s/Q_r`，预期同小体积下 `+0.20 ~ +0.50 dB`。
   - **杠杆 3（强主线闭环）**：将已解码的 $O_{24}/D_2$ 不变几何视角特征（如 $\tilde{\Sigma}_i\mathbf{d}_i, \mathbf{d}_i^T\tilde{\Sigma}_i\mathbf{d}_i$）同时喂给渲染解码器 `mlp_c/mlp_o`（`+1~2 KB`, 每高斯 `+0 bps`），减少 `feature` 重复编码表面朝向的开销。
   - **杠杆 4（熵模型转 PSNR）**：在 `2-GMM`（+ 上下文）基础上微降 `λ_q`（如 `2e-3 → 1.3e-3~1.5e-3`），把 `-3.2% ~ -5.0%` 无损码率红利直接兑换成同体积更高 PSNR。

---

## 4. 已尝试方案与结果全表

### 4.1 D1–D5 只读信息论诊断（`e94a738` 35k，20% 留出验证集，3 场景均值纯增益）
| 诊断链路 | 3 场景均值纯增益 (bps) | 结论 |
|---|---:|---|
| D1: `L0→L1` 八叉树邻域几何 → 几何 | `scale +0.021`, `rot +0.014` | **无效，排除** |
| D2: `self scale` → `rot`（+27 邻域无增量 `+0.000`） | `+0.151` | 收益偏小，暂缓 |
| D3: `self (log_s, tilde_Sigma)` → `feature`（+27 邻域仅 `+0.009`） | **`+0.429`**（`kitchen +0.806`） | **有效，已端到端实现** |
| D4: `L0→L1` 几何亲和邻域外观 → `feature`（在 D3 之上） | `+0.092`（`kitchen +0.020`） | **负 ROI，排除** |
| D5: 2-Component GMM vs 匹配 1-Gaussian | **`+0.863`**（`s +0.220 / r +0.341 / f +0.302`；D3 之上 `f +0.343`） | **强有效，已端到端实现** |

### 4.2 全部 13 组 35k `float16` 端到端实测结果（均在 `λ_q = 2e-3`，除标注外均为 `q_base_feature = 0.11`）

#### A. `room`（参考 Smol-GS v3：`2.818 MB / 83.24 bps / 31.977 dB / 113.0 FPS`）
| 方案 | 体积 (MB) | 总 bps | `feat` | `scale` | `rot` | `mlp_h` | PSNR | SSIM | LPIPS | FPS | `rel_sigma` | 评价 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `e94a738` base | 2.653 | 80.40 | 21.27 | 12.03 | 13.89 | 2.07 | 32.087 | 0.9189 | 0.2294 | 155.0 | 8.03% | 基线 |
| `film h=32` | 2.634 (-0.73%) | 79.81 | 19.97 | 12.18 | 13.89 | 2.63 | 32.065 | 0.9187 | 0.2293 | 154.2 | 7.34% | 权重税偏大、PSNR 微降 |
| `film h=16` | 2.627 (-0.98%) | 79.62 | 20.11 | 12.13 | 13.86 | 2.38 | 32.091 | 0.9187 | 0.2294 | 153.7 | 7.49% | **严格 Pareto 胜** |
| `res_mlp h=32` | 2.640 (-0.49%) | 80.01 | 20.61 | 12.04 | 13.81 | 2.40 | **32.114** | 0.9188 | 0.2293 | **155.5** | 7.41% | **严格 Pareto 胜（PSNR 最高）** |
| `split_film h=16` | 2.633 (-0.75%) | 79.79 | 20.28 | 12.27 | 13.95 | 2.14 | 32.105 | 0.9188 | 0.2294 | 153.5 | 8.21% | `fc2` 拆瘦伤 `scale/rot` |
| **`room_gmm2` (纯 2-GMM)** | **2.522 (-4.95%)** | **76.42** | **19.20** | **11.10** | **12.57** | 2.40 | 32.081 | 0.9187 | **0.2293** | 154.6 | 8.30% | **最大单变量突破（-3.98 bps）** |

#### B. `kitchen`（参考 Smol-GS v3：`3.777 MB / 82.81 bps / 31.262 dB / 78.9 FPS`；`e94a738` `lq=5e-4`：`4.162 MB / 31.505 dB`）
| 方案 | 体积 (MB) | 总 bps | `feat` | `scale` | `rot` | `mlp_h` | PSNR | SSIM | LPIPS | FPS | `rel_sigma` | 评价 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `e94a738` base | 3.544 | 81.53 | 29.76 | 11.37 | 14.04 | 1.57 | 31.286 | 0.9217 | 0.1424 | 113.0 | 3.40% | 基线 |
| `film h=32` | 3.466 (-2.20%) | 79.74 | **27.74** | 11.20 | 14.03 | 2.00 | 31.284 | 0.9217 | 0.1424 | 114.7 | **3.39%** | 强降 `feat`，权重税 `+0.42` |
| `film h=16` | 3.473 (-2.00%) | 79.90 | 27.90 | 11.40 | 14.02 | 1.80 | 31.288 | 0.9217 | 0.1423 | 111.5 | 3.43% | **严格 Pareto 胜** |
| `res_mlp h=32` | 3.508 (-1.01%) | 80.71 | 28.93 | 11.21 | 13.96 | 1.82 | **31.289** | 0.9217 | 0.1423 | **114.9** | 3.45% | **严格 Pareto 胜** |
| `split_film h=16` | 3.486 (-1.64%) | 80.21 | 28.28 | 11.39 | 14.13 | 1.62 | 31.277 | 0.9217 | **0.1422** | 114.4 | 3.48% | `fc2` 拆瘦弱于 `film` |
| `CTRL noctx (qf=0.20)` | 3.318 (-6.38%) | 76.32 | 24.78 | 11.25 | 13.95 | 1.57 | 31.165 | 0.9205 | 0.1434 | 113.7 | 3.53% | 盲拉 `Q_f` 掉 `-0.121 dB` |
| `res_mlp h=32 (qf=0.20)` | 3.300 (-0.54% vs CTRL) | 75.91 | 24.10 | 11.26 | 13.94 | 1.82 | 31.200 (+0.034 vs CTRL) | 0.9207 | 0.1432 | 114.2 | 3.47% | **相对 CTRL 体积与 PSNR 双胜** |
| **`kitchen_gmm2` (纯 2-GMM)** | **3.432 (-3.16%)** | **78.96** | 28.17 | **11.20** | **12.99** | 1.82 | 31.262 | 0.9215 | **0.1422** | 114.7 | 3.40% | **全 3 流大降（-2.57 bps）** |

#### C. `bicycle`（参考 Smol-GS v3：`7.833 MB / 81.78 bps / 25.218 dB / 78.7 FPS`）
| 方案 | 体积 (MB) | 总 bps | `feat` | `scale` | `rot` | `mlp_h` | PSNR | SSIM | LPIPS | FPS | `rel_sigma` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `e94a738` base | 6.967 | 82.74 | 29.04 | 13.83 | 16.33 | 0.81 | 25.219 | 0.7609 | 0.2496 | 157.8 | 11.33% |
| `film h=32` | **6.917 (-0.71%)** | **82.16** | **28.01** | 14.05 | 16.34 | 1.03 | 25.195 | 0.7609 | 0.2499 | 157.3 | **10.04%** |

*(注：`bicycle` 尚未运行 `2-GMM` 与 `res_mlp` / `film h=16`。)*

---

## 5. 未解决问题与风险

1. **尚未验证的核心实验缺口（`[待确认信息]`）**：
   - `2-GMM` 在 `bicycle` 上的三场景泛化尚未实测；
   - `2-GMM + 自几何上下文`（`res_mlp h=32` 或 `film h=16`）的端到端正交叠加尚未实测（代码与 `float16` 打包单测已通过）；
   - `K = 1, 2, 3, 4` 的 1 分钟离线边际曲线尚未运行（判断 `K = 3` 是否值得尝试）；
   - 面向用户核心目标「小体积高 PSNR」的 4 个杠杆（特别是**零字节冻结符号解码器微调探针**、**`2-GMM` 略降 `λ_q` 换 PSNR**、**几何条件外观解码器**、**光度贡献度剪枝**）尚未启动实测。
2. **已知工程细节与避坑记录**：
   - `self.net[3]` 是 `nn.ReLU(inplace=True)`，涉及 `pre_h2` 必须使用非原位 `F.relu(pre_h2)`；
   - `torch.quantile` 在超过 16M 元素（如 `bicycle` `[674k, 128]`）时会报 `input tensor is too large`，诊断脚本中已改用步长切片（`[::8]`/`[::16]`）；
   - 历史遗留集成测试 `tests/test_smol_stage_training_integration.py::test_shortened_stages_transitions_events_and_losses` 偶发 CUDA `atomicAdd` 非确定性失败（独立重跑 3/3 通过，与本轮改动无关）；
   - `SmolProbabilityMLPConfig` 当 `feat_geom_ctx=False` 时会将 `feat_geom_ctx_mode` 与 `feat_geom_ctx_hidden` 规范化为默认值，确保 `from_dict(cfg.to_dict()) == cfg` 严格成立（已修复并加单测）；
   - **代码未提交**：当前工作区 8 个修改文件 + 2 个新测试文件 + `develop_handoff/02,03,04*.md` 尚未 commit，切勿未经用户确认擅自提交或丢弃改动。

---

## 6. 下一步行动（按优先级，需先与用户确认具体选择再执行）

1. **P0 — 对齐研究焦点与目标体积后，快速完成低成本高信息量探针**（二选一或按序做）：
   - **P0-a（1 分钟只读探针）**：在 `room/kitchen` 35k 数据上跑 `K = 1, 2, 3, 4` 的 GMM 离线边际曲线（扣除 `+10.6 KB × (K-1)` 权重税），一锤定音是否止步 `K = 2` 还是试 `K = 3`；
   - **P0-b（5–10 分钟零风险探针，直指「小体积高 PSNR」）**：在现有 `room_gmm2 (2.52 MB)`、`kitchen_gmm2 (3.43 MB)`、`kitchen_res_mlp_qf02 (3.30 MB)`、`bicycle` 35k ckpt 上拆解「浮点→硬量化+`fp16`」PSNR 损失，并测试**冻结全部离散符号（`+0.000 KB`）仅微调 `97 KB` 外观解码器（`mlp_c, mlp_o, mlp_oct`）**能白捡多少 dB。
2. **P1 — 熵模型正交闭环与三场景补齐**：
   - 验证 **`2-GMM + res_mlp h=32`**（或 **`2-GMM + film h=16`**）在 `room + kitchen` 上的联合叠加增益（单命令直接复用现有 runner：`--ctx-mode res_mlp --ctx-hidden 32 --gmm-components 2`）；
   - 补齐 `bicycle` 的 `2-GMM`（及最优组合）验证三场景均值；
   - 验证在最优熵模型下略降 `λ_q`（如 `2e-3 → 1.4e-3`）能否在**匹配 `e94a738` 或更小体积**下显著抬高 PSNR。
3. **P2 — 真正大幅拉高小体积 PSNR 的表示/渲染升级**（需与用户对齐后再设计）：
   - 方案 A：**显式几何赋能外观解码器**（将已解码的 $O_{24}/D_2$ 不变视角几何量 $\tilde{\Sigma}_i\mathbf{d}_i, \mathbf{d}_i^T\tilde{\Sigma}_i\mathbf{d}_i$ 喂入 `mlp_c/mlp_o`，实现「显式几何双向赋能熵解码 + 外观渲染」的统一论文故事）；
   - 方案 B：**光度贡献度剪枝（Importance-Aware Pruning）**，把低贡献高斯删掉换取四条流同步缩减，把省出字节回投给更精细的 `Q_f/Q_s/Q_r`。
4. **P3 — 代码整理与 Dev 分支提交**：待选定保留方案并清理不需要的实验变体（如 `split_film` 如弃用可决定是否保留作消融）后，经用户确认提交至 `dev/geom-shape-consistency`。

---

## 7. 重要上下文

### 7.1 关键路径与可复用资产
- **20k 共享起点与 35k 基线（`e94a738`）**：
  - `kitchen`：`experiments/geom_shape_explicit_rot_v1/kitchen_exprot_E_AB_rp_o24_q008/checkpoints/stage_ckpt_step20000.pth`；35k 基线 `.../kitchen_exprot_E_AB_rp_o24_q008_lq2e3/{checkpoints/stage_ckpt_step35000.pth, metrics/nozip_rd_eval.json}`
  - `room`：`experiments/geom_shape_explicit_rot_v1/room_exprot_E_AB_rp_o24_f8_lq2e3/{checkpoints/stage_ckpt_step{20000,35000}.pth, metrics/nozip_rd_eval.json}`
  - `bicycle`：`experiments/geom_shape_explicit_rot_v1/bicycle_exprot_E_AB_rp_o24_f8_lq2e3/{checkpoints/stage_ckpt_step{20000,35000}.pth, metrics/nozip_rd_eval.json}`
- **Smol-GS v3 复现基线评测**：`experiments/phase6_refinement/all9_final/p6_smol_base_{kitchen,room,bicycle}/metrics/nozip_rd_eval.json`
- **本轮实验产物目录**：`experiments/geom_feat_ctx_v1/`（13 个完整 35k 目录）
- **本轮只读诊断脚本与汇总（位于前序对话 scratch，可读可复用）**：
  - `/root/.gemini/antigravity/brain/4c81ef9a-3652-44cc-aedd-dae755b780e1/scratch/run_feat_geom_ctx_exp.py`（支持 `--ctx-mode {film,res_mlp,split_film}`、`--ctx-hidden`、`--no-feat-geom-ctx`、`--gmm-components {1,2}`、`--q-base-feature`）
  - `/root/.gemini/antigravity/brain/4c81ef9a-3652-44cc-aedd-dae755b780e1/scratch/diag_context_links_D1_to_D5_results.json`
  - `/root/.gemini/antigravity/brain/4c81ef9a-3652-44cc-aedd-dae755b780e1/scratch/summary_*.json`（13 份完整评测汇总）
- **Python 环境**：`/root/miniconda3/bin/python`（PyTorch `2.1.2+cu118`）

### 7.2 常用验证与实验命令
```bash
# 1. 运行本轮新增全部单元测试（13 项，约 2 秒）
/root/miniconda3/bin/python -m unittest -v tests/test_smol_gmm2_entropy.py tests/test_smol_feat_geom_ctx.py

# 2. 示例：运行 2-GMM + res_mlp h=32 联合实验（room）
/root/miniconda3/bin/python -u /root/.gemini/antigravity/brain/4c81ef9a-3652-44cc-aedd-dae755b780e1/scratch/run_feat_geom_ctx_exp.py \
  --scene room --lambda-q 0.002 --ctx-mode res_mlp --ctx-hidden 32 --gmm-components 2 \
  --start-ckpt /root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/room_exprot_E_AB_rp_o24_f8_lq2e3/checkpoints/stage_ckpt_step20000.pth \
  --base-ckpt35 /root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/room_exprot_E_AB_rp_o24_f8_lq2e3/checkpoints/stage_ckpt_step35000.pth \
  --base-nozip-json /root/autodl-tmp/Geometry-GS/experiments/geom_shape_explicit_rot_v1/room_exprot_E_AB_rp_o24_f8_lq2e3/metrics/nozip_rd_eval.json
```

### 7.3 用户偏好与硬红线（必须严格遵守）
- **沟通风格**：温和、直接、具体，重视研究主线与理论自洽；诚实汇报负结果与 R-D 权衡，不包装、不夸大；**不要同时开多条琐碎支线导致用户思路混乱，每次聚焦一个清晰问题，方案对齐并得到明确确认后再执行实验**。
- **超参原则**：所有新超参必须无量纲且跨室内/室外场景统一（严禁 per-scene 调参）。
- **可视化原则**：仅输出白底出版级 2D PNG；**严禁导出 `.ply`**。
- **已否决方向（勿重复）**：八叉树 `L0→L1` 邻域上下文（D1/D4）、`fc2` 拆瘦 64/64（`split_film`）、以及交接 02/03 否决的 `L_dn`、3B/3C 旋转一致性、自由 `xyz` 上下文、`feat_dim 8→6`、半球四元数、`surfel_2d+MLP_r`、强迫圆形盘。
- **Git 与只读红线**：严禁修改/提交/合并 `main`；严禁 `force push`；严禁删除 `main`、开发分支或 `baseline-smol-gs-repro` tag；严禁修改 `configs/rd_protocol/methods/smol_gs.yaml` 与 `geometry_gs_step1.yaml`；`/root/autodl-tmp/Geometry-GS-dev` 严格只读；如后续经用户确认需在 dev 分支提交，必须使用 `-c user.name="jackie" -c user.email="1421259581@qq.com"`。

---

## 8. 需要用户确认的事项（供下一对话开场直接对齐）

1. **目标体积工作点（待补充）**：您期望的「小体积高 PSNR」是以当前 `~2.5–3.5 MB`（室内）/ `~6.5–7.0 MB`（室外）为锚点尽量拉高 PSNR，还是希望进一步压缩到更低档位（例如室内 `1.5–2.2 MB`）？
2. **下一对话首个唯一聚焦点**：优先执行哪一项？
   - **A**：1 分钟离线探针测试 `K = 1, 2, 3, 4` GMM 边际收益曲线；
   - **B**：5–10 分钟探针测试「零字节冻结符号解码器微调（`+0.000 KB`）」在现有低体积 35k 模型上能回收多少 PSNR；
   - **C**：端到端验证 `2-GMM + res_mlp h=32`（或 `film h=16`）正交叠加，或补齐 `bicycle` 的 `2-GMM` 三场景验证；
   - **D**：直接进入「显式几何赋能外观解码器（`mlp_c/mlp_o`）」或「光度贡献度剪枝」。
3. **代码提交时机**：当前工作区的 `feat_geom_ctx` + `2-GMM` 代码是否先保持本地未提交状态，待下一轮核心实验定型后再统一整理 commit 到 `dev/geom-shape-consistency`？
