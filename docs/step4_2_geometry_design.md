# Step 4.2：坐标量化与八叉树几何模块架构设计

> **设计依据与范围声明**：本设计方案严格依据 [step4_1_geometry_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_1_geometry_audit.md) 的源码审计结论与 Smol-GS v3 原文（`https://arxiv.org/html/2512.00850v3` Section 3.1–3.3、3.6、Figure 4、Appendix A.4、B.1、B.4、B.5）制定。目前仅作架构设计评审，**未修改任何业务源码**。

---

## 0. 设计目标、技术选型与约束边界

1. **独立实现路线（来自 Step 4.1 兼容性结论）**：
   - 因 NVIDIA Kaolin SPC 在 `spc_math.h:L35-42` 硬编码 `KAOLIN_SPC_MAX_LEVELS = 15` 且使用有符号 `int16`（上限 `32,767`，在 Smol-GS 默认 `R=16` 下直接溢出，且无 Huffman 编码），本地环境亦未安装 `kaolin` 或 `bitarray`，本方案采用**独立的 PyTorch（`int64`/`uint8` GPU 向量化）+ NumPy 实现**，零外部 C++/CUDA 扩展依赖。
   - **严禁复用** HAC++ 旧路径中的 `utils/gpcc_utils.py`（其中 `calculate_morton_order` 实为线性字典序、`voxelize` 使用 `round` 与 `2^16-1` 映射且依赖 `tmc3`）及 `scene/gaussian_model.py`（`update_anchor_bound` 按 `0.8/1.2` 扩张边界）。
2. **双模式严格隔离**：
   - **Mode A（`continuous_geometry`，位置编码模式）**：保持 `_xyz` 连续可学习，仅由全局 AABB 与连续 `_xyz` 非破坏性地派生 `octree_code [N, 3R]` 送入 `mlp_oct`；绝不在普通 `forward` 中修改 `_xyz` 或删除重复体素中的高斯。
   - **Mode B（`quantized_geometry`，几何压缩模式）**：确定并冻结 AABB 与深度 $R$，量化 `_xyz`、处理体素冲突去重与 Morton 重排、构建稀疏 Occupancy Octree、生成 Canonical Huffman 二进制码流，并支持独立解码重建量化坐标与位置编码。
3. **本阶段禁止边界**：不重设属性预测 MLP、不修改 CUDA Rasterizer、不实现新 ADC/Opacity Pruning/五阶段训练/Hash Grid/Feature 算术编码、不引入学习式八叉树概率模型或 RD-Cost 自适应深度。

---

## 1. 统一几何配置与数学公式

### 1.1 `SmolGeometryConfig` 统一配置规范

所有几何维度必须由唯一配置对象 `SmolGeometryConfig` 推导，严禁在下游模块独立硬编码 `16`、`65536` 或 `48`：

```python
@dataclass(frozen=True)
class SmolGeometryConfig:
    octree_depth: int = 16              # R ∈ [1, 20]，支持论文消融 R ∈ {14, 15, 16, 17, 18}
    octree_embedding_dim: int = 8       # n_oct，默认 8（对齐 SmolAttributeDecoder）
    degenerate_eps: float = 1e-12       # 退化坐标轴零跨度保护阈值
    aabb_update_mode: str = "dynamic"   # "dynamic" | "periodic" | "frozen"（仅 Mode A 有效）
    aabb_update_interval: int = 100     # "periodic" 模式刷新间隔
    dedup_policy: str = "first"         # "first" | "nearest_center" | "max_score"（仅 Mode B 有效）

    @property
    def grid_resolution(self) -> int:
        return 1 << self.octree_depth   # 2^R，默认 65,536

    @property
    def max_voxel_index(self) -> int:
        return self.grid_resolution - 1 # 2^R - 1，默认 65,535

    @property
    def morton_code_dim(self) -> int:
        return 3 * self.octree_depth    # 3R，默认 48，严格等于 octree_code_dim
```

- **深度范围约束**：校验 `1 <= octree_depth <= 20`（覆盖默认 `16` 及 App. B.1 消融 `{14, 15, 16, 17, 18}`）。当 `R = 20` 时 $3R = 60 < 63$，全部 Morton Code 安全落在有符号 `torch.int64` 非负范围内；`R > 20` 直接抛出 `ValueError`。
- **网络权重兼容性约束**：修改 `octree_depth` 会直接改变 `mlp_oct` 首层输入维度（$R = 14/15/16/17/18 \Rightarrow \text{in\_dim} = 42/45/48/51/54$）。复用 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L668-L700) `restore()` 与 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L784-L798) `load_mlp_checkpoints()` 的配置比对与 `strict=True` 加载策略，当配置与权重不匹配时立即抛出 `ValueError`，严禁静默裁剪或补零复用不匹配的 `mlp_oct` 权重。

### 1.2 核心数学公式与量化误差上界

1. **AABB 与多层级体素边长**（Smol-GS v3 Sec. 3.1）：
   给定全部 $N$ 个 Abstract Gaussian 的世界坐标 $\mathbf{X} \in \mathbb{R}^{N \times 3}$，各向异性紧致包围盒及其跨度、第 $r$ 层（$1 \le r \le R$）体素边长向量定义为：
   $$\mathbf{x}_{\min} = \min_{i=1..N} \mathbf{x}_i \in \mathbb{R}^3, \quad \mathbf{x}_{\max} = \max_{i=1..N} \mathbf{x}_i \in \mathbb{R}^3, \quad \mathbf{e} = \mathbf{x}_{\max} - \mathbf{x}_{\min} \in \mathbb{R}_{\ge 0}^3$$
   $$\mathbf{b}_r = \frac{\mathbf{x}_{\max} - \mathbf{x}_{\min}}{2^r} = \frac{\mathbf{e}}{2^r} \in \mathbb{R}_{\ge 0}^3$$
2. **坐标量化与体素中心反量化**（Smol-GS v3 Sec. 3.1 Eq. 1 + 边界夹紧）：
   $$\mathbf{q} = \mathrm{clamp}\!\left(\left\lfloor \frac{\mathbf{x} - \mathbf{x}_{\min}}{\mathbf{b}_R} \right\rfloor,\; 0,\; 2^R - 1\right) \in \{0, 1, \dots, 2^R - 1\}^{N \times 3}$$
   $$\hat{\mathbf{x}} = \mathbf{x}_{\min} + (\mathbf{q} + 0.5) \odot \mathbf{b}_R \in \mathbb{R}^{N \times 3}$$
   （退化轴 $e_d \le \epsilon$ 时直接规定 $q_d = 0$ 且 $\hat{x}_d = x_{\min,d}$，见第 2、3 节。）
3. **理论量化误差上界**：
   对于任意位于 AABB 内的连续坐标 $\mathbf{x} \in [\mathbf{x}_{\min}, \mathbf{x}_{\max}]$：
   - 当 $x_d \in [x_{\min,d} + k b_{R,d},\; x_{\min,d} + (k+1) b_{R,d})$（$0 \le k \le 2^R - 1$）或处于右端点 $x_d = x_{\max,d}$（夹紧至 $k = 2^R - 1$）时，体素中心为 $x_{\min,d} + (k + 0.5) b_{R,d}$，故**逐轴绝对误差严格满足**：
     $$|\hat{x}_d - x_d| \le \frac{1}{2} b_{R,d} = \frac{e_d}{2^{R+1}}$$
   - **三维欧氏误差严格满足**：
     $$\|\hat{\mathbf{x}} - \mathbf{x}\|_2 \le \frac{1}{2}\|\mathbf{b}_R\|_2 = \frac{\|\mathbf{e}\|_2}{2^{R+1}}$$
   - **典型深度数值精度参考**（以单位跨度 $e_d = 1$ 及实测场景 `tandt/truck` 初始点云单轴最大跨度 $\approx 327.04$ 为例）：

| 深度 $R$ | 分辨率 $2^R$ | 单位盒最大单轴误差 $\frac{1}{2^{R+1}}$ | `truck` 场景（$e \approx 327$）最大单轴误差 | Morton 位数 $3R$ |
| :--- | :--- | :--- | :--- | :--- |
| `14` | `16,384` | `3.05e-5` | `~0.0100` | `42` |
| `15` | `32,768` | `1.53e-5` | `~0.0050` | `45` |
| **`16`（默认）** | **`65,536`** | **`7.63e-6`** | **`~0.0025`** | **`48`** |
| `17` | `131,072` | `3.81e-6` | `~0.0012` | `51` |
| `18` | `262,144` | `1.91e-6` | `~0.0006` | `54` |

4. **Morton 编码与 $3R$ 维二进制路径编码**：
   将整数索引 $\mathbf{q} = (q_x, q_y, q_z)$ 的二进制位展开为 $q_d = \sum_{k=0}^{R-1} b_{d,k} 2^k$（$b_{d,k} \in \{0, 1\}$），则整数 Morton Code $m \in [0, 8^R - 1]$ 与 $3R$ 维二进制特征 $\mathbf{f}_{oct} \in \{0, 1\}^{3R}$ 为：
   $$m = \sum_{k=0}^{R-1} \Big((b_{x,k} \ll (3k + 2)) \mid (b_{y,k} \ll (3k + 1)) \mid (b_{z,k} \ll 3k)\Big)$$
   $$\mathbf{f}_{oct}[3(r-1) : 3r] = \big[b_{x, R-r},\; b_{y, R-r},\; b_{z, R-r}\big], \quad r = 1, \dots, R$$

---

## 2. `SmolAABB` 数据结构与生命周期

### 2.1 数据结构定义（保持各向异性）

```python
@dataclass
class SmolAABB:
    xyz_min: torch.Tensor        # shape [3], dtype float32, 非可训练缓冲区/状态
    xyz_max: torch.Tensor        # shape [3], dtype float32, 与 xyz_min 同设备
    depth: int                   # R ∈ [1, 20]
    degenerate_eps: float = 1e-12
    is_frozen: bool = False      # Mode A 动态期为 False；Mode B 压缩及解码后为 True
```

派生只读属性（内部统一以 `torch.float64` 计算，防止高深度下 `float32` 24-bit 尾数舍入引发边界抖动）：
- `extent`：`[3]`，`torch.clamp_min(xyz_max_f64 - xyz_min_f64, 0.0)`（严格保持三轴各自独立空间范围，**不**取最大轴长扩展为正方体）。
- `degenerate_mask`：`[3]`，`bool`，`extent_f64 <= degenerate_eps`。
- `voxel_size`：`[3]`，`extent_f64 / float(1 << depth)`（对外提供 `float32` 视图与 `float64` 内部高精度视图）。

### 2.2 生命周期与双模式元信息分离

```mermaid
stateDiagram-v2
    [*] --> InitFromSfM: "create_from_pcd(): 计算初始全局紧致 AABB"
    InitFromSfM --> ModeA_Continuous: "continuous_geometry (位置编码模式)"
    state ModeA_Continuous {
        [*] --> UpdatePolicy
        UpdatePolicy --> Dynamic: "dynamic: 每次全局前向从全部 N 个 _xyz.detach() 重算"
        UpdatePolicy --> Periodic: "periodic: 每 K 步全局重算，步间超界 clamp"
        UpdatePolicy --> Frozen_A: "frozen: 锁定指定全局 AABB，超界 clamp"
    }
    ModeA_Continuous --> ModeB_Compressed: "显式调用 compress_geometry(): 计算并永久冻结 compressed_aabb"
    ModeB_Compressed --> BitstreamExport: "写入 .bin 头 (xyz_min, xyz_max, R) 锁定唯一空间参考"
    BitstreamExport --> BitstreamDecode: "独立解码仅读取 .bin 头恢复 compressed_aabb (is_frozen=True)"
```

**关键原则**：
1. **严格区分两套空间元信息**：训练位置编码用的 `continuous_aabb` 与最终几何压缩固化的 `compressed_aabb` 在 `SmolGaussianModel` 和 checkpoint 字典中分开存储，绝不混淆。
2. **禁止重估计 AABB**：一旦进入 `quantized_geometry` 或写出 `.bin` 码流，编码、解码、反量化与后续位置编码查询**必须**使用该唯一冻结的 `compressed_aabb`；不允许解码器或下游函数从量化后点云 $\hat{\mathbf{x}}$ 重新计算 $\min/\max$（因为 $\hat{\mathbf{x}}$ 内缩了 $0.5 \mathbf{b}_R$，重算 AABB 会导致全部网格偏移与位置编码失效）。
3. **禁止局部子集重算 AABB**：在渲染器开启 `use_prefilter=True` 时，绝不允许使用 `xyz_vis` 重新估计 AABB，必须使用全场景 $N$ 个点的全局 AABB。

### 2.3 边界、异常与序列化规范

| 异常 / 边界情况 | 处理策略 |
| :--- | :--- |
| **空输入 (`N == 0`)** | `compute_aabb(xyz)` 立即抛出 `ValueError("Cannot compute AABB from empty point cloud (N=0).")`；仅支持从已持久化 `.bin` 头（若未来存在空场景）显式构造已知 AABB。 |
| **`NaN` 或 `Inf`** | 在 `compute_aabb` 与 `quantize_coordinates` 入口校验 `torch.isfinite(xyz).all()`，失败立即抛出 `ValueError`，拒绝静默污染 AABB。 |
| **坐标轴范围为零** | 若 `xyz_max[d] - xyz_min[d] <= degenerate_eps`（如全平面合成点云或 $N=1$），设 `degenerate_mask[d] = True`；量化时该轴强制 `q[:, d] = 0`，反量化时直接返回 `xyz_min[d]`（避免 `0/0` 与无意义偏移）。 |
| **超出冻结 AABB 的坐标** | 在 `"periodic"` / `"frozen"` / 外部测试传入越界点时，`q` 经 `torch.clamp(q, 0, 2^R - 1)` 投影到合法边界体素，同时支持返回 `out_of_bounds_mask [N]` 供日志警告，不静默越界溢出 Morton 位。 |
| **dtype / device / 序列化** | 模型内部及 `.bin` 码流以 `float32` 持久化（每端 3 个 `float32`，共 `24` 字节）；支持随模型 `.to(device)` 迁徙；checkpoint 中存储 `{"xyz_min": list/tensor[3], "xyz_max": list/tensor[3], "depth": int, "is_frozen": bool}`。 |

---

## 3. 坐标量化与反量化规则

### 3.1 三类坐标张量严格区分

| 概念 | 张量名 | Shape | Dtype | 语义说明 |
| :--- | :--- | :--- | :--- | :--- |
| **原始连续坐标** | `_xyz` / `xyz` | `[N, 3]` | `float32` | `nn.Parameter`，连续世界坐标（Mode A 唯一真实参数）。 |
| **离散体素索引** | `q` / `voxel_indices` | `[N, 3]` | `int64` | 所属最深层体素整数索引，取值严格在 $[0, 2^R - 1]$。**禁止使用 `int16`/`uint8`**（`int16` 上限 `32,767 < 65,535`，无法表示 $R \ge 16$）。 |
| **反量化浮点坐标** | `xyz_hat` | `[N, 3]` | `float32` | 最深层体素中心坐标 $\hat{\mathbf{x}}$，用于 Mode B 渲染、视角计算及几何误差评估。 |

### 3.2 量化与反量化精确实现（含边界与精度保护）

1. **高精度中间计算**：为消除 `R = 16..18` 且坐标均值远大于跨度（大平移场景）时 `float32` 除法尾数误差导致的“量化 $\to$ 反量化 $\to$ 再量化”跨边界抖动，差值与 `voxel_size` 除法在 `torch.float64` 中执行：
   ```python
   xyz_f64 = xyz.to(torch.float64)
   xmin_f64 = aabb.xyz_min.to(device=xyz.device, dtype=torch.float64)
   xmax_f64 = aabb.xyz_max.to(device=xyz.device, dtype=torch.float64)
   extent_f64 = torch.clamp_min(xmax_f64 - xmin_f64, 0.0)
   deg_mask = extent_f64 <= aabb.degenerate_eps
   voxel_size_f64 = extent_f64 / float(1 << depth)
   safe_step = torch.where(deg_mask, torch.ones_like(voxel_size_f64), voxel_size_f64)

   q = torch.floor((xyz_f64 - xmin_f64) / safe_step).to(torch.int64)
   q = torch.clamp(q, min=0, max=(1 << depth) - 1)
   q = torch.where(deg_mask.unsqueeze(0), torch.zeros_like(q), q)
   ```
2. **最大边界点处理**：当 $x_d = x_{\max,d}$ 时，`(x_max[d] - x_min[d]) / b_{R,d} = 2^R`，`floor` 得到 `2^R`，经 `clamp(..., max=2^R - 1)` 准确落入最右端体素 `2^R - 1`；反量化得 $x_{\max,d} - 0.5 b_{R,d}$，误差为精确的 $0.5 b_{R,d}$。
3. **反量化体素中心重建**：
   ```python
   xyz_hat_f64 = xmin_f64 + (q.to(torch.float64) + 0.5) * voxel_size_f64
   xyz_hat_f64 = torch.where(deg_mask.unsqueeze(0), xmin_f64.unsqueeze(0).expand_as(xyz_hat_f64), xyz_hat_f64)
   xyz_hat = xyz_hat_f64.to(torch.float32)
   ```
4. **量化误差与幂等性**：`quantize_coordinates(dequantize_coordinates(q, aabb), aabb) == q` 对任意合法 $\mathbf{q} \in [0, 2^R - 1]^3$ 在 `float64` 计算及标准 `float32` 有效分辨率范围内成立（但当场景跨度极大且 $R=18$ 使 `float32` 相邻 ULP 大于半个体素宽度时，单元测试须专门检验 `float32` 反量化重算差异并记录精度极限）。

---

## 4. Morton Code 位序约定与手工验证示例

> **工程选择声明**：Smol-GS v3 Sec. 3.2 仅规定 $\mathbf{f}_{oct} \in \{0, 1\}^{3R}$ 为从粗到细每层 3 bit 的子盒路径编码（并以 $R=1$ 时 `(1, 0, 0) -> 4` 举例），未明确规定 3 bit 内部 `x/y/z` 轴次序与 8-bit Occupancy Byte 高低位顺序。本方案以下约定为**显式工程选择**（位序习惯对齐 Kaolin SPC，便于核对）。

### 4.1 统一位序规范

1. **XYZ bit 交错规则**：在每个递归深度 $r \in \{1, \dots, R\}$（对应坐标 bit 位 $k = R - r \in \{R-1, \dots, 0\}$），单层 3-bit 子节点索引定义为：
   $$\text{child\_id} = (x_{\text{bit}} \ll 2) \mid (y_{\text{bit}} \ll 1) \mid z_{\text{bit}} \in \{0, 1, \dots, 7\}$$
   即 **`x` 占最高位 (bit 2)，`y` 占中间位 (bit 1)，`z` 占最低位 (bit 0)**。
2. **最高位（MSB）与最低位（LSB）顺序**：
   - 整数 Morton Code（`torch.int64`）：第 1 层（根划分，$k = R - 1$）占最高 3 位 `bits [3R-1 : 3R-3]`；第 $R$ 层（叶子划分，$k = 0$）占最低 3 位 `bits [2 : 0]`。
   - $3R$ 维二进制特征 `octree_code`（`[N, 3R]`, `float32` in `{0.0, 1.0}`）：严格按**从粗到细（MSB-first）**排列。第 $r$ 层（$1 \le r \le R$）对应切片 `[3*(r-1) : 3*r]`，其中索引 `3*(r-1)` 为 $x_{R-r}$、`3*(r-1)+1` 为 $y_{R-r}$、`3*(r-1)+2` 为 $z_{R-r}$（直接对齐 Sec. 3.2“第 $(3r-2)$ 至 $3r$ 个元素指示第 $r$ 层子盒”）。
3. **Morton 排序定义**：按 `int64` Morton Code 数值严格升序（`torch.argsort(morton, stable=True)`），等价于从第 1 层到第 $R$ 层的路径元组 `(child_id_1, ..., child_id_R)` 字典升序。
4. **Occupancy Byte 与 `child_id` 对应关系**：在每个非空内部节点中，子节点 `child_id`（$0 \dots 7$）对应字节中的第 `child_id` 个 bit（LSB-first）：
   $$\text{occ\_byte} = \sum_{c \in \text{non\_empty\_children}} (1 \ll c) \in \{1, \dots, 255\} \subset \text{uint8}$$

### 4.2 编解码接口设计

- `voxel_to_morton(voxel_indices: Tensor[N, 3], depth: int) -> Tensor[N] (int64)`
- `morton_to_voxel(morton_codes: Tensor[N], depth: int) -> Tensor[N, 3] (int64)`
- `morton_to_binary_code(morton_codes: Tensor[N], depth: int, dtype=torch.float32) -> Tensor[N, 3*depth]`
- `binary_code_to_morton(octree_code: Tensor[N, 3*depth], depth: int) -> Tensor[N] (int64)`
- `voxel_to_binary_code(voxel_indices: Tensor[N, 3], depth: int, dtype=torch.float32) -> Tensor[N, 3*depth]`

### 4.3 独立手工计算验证示例（单测必须硬编码断言，禁止仅测互逆）

| 用例 | 输入 `q` 与深度 $R$ | 逐层推导过程（粗 $\to$ 细） | 期望 `morton` (`int64`) | 期望 `octree_code` |
| :--- | :--- | :--- | :--- | :--- |
| **Case 1**（对齐论文示例） | $R=1,\; q=(1, 0, 0)$ | $r=1$: $(1,0,0) \Rightarrow 4$ | `4` | `[1, 0, 0]` |
| **Case 2** | $R=1,\; q=(0, 1, 1)$ | $r=1$: $(0,1,1) \Rightarrow 3$ | `3` | `[0, 1, 1]` |
| **Case 3** | $R=2,\; q=(2, 1, 3)$ | 二进制 $q=(10_2, 01_2, 11_2)$：<br>$r=1$ (MSB): $(1,0,1) = 5$<br>$r=2$ (LSB): $(0,1,1) = 3$ | `5 * 8 + 3 = 43`（`0b101011`） | `[1, 0, 1, 0, 1, 1]` |
| **Case 4**（边界全满校验） | $R=2,\; q=(3, 2, 1)$ | 二进制 $q=(11_2, 10_2, 01_2)$：<br>$r=1$: $(1,1,0) = 6$<br>$r=2$: $(1,0,1) = 5$ | `6 * 8 + 5 = 53`（`0b110101`） | `[1, 1, 0, 1, 0, 1]` |
| **Case 5**（默认 $R=16$ 64-bit 高位验证） | $R=16,\; q=(65535, 0, 1)$ | 前 15 层 $r=1..15$: $(1,0,0) = 4$；<br>第 16 层: $(1,0,1) = 5$ | `0x924924924925` (`160842764667173`) | 前 45 位为 15 次 `[1,0,0]`，末 3 位 `[1,0,1]` |

---

## 5. 双模式坐标使用与梯度传播方案

### 5.1 双模式行为矩阵

| 对比维度 | 模式 A：`continuous_geometry`（位置编码模式） | 模式 B：`quantized_geometry`（几何压缩模式） |
| :--- | :--- | :--- |
| **核心目的** | 为连续训练提供真实 48 维离散八叉树位置编码，驱动 `mlp_oct`。 | 执行坐标量化、体素冲突去重、构建 Occupancy Octree 与 Huffman 码流，并支持解码渲染。 |
| **`_xyz` 参数状态** | **保持连续可学习**，严禁在普通 `forward` 中原地修改或量化 `_xyz`。 | 仅通过**显式转换接口**（非 `forward`）替换为去重且 Morton 重排后的反量化坐标 $\hat{\mathbf{x}}$。 |
| **AABB 来源** | 全局 AABB（按 `aabb_update_mode` 从全体 $N$ 点更新或锁定）。 | 冻结后的 `compressed_aabb`（来自当前编码点云或 `.bin` 文件头）。 |
| **`view_dir`, `view_dist`, `means3D`** | 全部使用连续 `_xyz`。 | 全部使用反量化坐标 $\hat{\mathbf{x}}$。 |
| **`mlp_oct` 输入 `f_oct`** | 在 `torch.no_grad()` 下由连续 `_xyz` + 全局 AABB 离散化并展开得到。 | 由 `unique_morton` 直接展开得到（与 $\hat{\mathbf{x}}$ 再量化结果一致）。 |
| **体素去重** | **禁止**（保留全部 $N$ 个高斯）。 | **启用**（每个最深层体素最多保留 1 个高斯，同步更新 `_feature`、`_scaling_controller`）。 |

### 5.2 梯度传播通路图与分析

```mermaid
flowchart LR
    XYZ["_xyz [N,3] (连续可微)"] -->|"1. 几何投影 (可微)"| RAST["GaussianRasterizer(means3D=xyz_vis)"]
    XYZ -->|"2. 视角几何 (可微)"| VIEW["compute_viewing_information -> view_dir, view_dist"]
    XYZ -.->|"3. torch.no_grad(): AABB -> floor -> Morton -> f_oct [N,48] (阻断 _xyz 梯度)"| OCT["mlp_oct (可微权重 48->64->64->8)"]
    OCT -->|"octree_emb [M,8] (对 mlp_oct 可微)"| AUG["f* [M,20]"]
    VIEW --> AUG
    FEAT["_feature [N,8] (可微)"] --> AUG
    AUG --> MLPS["4 Attribute MLPs (可微)"] --> RAST --> LOSS["Image Loss"]
```

- **位置编码模式梯度准则**：`floor`、整数转换、位运算、Morton Code 全部在 `torch.no_grad()` 下执行，属于**不可微离散索引操作**。`f_oct` 是依赖于当前空间离散位置的常量二进制特征输入，**不需要**向 `_xyz` 反向传播梯度；`_xyz` 仍通过路径 1（光栅化器 `means3D`）与路径 2（`compute_viewing_information`）获得有效梯度；`mlp_oct` 权重通过 `f_oct -> mlp_oct -> f* -> 4 属性 MLP -> 光栅化器 -> Loss` 正常接收梯度并更新。**严禁**在位置编码模式下为位运算或量化擅自添加 STE。

### 5.3 最终坐标压缩阶段（Stage 5）候选方案分析（待审查工程选择）

Smol-GS v3 Sec. 3.6 仅描述 Stage 5（30k–35k）为“所有坐标被量化并通过 Occupancy Octree 存储”，未明写优化细节。下列三种工程候选方案**留待后续 Stage 5 集成实验对比审查，不在 Step 4 擅自固化**：

| 候选方案 | 做法描述 | 优点 | 风险与代价 | 论文出处核对 |
| :--- | :--- | :--- | :--- | :--- |
| **方案 1：量化去重后冻结 `_xyz`** | 在 Stage 5 起点执行量化 + 去重，将 `_xyz` 替换为 $\hat{\mathbf{x}}$ 并设 `requires_grad=False`（或 LR=0）。 | 编码体积在 Stage 5 期间严格不变；位置编码 `f_oct` 完全静止；编解码零失配。 | 无法通过梯度把高斯微调移动到邻近更优体素。 | App. B.1 Fig. A9 预实验（对 3DGS-30k 固定量化坐标微调）与此类似，但主方法未确认。 |
| **方案 2：STE 量化微调后再最终去重** | 前向用 `x_tilde = x_hat.detach() + (x - x.detach())` 渲染并保留 `_xyz` 梯度，微调结束再做一次量化去重导出码流。 | 允许高斯在 Stage 5 跨越体素边界寻找更好几何落点。 | 跨体素迁移会改变体素冲突拓扑，与阶段末一次性去重存在微小差异，且论文全文未提 STE。 | 论文全文 **0 次**提及 STE，属于纯粹工程拓展方案。 |
| **方案 3：冻结量化坐标 + 微调网络与特征** | 量化去重后冻结 `_xyz`，仅继续训练 `_feature`、`_scaling_controller` 及 5 个 MLP（`mlp_opacity/color/rotation/scaling/oct`）以补偿离散化误差。 | 最契合“坐标确定后由抽象特征与 `MLP_oct` 吸收量化残差”的直觉，且不改变几何码流与未来 Hash 位置。 | 论文未明确此时 5 个 MLP 与特征的具体微调学习率表。 | 论文 Table A5 仅给出 30k 衰减表，未单独给出 Stage 5 微调 LR。 |

---

## 6. 体素冲突去重方案

当多个高斯量化到同一最深层体素时（即具有相同 `int64` Morton Code），仅保留 1 个高斯。

### 6.1 `VoxelDeduplicationResult` 接口设计

```python
@dataclass
class VoxelDeduplicationResult:
    unique_morton: torch.Tensor         # [N_u], int64, 严格升序
    unique_voxel_indices: torch.Tensor  # [N_u, 3], int64, 与 unique_morton 1-to-1 对齐
    keep_indices: torch.Tensor          # [N_u], int64, 原始高斯索引 (按 unique_morton 升序排列!)
    removed_indices: torch.Tensor       # [N - N_u], int64, 被剪枝的原始高斯索引
    morton_sort_order: torch.Tensor     # [N], int64, 全部 N 个点按 Morton 升序的稳定排列
    inverse_mapping: torch.Tensor       # [N], int64, 每个原始点对应的唯一叶子序号 [0, N_u-1]
    num_input: int
    num_unique: int
    num_removed: int
    max_collision_group_size: int
    policy: str
```

- **向量化冲突分组与排序流程**：
  1. 以 `(morton_code, orig_idx)` 为复合键稳定排序（因所有可用 `morton` 均 $\ge 0$，可先对 `orig_idx = arange(N)`、再对 `morton` 做 `torch.argsort(..., stable=True)`，无需自定义多键比较器）；
  2. 在 `sorted_morton` 上检测组边界：`is_group_start = cat([True, sorted_morton[1:] != sorted_morton[:-1]])`，计算 `group_ids = cumsum(is_group_start) - 1`；
  3. 按策略从每个 `group_id` 选出唯一原始索引 `keep_indices [N_u]`，此时 `keep_indices` **天然与 `unique_morton` 严格升序对齐**；
  4. 计算 `removed_indices` 与 `inverse_mapping`（按原始顺序映射到 `[0, N_u-1]`）。
- **同步重排保证**：应用去重至模型时，用同一 `keep_indices` 切片 `_feature`、`_scaling_controller`（并重置/切片优化器状态），将 `_xyz` 替换为反量化后的 `xyz_hat`（已处于 Morton 升序），保证与 `.bin` 码流独立解码后的高斯顺序 1-to-1 吻合。

### 6.2 候选保留策略对比（不宣称为论文官方策略）

| 策略名 | 挑选规则 | 确定性 | 适用阶段与优缺点 |
| :--- | :--- | :--- | :--- |
| **`"first"`（默认 Baseline）** | 冲突组内保留原始 `orig_idx` 最小者。 | 100% 确定性（稳定排序） | 零额外输入、最快、易做精确单元测试；不考虑质量差异。 |
| **`"nearest_center"`** | 保留到体素中心 $\hat{\mathbf{x}}$ 的欧氏距离平方 $\|\mathbf{x}_i - \hat{\mathbf{x}}\|_2^2$ 最小者（平局取最小 `orig_idx`）。 | 100% 确定性 | 几何量化误差最小，无需渲染相机即可运行。 |
| **`"max_score"`** | 接收外部 `scores [N]`（如参考视角的平均 opacity、视角加权贡献或 `scaling_controller` 范数），保留得分最高者（平局取最小 `orig_idx`）。 | 100% 确定性（固定 `scores`） | 适合保留视觉贡献最大的 splat；注：Smol-GS 的 opacity 依赖相机视角，无单视角外静态标量。 |

---

## 7. 稀疏 Occupancy Octree 数据结构与编解码算法

**硬性禁止**：任何函数严禁构造 $2^R \times 2^R \times 2^R$ 稠密张量或 NumPy 数组（当 $R=16$ 时，`2^48` 个布尔/字节需 `32 TB`～`281 TB` 内存）。所有结构必须基于稀疏非空节点。

### 7.1 `OccupancyOctree` 数据结构

```python
@dataclass
class OccupancyOctree:
    bfs_bytes: torch.Tensor         # [K], uint8, 每个值 ∈ {1, ..., 255}, 按层 0..R-1 BFS 排列
    depth: int                      # R
    level_node_counts: List[int]    # 长度 R，level_node_counts[l] 为深度 l (0..R-1) 的非空内部节点数
    num_leaves: int                 # N_u，等于最后一层 bfs_bytes 的置位 bit 总数
    canonical_leaf_order: str = "morton_ascending"
```

### 7.2 稀疏向量化编码（Bottom-Up，支持 CPU/GPU，复杂度 $O(R \cdot N_u)$）

输入：严格唯一且按 Morton 升序排列的 `unique_morton [N_u]`（`int64`）与深度 `R`。

1. 令 `cur = unique_morton`（长度 `N_u`）。
2. 自底向上循环 `level = R - 1` 递减至 `0`：
   - 计算父节点前缀与当前层子节点编号：`parents = cur >> 3`，`children = cur & 7`；
   - 因 `cur` 唯一且升序，相同 `parents` 必连续相邻：`is_new = cat([True, parents[1:] != parents[:-1]])`，`group_ids = cumsum(is_new) - 1`，本层父节点数 `num_parents = int(group_ids[-1].item()) + 1`；
   - 因组内 `children` 严格唯一不重复，字节掩码 OR 严格等价于算术累加：
     `level_bytes = zeros(num_parents, dtype=int32).scatter_add_(0, group_ids, 1 << children).to(torch.uint8)`；
   - 记录本层 `level_bytes`（按 Morton 父节点序，即该层的 BFS 顺序），并更新 `cur = parents[is_new]` 进入上一层。
3. 校验循环结束时 `cur.numel() == 1` 且 `cur[0] == 0`（根节点）。将记录的层列表从 `level 0` 到 `level R-1` 拼接，即得 `bfs_bytes` 与 `level_node_counts`（`level_node_counts[0] == 1`）。

### 7.3 稀疏向量化解码（Top-Down，支持仅从 BFS 流恢复，复杂度 $O(R \cdot K)$）

输入：BFS 序列 `bfs_bytes [K]`（`uint8`）与深度 `R`。

1. 初始化当前层前缀编码 `cur = torch.zeros(1, dtype=torch.int64, device=device)`，`offset = 0`，`level_node_counts = []`。
2. 自顶向下循环 `level = 0` 至 `R - 1`：
   - 令 `num_nodes = cur.shape[0]`；从 `bfs_bytes[offset : offset + num_nodes]` 切片得本层节点字节 `node_bytes`，`offset += num_nodes`；校验 `len(node_bytes) == num_nodes` 且无零字节；
   - 在 8 个子节点位 `bit_shifts = [0..7]` 上展开为 `[num_nodes, 8]` 布尔掩码：`occ_mask = ((node_bytes.to(int32).unsqueeze(-1) >> bit_shifts) & 1) != 0`；
   - 使用行主序 `pairs = torch.nonzero(occ_mask, as_tuple=False)`（`[next_count, 2]`，第 0 列 `parent_idx`，第 1 列 `child_id`）：因 `cur` 升序且对每个 `parent_idx` 依 `child_id = 0..7` 升序扫描，**输出的下一层 `cur = (cur[pairs[:, 0]] << 3) | pairs[:, 1]` 天然严格保持 Morton 升序**；
   - 记录 `level_node_counts.append(num_nodes)`。
3. 循环结束后校验 `offset == len(bfs_bytes)`（字节流恰好耗尽，无截断或冗余尾数据），输出 `unique_morton = cur` 及 `morton_to_voxel(cur, R)`。

---

## 8. Huffman 码流格式与独立解码协议

> **格式声明**：本节设计的 `.bin` 二进制封装格式为本项目的**自主工程设计**，仅保证与本仓库的编解码器自洽且仅凭 `.bin` 独立无损恢复体素，不声称与 Smol-GS 论文作者未开源的内部磁盘格式二进制兼容。

### 8.1 Canonical Huffman 编解码器（纯 Python + NumPy）

- **码表构建**：统计 `bfs_bytes`（`uint8`，实际取值仅在 `1..255`）频次 `freq[s] > 0`，得到非零符号数 `S`（$1 \le S \le 255$）：
  - 若 `S == 0`：禁止编码空字节流（$R \ge 1$ 且 $N_u \ge 1$ 时至少含根节点 1 字节）。
  - 若 `S == 1`（全树仅 1 种字节模式，如全 `1` 单叶树）：特判码长为 `1` bit，码字为 `0`（避免标准 Huffman 退化为 0 bit 无法计长）。
  - 若 `S >= 2`：以 `(freq, min_symbol, node)` 为堆键确定性构造 Huffman 树，记录每个符号的码长 `code_len[s]`（若极端偏斜超过 `64` 位可报错或限长，正常 $N \le 10^8$ 下斐波那契极限码长 $< 40$ 位）。
- **规范码（Canonical Codes）分配**：将 `(symbol, code_len)` 按 `(code_len 升序, symbol 升序)` 排列，初始化 `code = 0`、`prev_len = 0`，对每项执行 `code <<= (length - prev_len)` 后分配 `code`，再 `code += 1`。编码端和解码端只需共享排序后的 `(symbol, code_len)` 对即可重建逐比特完全一致的码字。
- **比特打包**：按 MSB-first 将变长码字连续写入字节缓冲区，最后一个未满 8 bit 的字节低位补 `0`，精确记录总有效比特数 `num_valid_bits`（从而准确区分有效末位比特与填充 `0`）。

### 8.2 `.bin` 几何码流二进制布局（Little-Endian）

| 字段名 | 类型 / 字节数 | 偏移 | 内容与校验说明 |
| :--- | :--- | :--- | :--- |
| `magic` | `8s` (`8 B`) | `0` | 固定魔数 `b"SMOLGEO1"` |
| `format_version` | `uint16` (`2 B`) | `8` | 当前为 `1` |
| `flags` | `uint16` (`2 B`) | `10` | 位序约定标识：`bit 0 = 1` 表示 `x<<2 \| y<<1 \| z` + `1<<child_id`（`flags=1`） |
| `octree_depth` | `uint8` (`1 B`) | `12` | 八叉树深度 $R \in [1, 20]$ |
| `reserved` | `3B` (`3 B`) | `13` | 保留对齐字节，写 `0x000000` |
| `xyz_min` | `3 × float32` (`12 B`) | `16` | AABB 下界 $\mathbf{x}_{\min}$ |
| `xyz_max` | `3 × float32` (`12 B`) | `28` | AABB 上界 $\mathbf{x}_{\max}$ |
| `num_leaves` | `uint64` (`8 B`) | `40` | 去重后唯一叶子高斯数量 $N_u$ |
| `num_occ_bytes` | `uint64` (`8 B`) | `48` | 原始 BFS Occupancy Bytes 总数 $K$ |
| `num_valid_bits` | `uint64` (`8 B`) | `56` | Huffman payload 中有效比特总数 |
| `payload_num_bytes` | `uint64` (`8 B`) | `64` | Huffman 压缩后载荷字节长度 $\lceil \text{num\_valid\_bits} / 8 \rceil$ |
| `crc32` | `uint32` (`4 B`) | `72` | 覆盖 `header[8:72] + huffman_table + payload` 的 `zlib.crc32` 校验和 |
| `num_huffman_symbols` | `uint16` (`2 B`) | `76` | 码表条目数 $S \in [1, 255]$（紧接在 78 字节固定头后） |
| `huffman_table` | `2 × S B` | `78` | 顺序存放 $S$ 对 `(symbol: uint8, code_len: uint8)`，至多 `510 B` |
| `payload` | `payload_num_bytes B` | `78 + 2S` | Huffman 压缩比特流字节序列 |

**真实大小统计**：由文件读写接口同时返回 `os.path.getsize(path)` 实测总字节数及明细字典：
`{"header_bytes": 78, "huffman_table_bytes": 2 * S, "payload_bytes": P, "total_bytes": 78 + 2 * S + P, "raw_occ_bytes": K, "compression_ratio": ..., "bits_per_gaussian": total_bytes * 8 / num_leaves}`。

### 8.3 独立解码校验链

`load_geometry_bitstream(path)` 仅依赖 `.bin` 文件本身：
1. 检查 `len(raw) >= 78`、`magic == b"SMOLGEO1"`、`format_version == 1`、`flags == 1`、`1 <= R <= 20`；
2. 检查 `len(raw) == 78 + 2 * S + payload_num_bytes` 且 `payload_num_bytes == ceil(num_valid_bits / 8)`；
3. 验证 `crc32`（失败立即抛出 `ValueError`）；
4. 校验 `xyz_min <= xyz_max` 且全为有限值；
5. 重建 Canonical Huffman 树并精确解码出 `num_occ_bytes` 个字节（校验恰好消耗完 `num_valid_bits` 比特，多余填充位容忍但不可越界）；
6. 调用 `decode_occupancy_octree_to_morton` 恢复唯一叶子 `unique_morton [N_u]`，校验 `len(unique_morton) == num_leaves`；
7. 经 `morton_to_voxel`、`dequantize_coordinates` 与 `morton_to_binary_code` 返回完全一致的 `q`、`xyz_hat`、`octree_code` 与 `SmolAABB(is_frozen=True)`。

---

## 9. 文件级修改计划

| 文件路径 | 操作 | 职责范围与设计要点 |
| :--- | :--- | :--- |
| `utils/smol_geometry.py` | **新增** | 实现 `SmolGeometryConfig`、`SmolAABB`、`compute_aabb`、`quantize_coordinates`、`dequantize_coordinates`、`voxel_to_morton`、`morton_to_voxel`、`morton_to_binary_code`、`binary_code_to_morton`、`voxel_to_binary_code`、`VoxelDeduplicationResult`、`deduplicate_voxels`。 |
| `utils/smol_octree_codec.py` | **新增** | 实现 `OccupancyOctree`、`build_occupancy_octree_from_morton`、`decode_occupancy_octree_to_morton`、`CanonicalHuffmanCodec`、`encode_geometry_bitstream`、`decode_geometry_bitstream`、`save_geometry_bitstream`、`load_geometry_bitstream` 及真实字节统计。 |
| `scene/smol_gaussian_model.py` | **最小修改** | 1. 新增几何状态：`geometry_mode`（`"continuous_geometry"` / `"quantized_geometry"`）、`_continuous_aabb`、`_compressed_aabb`、`_aabb_update_mode`、`_aabb_step_counter`；<br>2. 新增位置编码辅助方法 `compute_positional_octree_code()`（`torch.no_grad()`，不改 `_xyz` 不去重）；<br>3. 新增显式几何压缩方法 `compress_geometry(dedup_policy, save_path)`（量化、去重、Morton 重排 `_xyz`/`_feature`/`_scaling_controller` 及 Optimizer 对应张量状态、生成码流）与 `load_compressed_geometry(path)`；<br>4. 在 `capture()`/`restore()` 中安全兼容地扩展可选 `geometry_state` 元数据（保持对现有 `FORMAT_VERSION=3` 检查点的向后加载兼容）。 |
| `gaussian_renderer/smol_renderer.py` | **最小修改** | 在 `decode_abstract_gaussians` 中：当 `mode == "octree_code"` 且调用方未显式传入 `octree_code` 时，自动调用 `pc.compute_positional_octree_code()` 获取全局 `[N, 3R]`（基于全局 AABB，绝不在 `visible_mask` 后重算）再切片；严禁修改 `_xyz`；向结果字典附加轻量的几何模式元信息。 |
| `arguments/__init__.py` | **最小修改** | 在 `ModelParams` 新增 `smol_aabb_update_mode = "dynamic"`、`smol_aabb_update_interval = 100`、`smol_dedup_policy = "first"` 等可选参数；保持默认 `representation = "hac"` 与 Step 3 默认配置行为不变。 |
| `tests/test_smol_geometry.py` | **新增** | 几何配置、AABB、Eq. (1) 量化/反量化、手工 Morton 示例、$R=14..18$ 幂等性、体素去重策略单测。 |
| `tests/test_smol_octree_codec.py` | **新增** | 小树手工 BFS Byte 验证、大规模稀疏 Octree 编解码、Canonical Huffman 边界、`.bin` 读写与 CRC32 损坏校验单测。 |
| `tests/verify_step4_real_scene.py` | **新增** | 在 `/home/lsh/Data/xwj/data/tandt/truck` 上分别验证位置编码模式（含 `mlp_oct` 梯度更新与全局 AABB 跨视角一致性）和几何压缩模式（真实 `.bin` 大小、去重统计、独立解码还原渲染与误差）。 |
| **零修改保护边界** | **不改** | `scene/gaussian_model.py`、`gaussian_renderer/__init__.py`、`scene/smol_attribute_decoder.py`、`submodules/*`、`utils/gpcc_utils.py`、`utils/encodings.py`、`train.py`。 |

---

## 10. 单元测试与集成测试计划

1. **Suite A — 几何数学与位序单测（`tests/test_smol_geometry.py`，CPU + CUDA）**：
   - `SmolGeometryConfig` 派生维验证（$R \in \{14, 15, 16, 17, 18\}$）与非法深度（`0`, `-1`, `21`）异常拦截；
   - AABB 紧致计算、各向异性三轴独立跨度验证、退化单轴（`x_min == x_max`）零除保护、空点云与 `NaN/Inf` 异常拦截、超界点夹紧与 `out_of_bounds_mask`；
   - Eq. (1) 误差上界验证（逐轴误差 $\le 0.5 b_{R,d}$）、右边界点 $x = x_{\max}$ 夹紧至 $2^R - 1$、量化 $\to$ 反量化 $\to$ 再量化幂等性校验；
   - **手工计算示例独立断言**：硬编码验证第 4.3 节 Case 1–5（包括 $R=1, 2, 16$ 的精确 `morton` 整数与 `octree_code` 位序列）以及随机点集 CPU/CUDA 逐比特等价性；
   - 体素冲突去重验证：构造人为碰撞点云，逐一核对 `"first"`、`"nearest_center"`、`"max_score"` 返回的 `keep_indices`、`removed_indices`、`inverse_mapping`、`unique_morton` 严格升序及平局确定性。
2. **Suite B — Octree 与 Huffman 码流单测（`tests/test_smol_octree_codec.py`，CPU + CUDA）**：
   - **手工小树验证**：构造 1 点、2 点同父、8 子盒全满（root 字节 `255`）、跨分支 $R=2$ 树，手工算好精确 BFS Bytes 列表及 `level_node_counts` 并断言完全一致；
   - 规模化稀疏点云（$N = 100{,}000$，$R \in \{14, 15, 16, 17, 18\}$）Octree 编解码逐点一致性与内存监控（确认不产生稠密网格）；
   - Canonical Huffman 边界测试：单符号重复流（`S=1`）、极度偏斜流、255 满符号流、非 8 整除比特流编解码逐字节精确还原；
   - `.bin` 文件独立解码测试：写盘 $\to$ 清空全部内存状态 $\to$ 仅读 `.bin` 解码，验证 `q`、`xyz_hat`、`octree_code`、AABB 与 `R` 100% 匹配，并验证篡改魔数/版本/CRC32/截断载荷精准抛出异常。
3. **Suite C — 模型、渲染器与真实场景端到端集成验证（`tests/verify_step4_real_scene.py` + 既有单测回归）**：
   - **位置编码模式验证**：`pos_encoding_mode="octree_code"` 下完成真实场景前向+反向+Adam step，核查 `_xyz`（连续未修改）、`_feature`、`_scaling_controller`、4 属性 MLP 及 **`mlp_oct`** 全部获得有限非零梯度，且开启 `use_prefilter=True` 时跨相机 `octree_code` 与全量路径逐比特一致；
   - **几何压缩模式验证**：在 `/home/lsh/Data/xwj/data/tandt/truck` 上执行压缩、体素去重、写入 `.bin`、独立解码加载，输出去重前/后点数、冲突数、真实 `.bin` 各段字节数与总 MB / bits-per-splat、量化误差统计及渲染图 PSNR 对比；
   - **不回归验证**：重跑 Step 2/3 全部 22 项既有单元测试（`test_smol_attribute_decoder.py`、`test_smol_representation.py`、`test_smol_renderer.py`），确保 100% 通过。

---

## 11. 论文规定与工程假设对照表

| 主题 | 分类 | 内容与出处 | 说明 |
| :--- | :--- | :--- | :--- |
| **各向异性 AABB 与步长 $\mathbf{b}_r$** | **论文明确规定** | Sec. 3.1：$\mathbf{x}_{\min}, \mathbf{x}_{\max}$，$\mathbf{b}_r = (\mathbf{x}_{\max}-\mathbf{x}_{\min})/2^r$ | 严格保持各轴独立跨度，不扩展为正方体。 |
| **坐标量化与体素中心重建 Eq. (1)** | **论文明确规定** | Sec. 3.1 Eq. (1)：$\hat{\mathbf{x}} = \mathbf{b}_R \cdot \mathrm{floor}((\mathbf{x}-\mathbf{x}_{\min})/\mathbf{b}_R) + 0.5\mathbf{b}_R + \mathbf{x}_{\min}$ | 精确复现公式，补充边界夹紧与退化轴保护。 |
| **默认深度 $R=16$ 及消融范围** | **论文明确规定** | Sec. 3.1, App. A.4, App. B.1 ($R \in \{14..18\}$) | 统一由 `SmolGeometryConfig` 派生，严禁硬编码。 |
| **$3R$ 维粗到细二进制路径 $\mathbf{f}_{oct}$** | **论文明确规定** | Sec. 3.2：每层 3 bit 占 `[3r-2 : 3r]`，`(1,0,0)->4` | 精确匹配层序语义。 |
| **BFS Occupancy Byte 与 Huffman 编码** | **论文明确规定** | Sec. 3.1, Fig. 4, App. B.4 | 非空节点 8-bit 掩码按广度优先拼接后用 Huffman 压缩。 |
| **单叶单高斯（体素去重）** | **论文明确规定** | Sec. 3.1：每个最深层体素至多保留 1 个 splat | 多余 splat 剪枝。 |
| **Morton `(x<<2 \| y<<1 \| z)` 与 `1<<child_id` 位序** | **自主工程选择** | 论文未明写 3 bit 内部轴序与 Byte 高低位 | 对齐 Kaolin 位约定，并在文档与手工单测中固化。 |
| **边界 `clamp(0, 2^R-1)`、退化轴保护与 `float64` 量化计算** | **自主工程选择** | 论文未说明 $x = x_{\max}$、`x_min == x_max` 及浮点尾数处理 | 工程数值健壮性必备，消除溢出与 `NaN`。 |
| **连续训练期 AABB 更新模式 (`dynamic`/`periodic`/`frozen`)** | **自主工程选择** | 论文未说明位置编码期间 AABB 何时更新 | 通过显式参数可配置，默认基于全局 $N$ 点计算。 |
| **体素冲突保留策略 (`first`/`nearest_center`/`max_score`)** | **自主工程选择** | 论文未公开冲突时保留哪一个 splat | 默认 `"first"` 作确定性基线，另提供距离/分数策略。 |
| **Canonical Huffman 与 `SMOLGEO1` `.bin` 封装格式** | **自主工程选择** | 论文未公开 Huffman 字典构建细节与磁盘格式 | 自包含带 CRC32 独立解码，真实统计完整文件大小。 |
| **Stage 5 XYZ 冻结 / STE / 网络微调策略** | **待审查工程选择** | 论文仅在 Sec. 3.6 给出 Stage 5 区间，未公开具体优化细节 | 列出 3 种候选方案留待后续阶段实验评估，不在 Step 4 强行定死。 |
