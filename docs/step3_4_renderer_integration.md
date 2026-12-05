# Step 3.4：正式属性预测网络接入 Gaussian Renderer 验证报告

> 本报告记录将 Step 3.3 实现的正式属性预测网络 `SmolAttributeDecoder` 接入 `SmolGaussianModel` 与 `smol_renderer` 后的完整渲染链路、接口核查、单元测试结果及真实场景（`tandt/truck`）端到端验证结果。本阶段未修改 CUDA 光栅化器与原版 HAC++ 路径，未进入密度控制（ADC）、Octree 或熵编码阶段。

---

## 1. 修改文件和调用关系

| 文件路径 | 操作类型 | 核心变动与调用关系 |
| :--- | :--- | :--- |
| [arguments/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py#L68-L80) | 修改 | 更新 `ModelParams` 默认参数为 `smol_octree_depth=16`、`smol_octree_embedding_dim=8`、`smol_octree_hidden_dim=64`、`smol_pos_enc_dim=8`、`smol_pos_encoding_mode="zero_placeholder"`、`smol_validate_inputs=False`（保持默认 `representation="hac"` 不变）；`OptimizationParams` 新增 `smol_mlp_oct_lr_init=0.008` 与 `smol_mlp_oct_lr_final=0.008`。 |
| [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L22-L197) | 修改 | 移除旧 4-MLP 临时定义，实例化唯一的 `self.attribute_decoder = SmolAttributeDecoder(...)`（5 个 MLP：`mlp_opacity`, `mlp_color`, `mlp_rotation`, `mlp_scaling`, `mlp_oct`）；通过 `@property` 代理暴露各 MLP（避免在 `_modules` 重复注册）；Optimizer 扩展至 8 组（新增 `"mlp_oct"` 恒定 LR `0.008`）；升级序列化 `FORMAT_VERSION = 3` 并新增 `save_ply` 兼容别名。 |
| [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L140-L355) | 修改 | 删除旧临时解码代码与 HAC++ 式 `opacity_threshold` 前向筛选；统一调用 `pc.attribute_decoder.decode_attributes(...)` 完成视角信息、双模式位置编码（支持全局 `[N, 48]` 按 `visible_mask` 切片）、20 维 `f*` 拼接、属性预测及后处理，再送入 CUDA `GaussianRasterizer`。 |
| [test_smol_representation.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_representation.py#L120-L235) | 修改 | 同步适配 5 个 MLP（33 个参数张量）、8 组 Optimizer、`"mlp_oct"` 调度与 `FORMAT_VERSION=3`。 |
| [test_smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_renderer.py#L105-L270) | 修改 | 改用全 `False` `visible_mask` 测试 `M == 0` 空渲染；新增 `raw_opacity < 0` 不剔除与双相机直接属性响应测试、`octree_code` 模式端到端梯度测试。 |
| [verify_step3_4_real_scene.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step3_4_real_scene.py) | 新增 | 在真实 COLMAP 场景 `/home/lsh/Data/xwj/data/tandt/truck` 上执行单相机预筛对比、双相机属性视角响应与 10 步 `L1 + SSIM` 优化及梯度检查。 |
| **零修改保护边界** | 未修改 | `submodules/*`（CUDA 光栅化器）、`scene/gaussian_model.py`、`gaussian_renderer/__init__.py`、`train.py`、`scene/__init__.py`、`scene/smol_attribute_decoder.py`。 |

**核心调用链**：
`render_smol(...)` $\rightarrow$（可选 `prefilter_abstract_gaussians`）$\rightarrow$ `decode_abstract_gaussians(...)` $\rightarrow$ `pc.attribute_decoder.decode_attributes(...)` $\rightarrow$ `compute_viewing_information` + `resolve_octree_embedding` + `build_augmented_feature` + 4 属性 MLP + `normalize_quaternions_safe` + `s_ctrl * sigmoid` $\rightarrow$ `GaussianRasterizer(...)`。

---

## 2. 完整渲染数据流

```mermaid
flowchart TD
    A["SmolGaussianModel: _xyz [N,3], _feature [N,8], _scaling_controller [N,3]"] --> B["Getter: xyz [N,3], feat [N,8], s_ctrl = exp(_scaling_controller) [N,3]"]
    B --> C{"use_prefilter ?"}
    C -- "False (默认参考路径)" --> D["visible_mask = all True [N], M = N"]
    C -- "True (可选保守预筛)" --> E["prefilter_abstract_gaussians (各向同性 s_max 包络球) -> visible_mask [N], M = N_vis"]
    D & E --> F["1-to-1 索引切片: xyz_vis [M,3], feat_vis [M,8], s_ctrl_vis [M,3], rendered_to_abstract_idx [M]"]
    F --> G["compute_viewing_information: delta = x_c - xyz_vis, view_dist [M,1], view_dir [M,3]"]
    F --> H{"pos_encoding_mode ?"}
    H -- "zero_placeholder (Step 3 默认)" --> I["显式绕过 mlp_oct: octree_emb = zeros [M,8]"]
    H -- "octree_code (单元测试 / Step 4)" --> J["切片 octree_code [M,48] -> mlp_oct -> octree_emb [M,8]"]
    F & G & I & J --> K["build_augmented_feature: concat(feat_vis, view_dir, view_dist, octree_emb) -> f* [M,20]"]
    K --> L1["mlp_opacity (ReLU/Tanh) -> abs -> opacity [M,1] (无负值剔除)"]
    K --> L2["mlp_color (ReLU/Sigmoid) -> colors [M,3]"]
    K --> L3["mlp_rotation (ReLU/None) -> normalize_quaternions_safe -> rotations [M,4]"]
    K --> L4["mlp_scaling (ReLU/None) -> s_ctrl_vis * sigmoid -> scales [M,3]"]
    L1 & L2 & L3 & L4 --> M["CUDA GaussianRasterizer(means3D=xyz_vis, means2D=screenspace_points, shs=None, colors_precomp=colors, opacities=opacity, scales=scales, rotations=rotations)"]
    M --> N["rendered_image [3,H,W], radii [M], visibility_filter = radii > 0 [M], visible_abstract_idx [M_vis]"]
```

**ID 映射与维度核查**：
- `N` $\xrightarrow{\text{visible\_mask}}$ `M = num_rendered`（`rendered_to_abstract_idx [M]`，无重复且无 $N \times K$ 扩展）；
- 传入 CUDA的光栅化输入第一维严格同为 `M`：`means3D [M, 3]`、`colors_precomp [M, 3]`、`opacities [M, 1]`、`scales [M, 3]`、`rotations [M, 4]`；
- 光栅化输出 `radii [M]` $\xrightarrow{\text{radii > 0}}$ `visible_abstract_idx [M_vis]`（回指 `[0, N-1]`）。

---

## 3. 属性 Shape 及数值范围（真实场景 `tandt/truck` 实测）

测试环境：Python 3.8（`HAC++` 环境），PyTorch `2.1.2+cu118`，GPU `NVIDIA GeForce RTX 4090`；真实场景 `/home/lsh/Data/xwj/data/tandt/truck`（`resolution=2`，分辨率 `273×490`，SfM 初始点数 $N = 136{,}029$）。

### 3.1 Camera 0 全量解码属性统计（`use_prefilter=False`, `validate_inputs=True`）

| 张量 | Shape | Dtype / Device | 最小值 | 最大值 | 均值 | 有限值校验 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `means3D` | `[136029, 3]` | `float32 / cuda:0` | `-174.7284` | `152.3126` | `-0.1922` | `True` | 直接来自 `pc.get_xyz` |
| `colors` | `[136029, 3]` | `float32 / cuda:0` | `0.0042` | `0.7236` | `0.4765` | `True` | `mlp_color` (`Sigmoid`) 输出 $\in (0, 1)$ |
| `opacity` | `[136029, 1]` | `float32 / cuda:0` | `0.000255` | `0.9997` | `0.1980` | `True` | `abs(tanh(raw_opacity))` $\in [0, 1)$ |
| `scales` | `[136029, 3]` | `float32 / cuda:0` | `0.000306` | `58.7288` | `0.0569` | `True` | `get_scaling_controller * sigmoid(...)` |
| `rotations` | `[136029, 4]` | `float32 / cuda:0` | `-0.6805` | `0.8822` | `0.3847` | `True` | `normalize_quaternions_safe` 单位四元数 |

### 3.2 双相机直接属性级视角依赖性验证（固定 Gaussian 参数）

Camera 0 与 Camera 1 光心欧氏距离：$\|\mathbf{x}_{c,0} - \mathbf{x}_{c,1}\|_2 = 0.18175$：

| 属性张量 | 最大绝对差 (`max_abs_diff`) | 平均绝对差 (`mean_abs_diff`) | 结论 |
| :--- | :--- | :--- | :--- |
| `colors` | `0.0021437` | `0.0003864` | 随观察方向与距离显式变化 |
| `opacity` | `0.0075998` | `0.0033773` | 随观察方向与距离显式变化 |
| `scales` | `0.0162201` | `0.0000526` | 随观察方向与距离显式变化 |
| `rotations` | `0.1351912` | `0.0099738` | 随观察方向与距离显式变化 |

---

## 4. 可见性筛选处理方式

1. **移除 HAC++ 旧 Opacity/Offset 筛选**：已彻底移除 `raw_opacity > 0` 负值剔除、Offset Mask、Anchor 扩展及前向正阈值截断；光栅化器 `forward.cu:L430-431` 内部会在像素合成阶段自动跳过 `alpha < 1/255` 的贡献。
2. **视角依赖旋转/尺度下的保守预筛与参考路径**：
   - 由于 `rotations` 与 `scales` 均为视角条件预测值，用固定单位四元数配合各向异性 `scaling_controller` 预筛存在误删旋转大椭圆的理论风险。
   - 因此 `render_smol` 默认采用 **`use_prefilter=False`（精确参考路径）**，对全体 $N$ 个点解码并送入光栅化器（由光栅化器自身投影裁剪剔除视锥外点）。
   - 同时保留了 **`use_prefilter=True`（各向同性球保守预筛）**：使用 $\max_d s_d$ 构造旋转无关包络球调用 `rasterizer.visible_filter`。在真实场景 `tandt/truck` 上实测对比结果如下：

| 模式 | 进入解码器点数 `M` | 光栅化可见点数 (`radii > 0`) | 渲染图最大绝对误差 | 前向耗时（含校验） | 峰值显存 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `use_prefilter=False`（精确参考） | `136,029` | `106,505` | 基准 | `100.372 ms` | `522.82 MB` |
| `use_prefilter=True`（保守球预筛） | `107,233` | `106,505` | **`0.0`**（零误差） | `10.463 ms` | `501.81 MB` |

可见保守包络球预筛与全量参考路径光栅化可见点数完全一致（`106,505`），图像最大差为 `0.0`，且在此场景下将前向耗时从 `100.372 ms` 降至 `10.463 ms`（约 9.6 倍加速）。

---

## 5. 梯度验证结果

### 5.1 单元测试全集结果

执行命令：
```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_attribute_decoder.py tests/test_smol_representation.py tests/test_smol_renderer.py -v
```
结果：**`Ran 22 tests in 2.423s — OK`**（全部通过，覆盖 6 项网络单测、8 项表示/序列化/HAC++ 不回归测试、8 项渲染器测试含 `raw_opacity < 0` 反向传播、双模式位置编码梯度与双相机直接属性对比）。

### 5.2 真实场景 `tandt/truck` 反向传播与 10 步优化结果

执行命令：
```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python tests/verify_step3_4_real_scene.py
```

1. **Step 1 反向传播梯度实测**：

| 参数 / 模块 | 存在有效梯度 | 全部有限无 `NaN/Inf` | 梯度 L2 范数 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `_xyz` | `True` | `True` | `0.008458` | 正常 |
| `_feature` | `True` | `True` | `0.002488` | 正常 |
| `_scaling_controller` | `True` | `True` | `0.011368` | 正常 |
| `mlp_opacity` | `True`（全部张量） | `True` | `1.155093` | 正常 |
| `mlp_color` | `True`（全部张量） | `True` | `0.336642` | 正常 |
| `mlp_rotation` | `True`（全部张量） | `True` | `0.829740` | 正常 |
| `mlp_scaling` | `True`（全部张量） | `True` | `0.313332` | 正常 |
| `mlp_oct` | `False`（全部 `.grad is None`） | — | `0.0` | `zero_placeholder` 模式下预期绕过 |

2. **10 步重建 Loss（`0.8 * L1 + 0.2 * (1 - SSIM)`，交替 Camera 0 / Camera 1）**：
   - Step 1 (`cam0`): `0.324739` $\to$ Step 3 (`cam0`): `0.279307` $\to$ Step 5 (`cam0`): `0.277599` $\to$ Step 7 (`cam0`): `0.271407` $\to$ Step 9 (`cam0`): `0.261730`
   - Step 2 (`cam1`): `0.290653` $\to$ Step 4 (`cam1`): `0.289331` $\to$ Step 6 (`cam1`): `0.284537` $\to$ Step 8 (`cam1`): `0.277542` $\to$ Step 10 (`cam1`): `0.266796`
   - 同视角渲染 Loss 稳定单调下降且全程无 `NaN`/`Inf`。

---

## 6. 实际渲染结果路径

真实场景 `tandt/truck` 渲染输出位于 [outputs/step3_4_verify/](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_4_verify/)：
- [cam0_gt.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_4_verify/cam0_gt.png)（Camera 0 真值图）
- [cam0_step01.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_4_verify/cam0_step01.png)（Camera 0 Step 1 初始渲染图）
- [cam0_step10.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_4_verify/cam0_step10.png)（Camera 0 经 10 步优化后渲染图）
- [cam1_gt.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_4_verify/cam1_gt.png)（Camera 1 真值图）
- [cam1_step01.png](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_4_verify/cam1_step01.png)（Camera 1 Step 1 渲染图）

---

## 7. 当前存在的性能及正确性问题

1. **全量参考路径（`use_prefilter=False`）的计算开销**：在 13.6 万点 `truck` 场景上全量解码 5 组属性耗费 `100.372 ms`（含 `validate_inputs=True` 同步），比开启保守球预筛（`10.463 ms`）慢约 9.6 倍；后续在大规模场景（上百万点）正式训练时，`use_prefilter=False` 将产生显著的 MLP 前向计算和激活显存开销，需在性能与保守性之间按配置权衡（例如开启 `use_prefilter=True` 搭配 `validate_inputs=False`）。
2. **`train.py` 主训练脚本尚未接通 `--representation smol`**：按本阶段最小边界约束，`train.py` 与 `scene/__init__.py` 仍保持原版 HAC++ 流程，正式渲染链路目前通过 `render_smol` 与真实场景脚本 `tests/verify_step3_4_real_scene.py` 驱动，将在后续 Step 3.5（训练循环与序列化接入）接通。
3. **尚未接入真实 Octree 位置编码**：当前正式渲染验证运行在 `zero_placeholder` 模式下，`mlp_oct` 未收到训练梯度；真实八叉树划分与 Morton Code 将在 Step 4 实现。
4. **未实现密度控制（ADC）与量化压缩**：当前点云数固定为 SfM 初始点数（`136,029`），属于预期阶段边界。
