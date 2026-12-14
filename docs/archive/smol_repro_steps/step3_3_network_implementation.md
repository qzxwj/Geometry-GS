# Step 3.3：Smol-GS 正式属性预测网络实现报告

> 本报告记录基于 [step3_1_decoder_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_1_decoder_audit.md) 与 [step3_2_decoder_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_2_decoder_design.md) 完成的 Step 3.3 独立网络模块实现与测试验证结果。本阶段仅实现网络与核心解码逻辑，**未修改 Renderer、Model、Optimizer 集成及训练入口**。

---

## 1. 新增及修改的文件

| 操作 | 文件路径 | 用途说明 |
| :--- | :--- | :--- |
| **新增** | [smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py) | 实现 `build_mlp`、`compute_viewing_information`、`normalize_quaternions_safe`、`build_augmented_feature` 与 `SmolAttributeDecoder`（包含 `mlp_opacity`, `mlp_color`, `mlp_rotation`, `mlp_scaling`, `mlp_oct`）。 |
| **新增** | [test_smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_attribute_decoder.py) | 覆盖网络结构（A）、Shape（B）、数学公式（C）、梯度流（D）、边界异常（E）及一致性（F）的 6 组单元测试，在 CPU 与 CUDA 上运行。 |
| **新增** | [step3_3_network_implementation.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_3_network_implementation.md) | 本次 Step 3.3 实现总结报告。 |
| **未修改（保留完好）** | `scene/gaussian_model.py`, `scene/smol_gaussian_model.py`, `gaussian_renderer/__init__.py`, `gaussian_renderer/smol_renderer.py`, `arguments/__init__.py`, `scene/__init__.py`, `train.py` | 保留原版 HAC++ 与 Step 2 可运行基线零改动。 |

---

## 2. 网络结构和参数量

默认配置下（`feature_dim=8`, `octree_depth=16`, `octree_embedding_dim=8`, `attribute_hidden_dim=128`, `octree_hidden_dim=64`, `mlp_num_layers=3`），派生 `octree_code_dim = 48`、`augmented_feature_dim = 20`：

| 子网络 | 层结构（`nn.Linear` 序列） | 隐藏 / 输出激活 | 外部后处理 | 实测参数量 |
| :--- | :--- | :--- | :--- | :--- |
| `mlp_opacity` | `20 -> 128 -> 128 -> 1` | `ReLU` / `Tanh` | `torch.abs(...)`（无负值剔除） | **19,329** |
| `mlp_color` | `20 -> 128 -> 128 -> 3` | `ReLU` / `Sigmoid` | 无 | **19,587** |
| `mlp_rotation` | `20 -> 128 -> 128 -> 4` | `ReLU` / `None` | `normalize_quaternions_safe(...)` | **19,716** |
| `mlp_scaling` | `20 -> 128 -> 128 -> 3` | `ReLU` / `None` | `s_ctrl * torch.sigmoid(...)` | **19,587** |
| `mlp_oct` | `48 -> 64 -> 64 -> 8` | `ReLU` / `None` | 无（`zero_placeholder` 模式显式绕过） | **7,816** |
| **总计** | — | — | — | **86,035** |

- 所有 5 个 MLP 仅使用 `nn.Linear`、`nn.ReLU(inplace=False)`、`nn.Tanh()`、`nn.Sigmoid()`，无 `BatchNorm`、`Dropout`、残差或 Attention。
- 权重初始化沿用 PyTorch 默认 Kaiming Uniform 初始化。

---

## 3. 关键代码实现

1. **网络构造（[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L22-L57)）**：`build_mlp` 按 `num_layers=3` 构造 3 层 `nn.Linear`（2 个隐藏层）与 `ReLU(inplace=False)`，支持可选输出激活。
2. **Viewing Information（[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L60-L103)）**：`compute_viewing_information` 与 `Camera.camera_center`（[cameras.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/cameras.py#L57)）同处世界坐标系，严格计算 `delta = cam_pos - xyz`、`view_distance = sqrt(sum(delta^2) + eps^2)`（$\epsilon = 10^{-6}$）与 `view_direction = delta / view_distance`，支持 `M == 0` 空输入并保持零距离下梯度有限。
3. **安全四元数归一化（[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L106-L131)）**：`normalize_quaternions_safe` 通过 `torch.where(norms < eps, fallback, raw_rotation)` 在保留常规向量可微归一化的同时，使全零或近零四元数安全回退到 `[1, 0, 0, 0]` 且不向反向图泄漏 `NaN`。
4. **Augmented Feature 拼接（[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L134-L174)）**：`build_augmented_feature` 严格校验 4 个 2D 输入张量的批量长度与设备一致性，按 Smol-GS v3 Eq. (2) 顺序拼接 `[abstract_feature, view_direction, view_distance, octree_embedding]`（`[M, 20]`）。
5. **双模式位置编码与属性解码（[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L177-L443)）**：
   - `SmolAttributeDecoder.resolve_octree_embedding` 严格隔离 `"zero_placeholder"`（直接生成 `[M, 8]` 全零张量并绕过带 bias 的 `mlp_oct`）与 `"octree_code"`（校验 `[M, 48]` 后经 `self.mlp_oct` 编码为 `[M, 8]`）；
   - `SmolAttributeDecoder.decode_attributes`（兼 `forward`）统一接收 `xyz`、`abstract_feature`、`scaling_controller`、`camera_center` 与位置编码参数，返回 `{"color", "opacity", "rotation", "scaling"}`；`return_debug=True` 时附加全 `.detach()` 的调试字典，避免持有计算图导致 GPU 显存泄漏。

---

## 4. 单元测试命令及实际结果

- **运行环境**：Python 3.8（conda 环境 `HAC++`），PyTorch `2.1.2+cu118`，CUDA GPU `NVIDIA GeForce RTX 4090`（同步覆盖 CPU 与 CUDA）。
- **测试命令 1（Step 3.3 专项单元测试）**：
  ```bash
  /home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_attribute_decoder.py -v
  ```
  **实际结果**：`Ran 6 tests in 1.499s — OK`（全部 6 组 A–F 测试通过）。
- **测试命令 2（Step 2 基线回归测试）**：
  ```bash
  /home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_representation.py tests/test_smol_renderer.py -v
  ```
  **实际结果**：`Ran 14 tests in 1.535s — OK`（14 项 Step 2 与原版 HAC++ 不回归测试全部通过）。

---

## 5. 失败测试及原因

本次运行的所有测试（共 20 项，包含 Step 3.3 新增 6 项与 Step 2 回归 14 项）**均一次性通过，无失败测试**。

---

## 6. 当前实现与论文的差异

1. **暂未接入真实 Octree Positional Encoding**：正式训练占位路径使用 `"zero_placeholder"` 显式全零 8 维嵌入（绕过 `mlp_oct`）；仅在单元测试路径中通过 `"octree_code"` 模式使用人工构造的 48 维 `{0, 1}` 输入测试 `mlp_oct`。真实 Octree 与 Morton Code 将在 Step 4 实现。
2. **沿用 Step 3.2 审定的工程假设**：
   - Table A6 `Layers = 3` 实现为 3 个 `nn.Linear` 层（2 个隐藏层）；
   - `f*` 拼接次序严格采用 Eq. (2) 的 `[f, view_dir, view_dist, oct_emb]`；
   - `_scaling_controller` 的 log-space 参数化通过 `scaling_controller_is_log=True`（或外部 `exp` 激活后传入正值）兼容；
   - `compute_viewing_information` 采用 $\epsilon = 10^{-6}$ 的 `sqrt(sq_norm + eps^2)` 平滑防除零；
   - `normalize_quaternions_safe` 在 `||q|| < 1e-8` 时回退 `[1, 0, 0, 0]`；
   - MLP 权重使用 PyTorch 默认 Kaiming Uniform 初始化。

---

## 7. Renderer 尚需适配的接口

本阶段严格保持 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) 与 [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) 未改动，后续步骤需完成以下对接：

1. **模型层接入（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py)）**：
   - 将当前分散构造的 4 个 12 维 MLP 替换为持有 `self.attribute_decoder = SmolAttributeDecoder(...)`（或保持属性代理同步），默认启用 `octree_depth=16, octree_embedding_dim=8, octree_hidden_dim=64`；
   - 在 `_build_lr_configs`、`training_setup`、`verify_optimizer_registration` 中加入 `"mlp_oct"` 参数组及 Table A5 恒定学习率 `0.008`；
   - 将 `capture`、`restore`、`save_mlp_checkpoints`、`load_mlp_checkpoints` 升级至包含 `mlp_oct` 与新超参数配置的版本，并补充 `save_ply` 兼容别名。
2. **渲染器层接入（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py)）**：
   - 替换旧 `compute_view_features` 与临时 12 维解码流程，直接调用 `SmolAttributeDecoder.decode_attributes(...)`（支持传入 `pos_encoding_mode`、`octree_code` 与 `scaling_controller_is_log`）；
   - 保持 `opacity_threshold = 0.0` 默认不过滤负 `raw_opacity`（依赖 `abs(Tanh)` 与 CUDA 光栅化器像素级 alpha 裁剪），并将 `validate_inputs` 在训练循环默认设为 `False` 以避免 GPU 同步瓶颈。
3. **CLI、场景与训练循环接入（[arguments/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py), [scene/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py), [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py)）**：
   - 增加 `smol_octree_depth`、`smol_octree_embedding_dim`、`smol_octree_hidden_dim`、`smol_pos_encoding_mode` 与 `smol_mlp_oct_lr_*` 参数；
   - 在 `train.py` 按 `--representation smol` 分发 `SmolGaussianModel` 与 `render_smol`，显式禁用 ADC、量化与编解码，同时保持默认 `--representation hac` 零回归。
