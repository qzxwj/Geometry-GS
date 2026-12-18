# Geometry-GS

**Geometry-GS** is a geometry-explicit, surface-compact 3D Gaussian Splatting compression framework. Static 3D geometry (positions, physical scales, rotations) is stored explicitly and entropy-coded, while view-dependent appearance is decoded from compact abstract features.

> **Core Innovations**
> 1. **Explicit Physical Scale Decoupling** — removes the view-dependent `MLP_s` and directly entropy-codes physical log-scales (`--no_use_mlp_scaling`, `q_base_scaling=0.04`).
> 2. **Explicit Static Rotation Decoupling + $O_{24}$ Rodrigues Coding** — removes the view-dependent `MLP_r` (`--use_explicit_rotation`), canonicalizes 3D orientations under octahedral $O_{24}$ symmetry (`--rotation_canon_domain o24`), and entropy-codes 3D Classical Rodrigues Parameters (`v_rp`, `q_base_rotation=0.08`, `rate_loss_ref_channels=11`).
> 3. **Single-Layer Surface Compactness along Rays** — capped exponential opacity regularization (`--opacity_reg_penalty exp_cap --opacity_reg_cap_tau 0.20`) paired with differentiable edge-aware log-depth ray variance regularization (`--depth_var_lambda 0.002`, steps `15k–30k`).
> 4. **Hierarchical Geometric Entropy Context (GMKC)** — a 3-level causal hierarchical context model (`--entropy_context_mode hier_geom`) whose cross-layer blocks weight decoded neighbors with a Gaussian Mahalanobis kernel (`--cross_attn_mode maha_kernel`), optionally extended to appearance features (`--hier_feature_context`) and to rotations coded in a deterministic local reference frame (`--hier_local_rot_frame`). Strided Context Update (`--entropy_update_interval`) amortizes context cost during training.
> 5. **Exact CUDA $D_{L1}$ Compaction Pruning + Rate Budget Reallocation** — a standalone read-only CUDA leave-one-out photometric $L_1$ distortion kernel (`csrc/importance_scorer.cu`) with a **scene-unified threshold** (`--stage3_prune_mode d_l1_abs --stage3_d1_threshold 9e-8`) during Stage 3 compaction, eliminating per-scene opacity threshold tuning and reallocating saved bits to finer attribute quantization (`lambda_q`).

---

## Table of Contents

- [1. Architecture](#1-architecture)
- [2. Environment & Installation](#2-environment--installation)
- [3. Dataset Preparation](#3-dataset-preparation)
- [4. Running Geometry-GS](#4-running-geometry-gs)
- [5. Converting Legacy Checkpoints](#5-converting-legacy-checkpoints)
- [6. Archived Results (Mip-NeRF 360)](#6-archived-results-mip-nerf-360)
- [7. Repository Structure](#7-repository-structure)
- [8. Testing](#8-testing)
- [9. License & Acknowledgments](#9-license--acknowledgments)

---

## 1. Architecture

Geometry-GS trains in 35,000 steps across 5 stages (`Warmup 0–500` → `Densification 500–15k` → `Compaction 15k–20k` → `Feature & Geometry Entropy Compression 20k–30k` → `Octree Coordinate Compression 30k–35k`) and is evaluated on exact in-memory bitstreams:

| # | Innovation | Key Modules | Key Configuration (`geometry_gs.yaml` / `train.py`) |
|---|---|---|---|
| **1** | Explicit Physical Scale Decoupling | `scene/gaussian_model.py`, `scene/attribute_decoder.py` | `--no_use_mlp_scaling`, `scale_param_mode=unordered_log`, `q_base_scaling=0.04` |
| **2** | Explicit Static Rotation + $O_{24}$ Rodrigues Coding | `scene/gaussian_model.py`, `utils/quantization.py`, `utils/canonicalization.py` | `--use_explicit_rotation`, `rotation_canon_domain=o24`, `q_base_rotation=0.08`, `rate_loss_ref_channels=11` |
| **3** | Single-Layer Surface Compactness | `utils/adc.py`, `utils/depth_compactness.py` | `opacity_reg_penalty=exp_cap`, `opacity_reg_cap_tau=0.20`, `depth_var_lambda=0.002` (`15k–30k`) |
| **4** | Hierarchical Geometric Entropy Context (GMKC) | `utils/geom_context.py`, `utils/entropy_model.py`, `utils/attribute_codec.py` | `entropy_context_mode=hier_geom`, `--cross_k`, `--cross_attn_mode`, `--hier_feature_context`, `--hier_local_rot_frame`, `--entropy_update_interval` |
| **5** | Exact CUDA $D_{L1}$ Pruning + Rate Budget Reallocation | `csrc/importance_scorer.cu`, `utils/importance_cuda.py`, `utils/stage3_pruning.py` | `stage3_prune_mode=d_l1_abs`, `stage3_d1_threshold=9e-8`, `lambda_q=5e-4` (`geometry_base`) / `2e-3` (`geometry_compact`) |

Because static scales and rotations do not pass through per-view MLPs at inference time, rendering only decodes opacity and color per view.

### Bitstream formats

| Stream | File in `.zip` package | Magic (8 bytes) | Module |
|---|---|---|---|
| Occupancy octree + canonical Huffman geometry | `geometry.octree` | `GGSOCTRE` | `utils/octree_codec.py` |
| Arithmetic-coded attributes (features / scales / rotations) | `features.attr`, `scales.attr`, `rotations.attr` | `GGSATTRC` | `utils/attribute_codec.py` |
| Hierarchical level container (L0 / L1 / L2 payloads) | inside `*.attr` | `GGSLEVEL` | `utils/attribute_codec.py` |
| Serialized entropy context parameters | `mlp_h.pt` | `GGSENTPM` | `utils/attribute_codec.py` |
| Standalone binary AABB record (`AABB.to_bytes`) | — | `GGSAABB_` | `utils/geometry.py` |

Each header also carries an integer format version field.

---

## 2. Environment & Installation

Verified environment:
- **OS**: Ubuntu Linux (`x86_64`)
- **GPU / CUDA**: NVIDIA RTX 4090 D (24 GB), CUDA 11.8
- **Python / PyTorch**: Python `3.10.8`, `PyTorch 2.1.2+cu118`, `torchvision 0.16.2+cu118`

### 2.1 Create Environment

```bash
git clone git@github.com:qzxwj/Geometry-GS.git
cd Geometry-GS

conda env create -f environment.yml
conda activate geometry_gs
```

Or install into an existing Python 3.10 + CUDA 11.8 environment:

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 2.2 Build Local CUDA Extensions

```bash
cd submodules
unzip -q diff-gaussian-rasterization.zip
unzip -q simple-knn.zip
unzip -q arithmetic.zip
cd ..

pip install --no-build-isolation submodules/diff-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn
pip install --no-build-isolation submodules/arithmetic
```

> **CUDA $D_{L1}$ scorer**: [`csrc/importance_scorer.cu`](csrc/importance_scorer.cu) is compiled automatically via `torch.utils.cpp_extension` JIT on first use (cached under `build/importance_cuda/`, ignored by Git). Only `nvcc` is required.

### 2.3 Verify Installation

```bash
python -m utils.rd_experiment_manager validate
```

Confirm `"status": "valid"` in the JSON output.

---

## 3. Dataset Preparation

Place datasets under `data/` (ignored by Git):

```text
data/
├── mipnerf360/
│   ├── garden/    (images_4/, sparse/0/)
│   ├── bicycle/   (images_4/, sparse/0/)
│   ├── stump/     (images_4/, sparse/0/)
│   ├── flowers/   (images_4/, sparse/0/)
│   ├── treehill/  (images_4/, sparse/0/)
│   ├── kitchen/   (images_2/, sparse/0/)
│   ├── room/      (images_2/, sparse/0/)
│   ├── bonsai/    (images_2/, sparse/0/)
│   └── counter/   (images_2/, sparse/0/)
├── tandt/         (truck, train)
└── blending/      (drjohnson, playroom)
```

- **Mip-NeRF 360**: [jonbarron.info/mipnerf360](https://jonbarron.info/mipnerf360/) — outdoor scenes use `images_4` (`-r 1`), indoor scenes use `images_2` (`-r 1`), test split `llffhold=8` (`idx % 8 == 0`).
- **Tanks & Temples / Deep Blending**: [`tandt_db.zip`](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip).

---

## 4. Running Geometry-GS

Rate points are defined in [`configs/rd_protocol/methods/geometry_gs.yaml`](configs/rd_protocol/methods/geometry_gs.yaml):
- `geometry_base` *(default)*: all 5 innovations, unified `d_l1_abs=9e-8`, `lambda_q=5e-4`.
- `geometry_compact`: stronger quantization (`lambda_q=2e-3`) for ultra-compact bitstreams.
- `geometry_hq`: gentler unified pruning (`d_l1_abs=6e-8`, `lambda_q=5e-4`) for higher PSNR.

> The RD manager currently forwards `entropy_context_mode` but not the remaining GMKC flags (`--cross_k`, `--cross_attn_mode`, `--pos_hidden_dim`, `--hier_feature_context`, `--hier_local_rot_frame`, `--entropy_update_interval`, `--entropy_dense_warmup_steps`); pass them to `train.py` directly when reproducing GMKC experiments.

### 4.1 Preview Resolved Command (Dry-Run)

```bash
python -m utils.rd_experiment_manager plan \
  --method geometry_gs \
  --dataset mipnerf360 \
  --scenes kitchen room bicycle \
  --rate-points geometry_base
```

### 4.2 Batch Mip-NeRF 360 Training + Exact Bitstream Evaluation

```bash
# Core 3 scenes (kitchen, room, bicycle) — resumable, skips completed runs
python scripts/run_mipnerf360_geometry_gs.py \
  --scenes kitchen room bicycle \
  --rate-point geometry_base \
  --output-root experiments/geometry_gs_mipnerf360

# All 9 Mip-NeRF 360 scenes
python scripts/run_mipnerf360_geometry_gs.py \
  --rate-point geometry_base \
  --output-root experiments/geometry_gs_mipnerf360
```

Outputs `geometry_gs_mipnerf360_summary.json`, `geometry_gs_mipnerf360_table.csv`, and per-scene iteration curves `training_curves/<scene>_training_curve.csv` (recording `iteration`, `stage`, losses, `train_psnr`, `test_psnr`, `num_gaussians`, and `total_train_time_sec`) under `--output-root`.

### 4.3 Single-Scene Training & Evaluation

```bash
# 1. Train Geometry-GS on a single scene (e.g. room)
python -m utils.rd_experiment_manager run \
  --method geometry_gs \
  --dataset mipnerf360 \
  --scene room \
  --rate-point geometry_base \
  --output-root experiments/geometry_gs_single

# 2. Evaluate exact in-memory bitstream size + float16 hard-quantized rendering + dual LPIPS + FPS
python scripts/eval_geometry_gs.py \
  --ckpt-path experiments/geometry_gs_single/<exp_id>/checkpoints/stage_ckpt_step35000.pth \
  --source-path data/mipnerf360/room \
  --images images_2 \
  --resolution 1 \
  --mlp-dtype float16 \
  --out-json experiments/geometry_gs_single/<exp_id>/metrics/nozip_rd_eval.json
```

`train.py` can also be invoked directly with `--representation geometry_gs`; see `python train.py --help` for all flags. Resume from a stage checkpoint with `--start_checkpoint <path>`.

---

## 5. Converting Legacy Checkpoints

Stage checkpoints written before the repository renaming embed old format identifiers. Convert them once (tensors and numeric state are copied unchanged; the source file is never overwritten):

```bash
python scripts/convert_legacy_checkpoint.py \
  --in  <old_run>/checkpoints/stage_ckpt_step20000.pth \
  --out <new_run>/checkpoints/stage_ckpt_step20000.pth
```

Command lines and `cfg_args` from older runs must be updated to the current flag names; the mapping rules are documented in the converter's docstring.

---

## 6. Archived Results (Mip-NeRF 360)

Archived summary of the `geometry_base` preset (end-to-end 0→35k, `seed=0`, single RTX 4090 D): [`results/geometry_gs_mipnerf360/core3_geometry_base_table.csv`](results/geometry_gs_mipnerf360/core3_geometry_base_table.csv) and [`results/geometry_gs_mipnerf360/core3_geometry_base_summary.json`](results/geometry_gs_mipnerf360/core3_geometry_base_summary.json). Metrics come from the exact in-memory bitstream + `float16` hard-quantized evaluator (`scripts/eval_geometry_gs.py`).

> These numbers were produced with the earlier 2-component GMM entropy model (`gmm_components=2` column in the CSV). The current GMKC hierarchical context (Innovation 4) has not yet been re-benchmarked on all three scenes.

| Scene | Gaussians `N` | Size (MB) | `bps` | PSNR (`f32`) | SSIM (`f32`) | Inria-LPIPS (`norm=F`) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `kitchen` | 269,204 | 3.325 | 98.81 | 31.3612 | 0.9195 | 0.1483 | 109.08 |
| `room` | 177,283 | 2.235 | 100.86 | 31.9188 | 0.9128 | 0.2456 | 140.18 |
| `bicycle` | 383,633 | 4.838 | 100.88 | 25.1032 | 0.7329 | 0.2966 | 163.18 |
| **3-Scene Mean** | **276,707** | **3.466** | **100.18** | **29.4611** | **0.8551** | **0.2302** | **137.48** |

---

## 7. Repository Structure

```text
Geometry-GS/
├── README.md
├── LICENSE.md                         # License (derived from 3D-GS)
├── environment.yml / requirements.txt # Conda & pip dependencies
├── train.py                           # Training entry (--representation geometry_gs)
├── arguments/                         # ModelParams, OptimizationParams, PipelineParams
├── configs/rd_protocol/
│   ├── protocol.yaml                  # Shared RD evaluation & accounting protocol
│   ├── datasets.yaml                  # Dataset paths, resolution & outdoor/indoor profiles
│   └── methods/geometry_gs.yaml       # Geometry-GS rate points (all 5 innovations)
├── csrc/
│   └── importance_scorer.cu           # Read-only CUDA exact D_L1 leave-one-out kernel
├── scene/
│   ├── gaussian_model.py              # Explicit-geometry abstract Gaussian model
│   ├── attribute_decoder.py           # Appearance & octree PE decoder MLPs
│   └── cameras.py / colmap_loader.py / dataset_readers.py
├── gaussian_renderer/
│   └── renderer.py                    # Differentiable rasterizer wrapper (render, render_explicit)
├── utils/
│   ├── stage_entry.py                 # 5-stage runner, checkpointing & manifest logging
│   ├── stage_scheduler.py             # Stage boundaries, LR schedule, StageTrainer
│   ├── adc.py                         # Densification, pruning & opacity regularization
│   ├── depth_compactness.py           # Edge-aware ray log-depth variance compactness loss
│   ├── canonicalization.py            # Sigma-invariant scale/rotation canonicalization
│   ├── stage3_pruning.py              # Unified Stage 3 exact CUDA D_L1 compaction pruner
│   ├── importance_cuda.py             # JIT loader & exact D_L1 scoring wrapper
│   ├── geom_context.py                # Hierarchical geometric context (GMKC, local frames)
│   ├── entropy_model.py               # Entropy context model (MLP_h)
│   ├── quantization.py                # Uniform-noise / hard quantization & NLL rate loss
│   ├── feature_compression.py         # Stage 4 compression hooks
│   ├── coordinate_compression.py      # Stage 5 coordinate quantization hooks
│   ├── geometry.py / dedup.py         # AABB, Morton codes, voxel deduplication
│   ├── octree_codec.py                # Octree + Huffman lossless geometry codec
│   ├── attribute_codec.py             # Arithmetic attribute codec & entropy-parameter serialization
│   ├── package_codec.py               # .zip packaging & hard-quantized inference reconstruction
│   ├── rd_experiment_manager.py       # RD config resolver, CLI builder & metric normalizer
│   └── eval_metrics.py / image_utils.py / loss_utils.py / ...  # Shared helpers
├── scripts/
│   ├── run_mipnerf360_geometry_gs.py  # Resumable Mip-NeRF 360 batch runner
│   ├── eval_geometry_gs.py            # Exact in-memory bitstream evaluator
│   └── convert_legacy_checkpoint.py   # One-off converter for pre-rename checkpoints
├── results/geometry_gs_mipnerf360/    # Archived core-3 (geometry_base) tables
├── tests/                             # Unit & integration tests (test_*.py)
├── docs/archive/                      # Archived design notes, plans & handoffs (historical, unedited)
├── submodules/                        # CUDA extension source archives
└── lpipsPyTorch/                      # Local LPIPS module
```

---

## 8. Testing

```bash
python -m pytest tests -q
```

CUDA-only tests are skipped automatically when no GPU is available.

---

## 9. License & Acknowledgments

Please follow [`LICENSE.md`](LICENSE.md) (derived from [3D-GS](https://github.com/graphdeco-inria/gaussian-splatting)). The bundled CUDA rasterizer and `simple-knn` extensions come from 3D-GS, and the `arithmetic` coding extension comes from [HAC / HAC++](https://github.com/YihangChen-ee/HAC-plus); we thank their authors for the open-source code.
