# Geometry-GS

**Geometry-GS** is a geometry-explicit, surface-compact 3D Gaussian Splatting compression framework built upon an independent engineering reproduction of **Smol-GS v3** (`arXiv:2512.00850v3`) within the [HAC++](https://github.com/YihangChen-ee/HAC-plus) codebase.

> **Model Definition**:
> **Geometry-GS = Reproduced Smol-GS v3 Baseline + 5 Core Innovations**
> 1. **Explicit Physical Scale Decoupling** — removes view-dependent `MLP_s` and directly entropy-codes physical log-scales (`--no_smol_use_mlp_scaling`, `q_base_scaling=0.04`).
> 2. **Explicit Static Rotation Decoupling + $O_{24}$ Rodrigues Coding** — removes view-dependent `MLP_r` (`--smol_use_explicit_rotation`), canonicalizes 3D orientations under octahedral $O_{24}$ symmetry (`--smol_rotation_canon_domain o24`), and entropy-codes 3D Classical Rodrigues Parameters (`v_rp`, `q_base_rotation=0.08`, `rate_loss_ref_channels=11`).
> 3. **Single-Layer Surface Compactness along Rays** — replaces unbounded linear opacity penalties with capped exponential opacity regularization (`--smol_opacity_reg_penalty exp_cap --smol_opacity_reg_cap_tau 0.20`) paired with differentiable edge-aware log-depth ray variance regularization (`--smol_depth_var_lambda 0.002`, steps `15k–30k`).
> 4. **2-Component GMM Entropy Model** — upgrades `MLP_h` from a single Gaussian to a per-channel 2-component Gaussian mixture (`--smol_gmm_components 2`) across features, scales, and rotations with exact mixed-CDF arithmetic coding.
> 5. **Exact CUDA $D_{L1}$ Compaction Pruning + Rate Budget Reallocation** — uses a standalone read-only CUDA leave-one-out photometric $L_1$ distortion kernel (`csrc/smol_importance_scorer.cu`) with a **scene-unified threshold** (`--smol_stage3_prune_mode d_l1_abs --smol_stage3_d1_threshold 9e-8`) during Stage 3 compaction, eliminating per-scene opacity threshold tuning and reallocating saved bits to finer attribute quantization (`lambda_q`).

> **Baseline Provenance Notice**: The official Smol-GS repository (`AaltoML/Smol-GS`) is marked `Codes to be released`. All Smol-GS baseline code, schedules, codecs, and baseline numbers in this repository are an **independent engineering reproduction** (archived in full under [`results/smol_gs_mipnerf360/`](results/smol_gs_mipnerf360/) and [`configs/rd_protocol/methods/smol_gs.yaml`](configs/rd_protocol/methods/smol_gs.yaml)), kept strictly intact alongside Geometry-GS for fair ablation and comparison.

---

## Table of Contents

- [1. Architecture & 5 Core Innovations](#1-architecture--5-core-innovations)
- [2. Environment & Installation](#2-environment--installation)
- [3. Dataset Preparation](#3-dataset-preparation)
- [4. Running Geometry-GS](#4-running-geometry-gs)
- [5. Reproducing the Smol-GS v3 Baseline](#5-reproducing-the-smol-gs-v3-baseline)
- [6. Compatibility Aliases](#6-compatibility-aliases)
- [7. Verified Results (Mip-NeRF 360)](#7-verified-results-mip-nerf-360)
- [8. Repository Structure](#8-repository-structure)
- [9. Testing & Release Audit](#9-testing--release-audit)
- [10. Citation, License & Acknowledgments](#10-citation-license--acknowledgments)

---

## 1. Architecture & 5 Core Innovations

Geometry-GS retains Smol-GS's 35,000-step 5-stage training schedule (`Warmup 0–500` → `Densification 500–15k` → `Compaction 15k–20k` → `Feature & Geometry Entropy Compression 20k–30k` → `Octree Coordinate Compression 30k–35k`) and memory-only exact bitstream evaluation, while decoupling static 3D geometry from view-dependent appearance:

| # | Innovation | Key Modules | Key Configuration (`geometry_gs.yaml`) |
|---|---|---|---|
| **1** | **Explicit Physical Scale Decoupling** | `scene/smol_gaussian_model.py`, `scene/smol_attribute_decoder.py` | `--no_smol_use_mlp_scaling`, `smol_scale_param_mode=unordered_log`, `smol_q_base_scaling=0.04` |
| **2** | **Explicit Static Rotation + $O_{24}$ Rodrigues Coding** | `utils/smol_rotation_coding.py`, `scene/smol_gaussian_model.py` | `--smol_use_explicit_rotation`, `smol_rotation_canon_domain=o24`, `smol_q_base_rotation=0.08`, `smol_rate_loss_ref_channels=11` |
| **3** | **Single-Layer Surface Compactness** | `utils/smol_opacity_regularization.py`, `utils/smol_surface_compactness.py` | `smol_opacity_reg_penalty=exp_cap`, `smol_opacity_reg_cap_tau=0.20`, `smol_depth_var_lambda=0.002` (`15k–30k`) |
| **4** | **2-Component GMM Entropy Model** | `utils/smol_entropy_model.py`, `utils/smol_quantization.py`, `utils/smol_attribute_codec.py` | `smol_gmm_components=2` (exact mixed-CDF arithmetic coding across features, scales, rotations) |
| **5** | **Exact CUDA $D_{L1}$ Pruning + Rate Budget Reallocation** | `csrc/smol_importance_scorer.cu`, `utils/smol_importance_cuda.py`, `utils/smol_stage3_pruning.py` | `smol_stage3_prune_mode=d_l1_abs`, `smol_stage3_d1_threshold=9e-8`, `smol_lambda_q=5e-4` (`geometry_base`) / `2e-3` (`geometry_compact`) |

Because static scales and rotations no longer pass through per-view MLPs (`MLP_s`, `MLP_r`) during inference, Geometry-GS simultaneously improves multi-view geometric consistency, lowers bitstream size, and increases rendering throughput (`~138–155 FPS` vs `~90 FPS` on RTX 4090 D).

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
conda activate smol_gs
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
# Optional (only needed for legacy HAC++ baseline):
# unzip -q gridencoder.zip
cd ..

pip install --no-build-isolation submodules/diff-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn
pip install --no-build-isolation submodules/arithmetic
```

> **Note on CUDA $D_{L1}$ Scorer**: [`csrc/smol_importance_scorer.cu`](csrc/smol_importance_scorer.cu) is compiled automatically via `torch.utils.cpp_extension` JIT on first Stage 3 invocation (cached under `build/`). No manual build step is needed beyond having `nvcc` available.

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

All Geometry-GS rate points are defined in [`configs/rd_protocol/methods/geometry_gs.yaml`](configs/rd_protocol/methods/geometry_gs.yaml):
- `geometry_base` *(default)*: all 5 innovations, unified `d_l1_abs=9e-8`, `2-GMM`, `lambda_q=5e-4`.
- `geometry_compact`: stronger quantization (`lambda_q=2e-3`) for ultra-compact bitstreams.
- `geometry_hq`: gentler unified pruning (`d_l1_abs=6e-8`, `lambda_q=5e-4`) for higher PSNR.
- `geometry_1gmm_d1`: 1-Gaussian entropy ablation with Stage 3 `D_L1` pruning (`9e-8`, `lambda_q=5e-4`).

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

You can also invoke `train.py` directly with `--representation geometry_gs` (accepts all `--smol_*` flags documented in `train.py --help`).

---

## 5. Reproducing the Smol-GS v3 Baseline

The unmodified Smol-GS v3 reproduction baseline configuration ([`configs/rd_protocol/methods/smol_gs.yaml`](configs/rd_protocol/methods/smol_gs.yaml)) and runner ([`scripts/run_mipnerf360_smol_nozip.py`](scripts/run_mipnerf360_smol_nozip.py)) are preserved **byte-for-byte unchanged**:

```bash
# Preview Smol-GS baseline command
python -m utils.rd_experiment_manager plan \
  --method smol_gs \
  --dataset mipnerf360 \
  --rate-points smol_base

# Reproduce all 9 Mip-NeRF 360 scenes for Smol-GS v3 baseline
python scripts/run_mipnerf360_smol_nozip.py \
  --rate-point smol_base \
  --output-root experiments/smol_mipnerf360_nozip
```

> Legacy HAC++ baseline entry remains available via `python -m utils.rd_experiment_manager plan --method hac_plus --dataset mipnerf360` (requires `gridencoder` + external MPEG GPCC `tmc3`).

---

## 6. Compatibility Aliases

External entry points are unified under **Geometry-GS** while preserving all historical Smol-GS symbols, CLI flags, and checkpoint compatibility:

| Geometry-GS Release Interface | Compatibility Alias (Kept Intact) | Notes |
|---|---|---|
| `--representation geometry_gs` | `--representation smol` | Normalized identically in `train.py` |
| `--method geometry_gs` | `--method smol_gs` / `geometry_gs_step1` | Managed by `utils/rd_experiment_manager.py` |
| `configs/rd_protocol/methods/geometry_gs.yaml` | `configs/rd_protocol/methods/smol_gs.yaml` | Smol-GS baseline config frozen byte-for-byte |
| `scripts/eval_geometry_gs.py` | `scripts/eval_smol_nozip.py` | Bit-identical in-memory bitstream evaluator |
| `scripts/run_mipnerf360_geometry_gs.py` | `scripts/run_mipnerf360_smol_nozip.py` | Dedicated batch runners per method |
| `--smol_*` flags & `utils/smol_*.py` | Unchanged | Preserves 100% parameter & checkpoint parity |

---

## 7. Verified Results (Mip-NeRF 360)

All metrics below are measured with the exact in-memory bitstream + `float16` hard-quantized evaluator (`scripts/eval_geometry_gs.py` / `scripts/eval_smol_nozip.py`) on a single NVIDIA RTX 4090 D (`seed=0`, 35,000 steps).

### 7.1 Geometry-GS End-to-End & Progressive Results (3-Scene Core Benchmark: `kitchen`, `room`, `bicycle`)

Official archived summary for the unified 5-innovation release preset (`geometry_base`, end-to-end 0→35k): [`results/geometry_gs_mipnerf360/core3_geometry_base_table.csv`](results/geometry_gs_mipnerf360/core3_geometry_base_table.csv) and [`results/geometry_gs_mipnerf360/core3_geometry_base_summary.json`](results/geometry_gs_mipnerf360/core3_geometry_base_summary.json).

| Configuration | Scene | Gaussians `N` | Size (MB) | `bps` | PSNR (`f32`) | SSIM (`f32`) | Inria-LPIPS (`norm=F`) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Smol-GS v3 Baseline** (`smol_base`) | `kitchen` | 364,916 | 3.777 | 82.81 | 31.2621 | 0.9210 | 0.1433 | 78.86 |
| | `room` | 270,818 | 2.818 | 83.24 | 31.9768 | 0.9178 | 0.2312 | 112.97 |
| | `bicycle` | 766,193 | 7.833 | 81.78 | 25.2181 | 0.7596 | 0.2557 | 78.67 |
| | **3-Scene Mean** | **467,309** | **4.809** | **82.61** | **29.4857** | **0.8661** | **0.2101** | **90.17** |
| **+ Innovations 1–3** (Explicit Scale + $O_{24}$ Rot + Compactness, `lq=2e-3`) | `kitchen` | 347,767 | 3.544 | 81.53 | 31.2861 | 0.9217 | 0.1424 | 112.95 |
| | `room` | 264,001 | 2.653 | 80.40 | 32.0866 | 0.9189 | 0.2294 | 155.02 |
| | `bicycle` | 673,634 | 6.967 | 82.74 | 25.2194 | 0.7609 | 0.2496 | 157.81 |
| | **3-Scene Mean** | **428,467** | **4.388** (`-8.8%`) | **81.56** | **29.5307** (`+0.045`) | **0.8672** | **0.2071** | **141.93** (`+57.4%`) |
| **+ Innovation 4** (`2-Component GMM`, `lq=2e-3`) | `kitchen` | 347,752 | 3.432 (`-3.2%`) | 78.96 | 31.2623 | 0.9215 | 0.1422 | 114.69 |
| | `room` | 264,000 | 2.522 (`-4.9%`) | 76.42 | 32.0805 | 0.9187 | 0.2293 | 154.63 |
| **1-GMM Ablation** (`d_l1_abs=9e-8` + `lq=5e-4`, 1-GMM) | `kitchen`* | 254,254 | 3.171 | 99.78 | 31.3071 | 0.9180 | 0.1512 | 113.04 |
| | `room` | 175,333 | 2.269 | 103.53 | 31.9336 | 0.9129 | 0.2465 | 147.62 |
| | `bicycle` | 392,454 | 5.013 | 102.18 | 25.1284 | 0.7333 | 0.2977 | 152.75 |
| | **3-Scene Mean** | **274,014** | **3.484** (`-27.6%`) | **101.83** | **29.4564** (`-0.029`) | **0.8547** | **0.2318** | **137.80** (`+52.8%`) |
| **Geometry-GS (`geometry_base`, All 5 Innovations, 0→35k)** | `kitchen` | 269,204 | **3.325** (`-12.0%`) | 98.81 | **31.3612** (`+0.099`) | 0.9195 | 0.1483 | 109.08 |
| | `room` | 177,283 | **2.235** (`-20.7%`) | 100.86 | **31.9188** (`-0.058`) | 0.9128 | 0.2456 | 140.18 |
| | `bicycle` | 383,633 | **4.838** (`-38.2%`) | 100.88 | **25.1032** (`-0.115`) | 0.7329 | 0.2966 | 163.18 |
| | **3-Scene Mean** | **276,707** (`-40.8%`) | **3.466** (`-27.9%`) | **100.18** | **29.4611** (`-0.025`) | **0.8551** | **0.2302** | **137.48** (`+52.5%`) |
| **Ultra-Compact Ablation** (`D_L1` Pruning `9e-8`, `lq=2e-3`, 1-GMM) | `kitchen`* | 254,231 | 2.722 (`-27.9%`) | 85.65 | 31.0701 | 0.9153 | 0.1551 | 118.81 |
| | `room` | 175,336 | 1.948 (`-30.9%`) | 88.87 | 31.8021 | 0.9107 | 0.2505 | 158.15 |

*\*Notes: `Geometry-GS (geometry_base)` trains end-to-end from step 0 to 35,000 with the single scene-unified threshold `d_l1_abs=9e-8`, `2-GMM`, and `lq=5e-4` (`0` non-finite gradient skips across all scenes; 100% bit-exact 2-GMM roundtrip; training wall time `69.4 / 65.5 / 49.0 min` for `kitchen / room / bicycle`). Across the 3-scene average, `geometry_base` cuts bitstream size by **27.9%** (`4.809 -> 3.466 MB`) and increases FPS by **+52.5%** (`90.2 -> 137.5 FPS`) at near-identical PSNR (`-0.025 dB`), while Pareto-dominating the 1-GMM ablation on size, PSNR, SSIM, and LPIPS simultaneously (`-1.65 bps` per splat). On the earlier 1-GMM `kitchen` ablation (`*`), `d_l1_rel=5e-6 ≈ 9.15e-8` was used. Stage 3 `D_L1` pruning also improved 3-scene surface geometry (`rel_sigma`: `7.59% -> 6.65%`, `-12.3%`; `mv_err`: `1.07% -> 0.93%`, `-13.7%`).*

### 7.2 Reproduced Smol-GS v3 Baseline (All 9 Mip-NeRF 360 Scenes)

Full breakdown archived in [`results/smol_gs_mipnerf360/phase6_all9_table.csv`](results/smol_gs_mipnerf360/phase6_all9_table.csv) and [`results/smol_gs_mipnerf360/phase6_all9_summary.json`](results/smol_gs_mipnerf360/phase6_all9_summary.json):

| Scene | Profile (`images`) | Gaussians `N` | Size (MB) | Paper v3 (MB) | `bps` | PSNR (`f32`) | Paper PSNR | SSIM (`f32`) | Inria-LPIPS (`norm=F`) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `garden` | outdoor (`images_4`) | 1,058,622 | 10.689 | 11.283 | 80.78 | 27.5514 | 27.327 | 0.8602 | 0.1335 | 61.57 |
| `bicycle` | outdoor (`images_4`) | 766,193 | 7.833 | 5.644 | 81.78 | 25.2181 | 24.881 | 0.7596 | 0.2557 | 78.67 |
| `stump` | outdoor (`images_4`) | 549,326 | 5.908 | 7.015 | 86.03 | 26.6495 | 26.658 | 0.7722 | 0.2500 | 89.80 |
| `flowers` | outdoor (`images_4`) | 861,409 | 8.735 | 9.178 | 81.13 | 21.5753 | 21.519 | 0.5980 | 0.3648 | 83.34 |
| `treehill` | outdoor (`images_4`) | 757,057 | 7.736 | 3.782 | 81.75 | 23.3749 | 23.210 | 0.6455 | 0.3535 | 75.64 |
| `kitchen` | indoor (`images_2`) | 364,916 | 3.777 | 4.470 | 82.81 | 31.2621 | 31.440 | 0.9210 | 0.1433 | 78.86 |
| `room` | indoor (`images_2`) | 270,818 | 2.818 | 2.858 | 83.24 | 31.9768 | 32.088 | 0.9178 | 0.2312 | 112.97 |
| `bonsai` | indoor (`images_2`) | 424,399 | 4.070 | 4.010 | 76.71 | 32.8306 | 32.971 | 0.9419 | 0.2159 | 105.56 |
| `counter` | indoor (`images_2`) | 333,553 | 3.598 | 4.498 | 86.29 | 29.5204 | 29.707 | 0.9064 | 0.2147 | 93.96 |
| **Indoor 4 Mean** | `indoor_4` | **348,422** | **3.566** | **3.959** | **82.26** | **31.3975** | **31.5515** | **0.9218** | **0.2013** | **97.84** |
| **Outdoor 5 Mean** | `outdoor_5` | **798,521** | **8.180** | **7.380** | **82.29** | **24.8738** | **24.7190** | **0.7271** | **0.2715** | **77.80** |
| **All 9 Mean** | `all_9` | **598,477** | **6.129** | **5.860** | **82.28** | **27.7732** | **27.7557** | **0.8136** | **0.2403** | **86.71** |

---

## 8. Repository Structure

```text
Geometry-GS/
├── README.md                            # Release documentation & verified results
├── LICENSE.md                           # License (3D-GS LICENSE)
├── environment.yml / requirements.txt   # Conda & pip dependencies
├── train.py                             # Main training entry (--representation geometry_gs | smol | hac)
├── arguments/                           # ModelParams, OptimizationParams, PipelineParams
├── configs/rd_protocol/
│   ├── protocol.yaml                    # Shared RD evaluation & accounting protocol
│   ├── datasets.yaml                    # Dataset paths, resolution & outdoor/indoor profiles
│   └── methods/
│       ├── geometry_gs.yaml             # Unified Geometry-GS config (all 5 innovations)
│       ├── smol_gs.yaml                 # Frozen Smol-GS v3 baseline reproduction config
│       ├── geometry_gs_step1.yaml       # Frozen Step-1 ablation config
│       └── hac_plus.yaml                # Legacy HAC++ baseline config
├── csrc/
│   └── smol_importance_scorer.cu        # Standalone read-only CUDA exact D_L1 leave-one-out kernel
├── scene/
│   ├── smol_gaussian_model.py           # Geometry-GS / Smol-GS explicit-geometry Gaussian model
│   ├── smol_attribute_decoder.py        # Appearance & octree PE decoder MLPs
│   └── gaussian_model.py                # Legacy HAC++ model (kept for compatibility)
├── gaussian_renderer/
│   ├── smol_renderer.py                 # Geometry-GS / Smol-GS differentiable rasterizer wrapper
│   └── __init__.py                      # Legacy HAC++ renderer
├── utils/
│   ├── rd_experiment_manager.py         # Unified RD config resolver, CLI builder & metric normalizer
│   ├── smol_rotation_coding.py          # O24 / D2 symmetry canonicalization & Classical Rodrigues coding
│   ├── smol_opacity_regularization.py   # Full-coverage & exp_cap opacity regularization
│   ├── smol_surface_compactness.py      # Edge-aware ray log-depth variance compactness loss
│   ├── smol_entropy_model.py            # MLP_h context entropy model (1-Gaussian & 2-Component GMM)
│   ├── smol_importance_cuda.py          # PyTorch JIT loader & exact D_L1 scoring wrapper
│   ├── smol_stage3_pruning.py           # Unified Stage 3 exact CUDA D_L1 compaction pruner
│   ├── smol_quantization.py             # Uniform noise / hard quantization & 1/2-GMM NLL rate loss
│   ├── smol_attribute_codec.py          # Exact arithmetic coder (1-Gaussian & 2-GMM mixed CDF)
│   ├── smol_octree_codec.py             # Octree + Huffman lossless geometry codec
│   ├── smol_package_codec.py            # Serialization & hard-quantized inference reconstruction
│   ├── smol_hash_grid.py                # 1-bit Binary Hash Grid (uses utils/encodings.py)
│   ├── smol_stage_entry.py              # 5-stage runner, checkpointing & manifest logging
│   ├── smol_scheduler.py / smol_adc.py / smol_geometry.py / smol_dedup.py
│   ├── smol_feature_compression.py / smol_coordinate_compression.py
│   └── eval_metrics.py                  # Dual-protocol LPIPS & uint8 metrics
├── scripts/
│   ├── run_mipnerf360_geometry_gs.py    # Resumable Geometry-GS Mip-NeRF 360 batch runner
│   ├── eval_geometry_gs.py              # Release exact in-memory bitstream evaluator
│   ├── run_mipnerf360_smol_nozip.py     # Smol-GS v3 baseline Mip-NeRF 360 runner
│   ├── eval_smol_nozip.py               # Core evaluator implementation (compatibility alias)
│   └── legacy_verify/                   # Archived manual step-by-step verification scripts
├── results/
│   ├── geometry_gs_mipnerf360/          # Verified Geometry-GS core-3 (geometry_base) tables
│   └── smol_gs_mipnerf360/              # Official 9-scene Smol-GS v3 baseline tables
├── tests/                               # Clean unit & integration test suite (test_*.py)
├── docs/
│   ├── RELEASE_CLEANUP_AUDIT.md         # Mark-before-delete release cleanup manifest
│   └── archive/                         # Archived step docs, handoffs, and design plans
├── submodules/                          # CUDA extension source archives
└── lpipsPyTorch/                        # Local LPIPS module
```

---

## 9. Testing & Release Audit

Run the full unit test suite (covers all 5 innovations, CUDA $D_{L1}$ scorer, 2-GMM codec, RD config resolution, and release aliases):

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

See [`docs/RELEASE_CLEANUP_AUDIT.md`](docs/RELEASE_CLEANUP_AUDIT.md) for the complete mark-before-delete cleanup manifest, compatibility inventory, and parameter/metric invariance verification notes.

---

## 10. Citation, License & Acknowledgments

### Citations

```bibtex
@article{smolgs2025,
  title={Smol-GS: Compact Representations for Abstract 3D Gaussian Splatting},
  author={Wang, Haishan and Vali, Mohammad Hassan and Solin, Arno},
  journal={arXiv preprint arXiv:2512.00850},
  year={2025}
}

@article{hac++2025,
  title={HAC++: Towards 100X Compression of 3D Gaussian Splatting},
  author={Chen, Yihang and Wu, Qianyi and Lin, Weiyao and Harandi, Mehrtash and Cai, Jianfei},
  journal={arXiv preprint arXiv:2501.12255},
  year={2025}
}

@inproceedings{hac2024,
  title={HAC: Hash-grid Assisted Context for 3D Gaussian Splatting Compression},
  author={Chen, Yihang and Wu, Qianyi and Lin, Weiyao and Harandi, Mehrtash and Cai, Jianfei},
  booktitle={European Conference on Computer Vision},
  year={2024}
}
```

### License & Acknowledgments

Please follow [`LICENSE.md`](LICENSE.md) (derived from [3D-GS](https://github.com/graphdeco-inria/gaussian-splatting)). We thank the authors of [Smol-GS](https://arxiv.org/abs/2512.00850), [HAC / HAC++](https://github.com/YihangChen-ee/HAC-plus), [3D-GS](https://github.com/graphdeco-inria/gaussian-splatting), and [Scaffold-GS](https://github.com/city-super/Scaffold-GS) for their foundational open-source work and methods.
