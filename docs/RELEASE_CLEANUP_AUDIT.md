# Geometry-GS Release Cleanup Audit Manifest (`release/geometry-gs-cleanup`)

This document records the **mark-before-delete** audit performed before any file removals or relocations on branch `release/geometry-gs-cleanup` (starting from baseline commit `0511cd6`).

## Model Definition

**Geometry-GS** = Reproduced **Smol-GS v3** baseline (`arXiv:2512.00850v3`) + **5 core innovations**:

1. **Explicit Physical Scale Decoupling** — removes view-dependent `MLP_s` (`--no_smol_use_mlp_scaling`), directly coding physical log-scales with `q_base_scaling=0.04`.
2. **Explicit Static Rotation Decoupling + $O_{24}$ Rodrigues Coding** — removes view-dependent `MLP_r` (`--smol_use_explicit_rotation`), canonicalizes orientations under octahedral $O_{24}$ symmetry (`--smol_rotation_canon_domain o24`), and entropy-codes 3D Classical Rodrigues Parameters (`v_rp`, `q_base_rotation=0.08`).
3. **Single-Layer Surface Compactness along Rays** — capped exponential opacity regularization (`--smol_opacity_reg_penalty exp_cap --smol_opacity_reg_cap_tau 0.20`) + ray depth variance compactness (`--smol_depth_var_lambda 0.002`, steps `15k–30k`).
4. **2-Component GMM Entropy Model** — per-channel 2-component Gaussian mixture (`--smol_gmm_components 2`) across features, scales, and rotations with exact closed-form mixed CDF arithmetic coding.
5. **Exact CUDA $D_{L1}$ Compaction Pruning + Rate Budget Reallocation** — standalone read-only CUDA leave-one-out photometric $L_1$ distortion scorer (`csrc/smol_importance_scorer.cu`) replacing per-scene opacity thresholds during Stage 3 (`--smol_stage3_prune_mode d_l1_abs --smol_stage3_d1_threshold 9e-8`), reallocating saved bits to finer attribute quantization (`lambda_q`).

---

## 1. Marked for Deletion (Verified Zero Active References)

Every item below was statically audited across all `.py` and `.yaml` files with **zero** code or unit-test references; all are reversible via `git revert`:

| Path | Category | Reason |
|---|---|---|
| `run_shell_blender.py` | HAC++ template leftover | Legacy HAC++ shell wrapper (`lmbda`/`voxel_size`), unused by Smol-GS / Geometry-GS |
| `run_shell_bungee.py` | HAC++ template leftover | Same as above |
| `run_shell_db.py` | HAC++ template leftover | Same as above |
| `run_shell_mip360.py` | HAC++ template leftover | Same as above |
| `run_shell_tnt.py` | HAC++ template leftover | Same as above |
| `utils/visualize_utils.py` | Unused legacy utility | Zero imports anywhere in repository |
| `assets/main_performance.png` | HAC++ README asset | Inherited HAC++ figure; not Geometry-GS results |
| `assets/teaser.png` | HAC++ README asset | Inherited HAC++ figure; not Geometry-GS results |
| `results/DeepBlending/*`, `results/MipNeRF360/*`, `results/SyntheticNeRF/*`, `results/TanksAndTemples/*`, `results/README.md` | HAC++ template CSVs | Inherited HAC++ 3DGS.zip tables (`results/smol_gs_mipnerf360/` is **KEPT** intact) |
| `scripts/run_mipnerf360_smol_base.py` | Superseded batch runner | Legacy `.zip` Phase-0 runner superseded by `scripts/run_mipnerf360_smol_nozip.py` |

*(Eliminated research branches already removed in baseline commit `0511cd6`: self-geometry feature context `feat_geom_ctx`, Stage 4 post-hoc RD pruning `stage4_rd_prune`, and training-time attribute STE `render_quant_mode=ste`.)*

---

## 2. Marked for Archive Relocation (History Preserved, Root Decluttered)

Verified zero imports from `tests/test_*.py` or runtime code; relocated with `git mv`:

| Original Path | Archived Destination | Reason |
|---|---|---|
| `docs/step2_1_*.md` .. `docs/step7_4_*.md` (29 files) | `docs/archive/smol_repro_steps/` | Preserve Smol-GS reproduction engineering logs while keeping `docs/` release-ready |
| `handoff/01..03*.md` (3 files) | `docs/archive/handoff/smol_repro/` | Consolidate historical handoffs under `docs/archive/` |
| `develop_handoff/01..04*.md` (4 files) | `docs/archive/handoff/geometry_gs/` | Consolidate Geometry-GS dev handoffs under `docs/archive/` |
| `plan/step1..step2*.md` (2 files) | `docs/archive/plan/` | Consolidate historical design plans under `docs/archive/` |
| `tests/verify_step*.py`, `tests/run_step6_*.py`, `tests/accept_smol_20k_checkpoint.py` (16 files) | `scripts/legacy_verify/` | Keep `tests/` strictly clean `test_*.py` unit tests while retaining historical manual verification scripts |

---

## 3. Marked Kept — DO NOT DELETE (Active Dependencies / Compatibility / Uncertain)

Per hard constraints (zero parameter changes, zero metric drift, preserve Smol-GS baseline entry, do not delete uncertain items):

| Path | Classification | Reason Kept |
|---|---|---|
| `configs/rd_protocol/methods/smol_gs.yaml` | **Frozen Baseline Config** | Official Smol-GS v3 baseline reproduction config (byte-for-byte untouched) |
| `configs/rd_protocol/methods/geometry_gs_step1.yaml` | **Frozen Step-1 Config** | Historical Step-1 ablation config (byte-for-byte untouched) |
| `configs/rd_protocol/protocol.yaml`, `datasets.yaml` | **Frozen Protocol Config** | Shared RD protocol and dataset profiles (byte-for-byte untouched) |
| `results/smol_gs_mipnerf360/*` | **Baseline Results** | Official 9-scene Smol-GS v3 Phase-6 reproduction summary |
| `utils/encodings.py`, `utils/encodings_cuda.py` | **Active Shared Dependency** | `utils/smol_hash_grid.py` directly imports `GridEncoder`, `STE_binary`, `get_binary_vxl_size` |
| `scene/gaussian_model.py`, `gaussian_renderer/__init__.py`, `utils/entropy_models.py`, `utils/gpcc_utils.py`, `configs/rd_protocol/methods/hac_plus.yaml` | **Marked Legacy Baseline (Keep)** | Referenced by `scene/__init__.py`, `scene/dataset_readers.py`, `train.py` (`--representation hac`), `utils/rd_experiment_manager.py`, and regression tests; kept intact to avoid breaking legacy imports |
| `utils/smol_canonicalization.py` & Step-1 canonical-scale flags | **Marked Ablation Switch (Keep)** | Tested by `tests/test_smol_step1_canonical_scale.py`; kept to maintain empty parameter snapshot diff |
| `utils/smol_*.py`, `scene/smol_*.py`, `gaussian_renderer/smol_renderer.py`, `--smol_*` CLI flags, `scripts/eval_smol_nozip.py`, `scripts/run_mipnerf360_smol_nozip.py` | **Core Runtime & Compatibility Aliases** | Core runtime modules and CLI flags kept unchanged so every existing checkpoint, script, test, and parameter default remains 100% bit-compatible |

---

## 4. Additive Release Unification (Zero Parameter/Semantic Changes)

| New / Updated Path | Purpose |
|---|---|
| `configs/rd_protocol/methods/geometry_gs.yaml` | Unified release config for Geometry-GS (all 5 innovations + rate budget reallocation) |
| `utils/rd_experiment_manager.py` | Add `geometry_gs` method support alongside untouched `smol_gs`, `geometry_gs_step1`, `hac_plus` |
| `train.py` | Accept `--representation geometry_gs` (alias for Geometry-GS / Smol stage entry; default and existing choices unchanged) |
| `scripts/eval_geometry_gs.py` | Release-named evaluation entry delegating to `scripts/eval_smol_nozip.py` |
| `scripts/run_mipnerf360_geometry_gs.py` | Release-named Mip-NeRF 360 runner using `configs/rd_protocol/methods/geometry_gs.yaml` |
| `tests/test_geometry_gs_release.py` | Regression tests for `geometry_gs.yaml`, `--representation geometry_gs`, and alias parity |
| `README.md` | Release-grade Geometry-GS documentation with full Smol-GS v3 baseline provenance & reproduction guide |

---

## 5. Commit Breakdown on `release/geometry-gs-cleanup`

1. `0511cd6` — `feat: establish clean 5-innovation Geometry-GS baseline on release branch`
2. `92dd5a2` — `docs: add mark-before-delete release cleanup audit manifest`
3. `b459404` — `chore: remove verified-unused HAC++ template leftovers and superseded zip runner`
4. `375b6aa` — `chore: organize legacy step docs, handoffs, plans, and verify scripts into archive dirs`
5. `063f937` — `feat: add unified Geometry-GS RD config, representation alias, and release entry scripts`
6. `af75fd9` — `docs: rewrite README.md for Geometry-GS release with Smol-GS baseline provenance`
7. `e5c9cf7` / `253561d` — `feat/chore: export per-scene training_curve.csv with total_train_time_sec`
8. *(Final results commit)* — `docs: record verified end-to-end geometry_base 3-scene results in README and results/`
