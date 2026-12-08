# Mip-NeRF 360 全场景 `Smol-GS-base` 与论文 Table A15 对齐报告

- **更新时间**：`2026-12-08 10:17:03`（已完成 **`9 / 9`** 场景）
- **统一协议**：室外 `images_4` / 室内 `images_2`（`-r 1`）、`35,000` 步、`--smol_opacity_reg_mode visible_only --smol_grad_clip_norm 2.0 --smol_skip_nonfinite_grad --smol_log_scale_max 3.0 --smol_log_scale_max_aspect 6.0`（`raw_scaling` 限幅 `[-10, 10]`、解码尺度长短轴比下界 `max_axis/500` 及 `1e-6`、`mlp_grad_clip_norm=0.0`、`grad_spike_skip_norm=0.0`）
- **磁盘剩余空间**：`26.97 GiB`

## 1. 逐场景指标对比（按论文 Table A15 顺序）

| 场景 | 口径 | 状态 | $N$ | Ours PSNR (`f32`/`u8`) | Paper PSNR | ΔPSNR | Ours SSIM (`f32`/`u8`) | Paper SSIM | ΔSSIM | Ours LPIPS (`f32`/`u8`) | Paper LPIPS | ΔLPIPS | Ours 体积 (MB / MiB) | Paper Size (MB) | ΔSize | FPS | Skip NaN |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `garden` | `images_4` | completed | 2,040,301 | 27.2943 / 27.2911 | 27.327 | -0.0327 | 0.8471 / 0.8468 | 0.844 | +0.0031 | 0.1730 / 0.1724 | 0.157 | +0.0160 | 11.3649 / 10.8384 | 11.283 | +0.73% | 42.09 | 0 |
| `bicycle` | `images_4` | completed | 2,150,310 | 25.1331 / 25.1310 | 24.881 | +0.2521 | 0.7412 / 0.7409 | 0.720 | +0.0212 | 0.3018 / 0.3012 | 0.310 | -0.0082 | 12.4197 / 11.8444 | 5.644 | +120.05% | 32.41 | 0 |
| `stump` | `images_4` | completed | 2,104,484 | 26.2078 / 26.2053 | 26.658 | -0.4502 | 0.7514 / 0.7511 | 0.767 | -0.0156 | 0.3086 / 0.3079 | 0.271 | +0.0376 | 12.5303 / 11.9498 | 7.015 | +78.62% | 44.86 | 0 |
| `bonsai` | `images_2` | completed | 658,519 | 32.0199 / 32.0102 | 32.971 | -0.9511 | 0.9346 / 0.9338 | 0.945 | -0.0104 | 0.2818 / 0.2741 | 0.188 | +0.0938 | 3.3990 / 3.2415 | 4.010 | -15.24% | 85.53 | 0 |
| `counter` | `images_2` | completed | 544,629 | 28.9651 / 28.9604 | 29.707 | -0.7419 | 0.8994 / 0.8986 | 0.914 | -0.0146 | 0.2893 / 0.2841 | 0.191 | +0.0983 | 3.2861 / 3.1339 | 4.498 | -26.94% | 87.73 | 0 |
| `kitchen` | `images_2` | completed | 629,336 | 30.7919 / 30.7848 | 31.440 | -0.6481 | 0.9156 / 0.9151 | 0.925 | -0.0094 | 0.1866 / 0.1835 | 0.133 | +0.0536 | 3.3797 / 3.2231 | 4.470 | -24.39% | 64.02 | 0 |
| `room` | `images_2` | completed | 497,634 | 31.2222 / 31.2139 | 32.088 | -0.8658 | 0.9087 / 0.9076 | 0.924 | -0.0153 | 0.3207 / 0.3129 | 0.206 | +0.1147 | 2.5580 / 2.4395 | 2.858 | -10.50% | 96.69 | 0 |
| `treehill` | `images_4` | completed | 1,455,714 | 23.0459 / 23.0446 | 23.210 | -0.1641 | 0.6303 / 0.6300 | 0.635 | -0.0047 | 0.4338 / 0.4331 | 0.396 | +0.0378 | 8.3869 / 7.9984 | 3.782 | +121.76% | 45.55 | 0 |
| `flowers` | `images_4` | completed | 1,493,154 | 20.9091 / 20.9084 | 21.519 | -0.6099 | 0.5545 / 0.5543 | 0.587 | -0.0325 | 0.4330 / 0.4324 | 0.379 | +0.0540 | 8.2113 / 7.8310 | 9.178 | -10.53% | 69.21 | 0 |

## 2. 分组均值对比（同子集内 Ours vs Paper）

| 分组 | 完成数 | 平均 $N$ | Ours PSNR (`f32`/`u8`) | Paper PSNR | ΔPSNR | Ours SSIM (`f32`/`u8`) | Paper SSIM | ΔSSIM | Ours LPIPS (`f32`/`u8`) | Paper LPIPS | ΔLPIPS | Ours 体积 (MB / MiB) | Paper Size (MB) | ΔSize | 平均 FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 当前已完成子集 | 9/9 | 1,286,009 | 27.2877 / 27.2833 | 27.756 | -0.4680 | 0.7981 / 0.7976 | 0.807 | -0.0087 | 0.3032 / 0.3002 | 0.248 | +0.0553 | 7.2818 / 6.9444 | 5.860 | +24.27% | 63.12 |
| Indoor 4 场景 (`images_2`) | 4/4 | 582,530 | 30.7498 / 30.7423 | 31.551 | -0.8017 | 0.9146 / 0.9138 | 0.927 | -0.0124 | 0.2696 / 0.2637 | 0.179 | +0.0901 | 3.1557 / 3.0095 | 3.959 | -20.29% | 83.49 |
| Outdoor 5 场景 (`images_4`) | 5/5 | 1,848,793 | 24.5181 / 24.5161 | 24.719 | -0.2009 | 0.7049 / 0.7046 | 0.711 | -0.0057 | 0.3300 / 0.3294 | 0.303 | +0.0274 | 10.5826 / 10.0924 | 7.380 | +43.39% | 46.82 |
| All 9 场景均值 | 9/9 | 1,286,009 | 27.2877 / 27.2833 | 27.756 | -0.4680 | 0.7981 / 0.7976 | 0.807 | -0.0087 | 0.3032 / 0.3002 | 0.248 | +0.0553 | 7.2818 / 6.9444 | 5.860 | +24.27% | 63.12 |

## 3. 已完成实验目录清单

- `garden` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261206_131615_smol_gs_mipnerf360_garden_smol_base_s0_32f3c879`
- `bicycle` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_104947_smol_gs_mipnerf360_bicycle_smol_base_s0_97173eee`
- `stump` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_122742_smol_gs_mipnerf360_stump_smol_base_s0_2ecd8338`
- `bonsai` (`images_2`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_020520_smol_gs_mipnerf360_bonsai_smol_base_s0_473906f8`
- `counter` (`images_2`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_030301_smol_gs_mipnerf360_counter_smol_base_s0_1b70eb44`
- `kitchen` (`images_2`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_094251_smol_gs_mipnerf360_kitchen_smol_base_s0_fe1d407b`
- `room` (`images_2`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_015210_smol_gs_mipnerf360_room_smol_base_s0_cc5d78ca`
- `treehill` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_134915_smol_gs_mipnerf360_treehill_smol_base_s0_f3567375`
- `flowers` (`images_4`): `/root/autodl-tmp/Geometry-GS/experiments/20261207_150510_smol_gs_mipnerf360_flowers_smol_base_s0_9d7234b5`
