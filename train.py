#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import logging
import os
import sys
from argparse import ArgumentParser

import torch

from arguments import ModelParams, OptimizationParams, PipelineParams
from utils.general_utils import safe_state


def get_logger(path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    fileinfo = logging.FileHandler(os.path.join(path, "outputs.log"))
    fileinfo.setLevel(logging.INFO)
    controlshow = logging.StreamHandler()
    controlshow.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    fileinfo.setFormatter(formatter)
    controlshow.setFormatter(formatter)

    logger.addHandler(fileinfo)
    logger.addHandler(controlshow)

    return logger


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--warmup", action="store_true", default=False)
    parser.add_argument("--use_wandb", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--gpu", type=str, default="-1")
    parser.add_argument(
        "--smol_target_steps",
        type=int,
        default=35_000,
        help="Stop Smol-GS training at this completed step (1..35000). <=20000 stops at Stage 1-3; 35000 runs full Stage 1-5.",
    )
    parser.add_argument("--smol_checkpoint_interval", type=int, default=1000)
    parser.add_argument("--smol_log_interval", type=int, default=50)
    parser.add_argument(
        "--smol_eval_interval",
        type=int,
        default=0,
        help="Optional periodic test-set PSNR evaluation interval during Smol training (0 disables).",
    )
    parser.add_argument("--smol_seed", type=int, default=0)
    parser.add_argument(
        "--smol_lambda_opacity",
        type=float,
        default=3e-7,
        help="Opacity regularization weight lambda_o for Smol-GS Stage 3 Compaction (paper: large=1e-7, base=3e-7, small=4e-7).",
    )
    parser.add_argument(
        "--smol_lambda_q",
        type=float,
        default=5e-4,
        help="Rate-distortion trade-off weight lambda_q for Smol-GS Stage 4-5.",
    )
    parser.add_argument(
        "--smol_mlp_dtype",
        type=str,
        choices=["float16", "float32"],
        default="float16",
        help="MLP weight dtype stored inside the final Smol-GS .zip archive.",
    )
    parser.add_argument(
        "--smol_dedup_policy",
        type=str,
        choices=["first", "nearest_center"],
        default="first",
        help="Voxel collision deduplication policy at Stage 5 coordinate quantization.",
    )
    parser.add_argument(
        "--smol_no_export_zip",
        action="store_true",
        default=False,
        help="Skip automatic .zip export and isolated evaluation after Stage 5.",
    )
    parser.add_argument(
        "--smol_eval_protocol",
        type=str,
        choices=["float32", "png_uint8", "both"],
        default="both",
        help="Metric protocol for isolated .zip test evaluation.",
    )
    parser.add_argument("--smol_opacity_chunk_size", type=int, default=262144)
    parser.add_argument("--smol_opacity_use_checkpoint", action="store_true", default=False)
    parser.add_argument(
        "--smol_opacity_reg_mode",
        type=str,
        choices=["full", "visible_only"],
        default="full",
        help="Coverage mode for Stage 3 opacity regularization ('full' = Eq. 8 all N points; 'visible_only' = prefiltered active subset approximation).",
    )
    parser.add_argument(
        "--smol_opacity_reg_detach_shared_mlps",
        action="store_true",
        default=False,
        help="Freeze mlp_opacity and mlp_oct during Stage 3 L_o backward so Eq. (8) updates only per-Gaussian leaf parameters.",
    )
    parser.add_argument(
        "--smol_opacity_reg_penalty",
        type=str,
        choices=["l1", "exp_cap", "bimodal"],
        default="l1",
        help="Stage 3 opacity penalty shape ('l1' = original Eq. 8, 'exp_cap' = tau*(1-exp(-o/tau)), 'bimodal' = o*(1-o)).",
    )
    parser.add_argument(
        "--smol_opacity_reg_cap_tau",
        type=float,
        default=0.20,
        help="Saturation scale tau for --smol_opacity_reg_penalty=exp_cap (default 0.20).",
    )
    parser.add_argument(
        "--smol_depth_var_lambda",
        type=float,
        default=0.0,
        help="Weight for differentiable edge-aware log-depth ray variance loss (0 disables).",
    )
    parser.add_argument(
        "--smol_depth_var_start_step",
        type=int,
        default=15000,
        help="Global step to enable ray depth compactness loss (default 15000 = Stage 3).",
    )
    parser.add_argument(
        "--smol_depth_var_end_step",
        type=int,
        default=30000,
        help="Global step to stop ray depth compactness loss (default 30000 = end of Stage 4; 0 = run to end).",
    )
    parser.add_argument(
        "--smol_depth_var_ramp_steps",
        type=int,
        default=500,
        help="Linear warmup steps for ray depth compactness loss (default 500).",
    )
    parser.add_argument(
        "--smol_depth_var_eps_rel",
        type=float,
        default=0.05,
        help="Robust log1p transition scale eps_rel for relative ray thickness (default 0.05).",
    )
    parser.add_argument(
        "--smol_depth_var_alpha_min",
        type=float,
        default=0.90,
        help="Minimum accumulated pixel alpha to apply ray depth compactness loss (default 0.90).",
    )
    parser.add_argument(
        "--smol_depth_var_edge_sigma",
        type=float,
        default=0.10,
        help="GT RGB gradient edge-downweighting scale exp(-||grad I||/sigma) (0 disables).",
    )
    parser.add_argument(
        "--smol_grad_clip_norm",
        type=float,
        default=0.0,
        help="Optional per-param-group gradient L2 norm clip threshold (0 disables).",
    )
    parser.add_argument(
        "--smol_log_scale_max_aspect",
        type=float,
        default=0.0,
        help="Optional per-Gaussian max log-scale anisotropy span max(log_s)-min(log_s) projected every step (0 disables).",
    )
    parser.add_argument(
        "--smol_mlp_grad_clip_norm",
        type=float,
        default=0.0,
        help="Optional per-group L2 gradient clip norm override for shared MLP groups (mlp_*); 0 uses --smol_grad_clip_norm.",
    )
    parser.add_argument(
        "--smol_skip_nonfinite_grad",
        action="store_true",
        default=False,
        help="Skip optimizer.step() and ADC stat accumulation whenever any gradient contains NaN or Inf.",
    )
    parser.add_argument(
        "--smol_grad_spike_skip_norm",
        type=float,
        default=0.0,
        help="Optional post-warmup unclipped per-group gradient L2 norm threshold above which optimizer.step() is skipped (0 disables).",
    )
    parser.add_argument(
        "--smol_log_scale_max",
        type=float,
        default=None,
        help="Optional upper clamp override for log-space _scaling_controller (default keeps 5.0).",
    )
    parser.add_argument(
        "--smol_disable_prefilter",
        action="store_true",
        default=False,
        help="Disable conservative frustum prefiltering during Smol training.",
    )
    parser.add_argument(
        "--smol_compaction_prune_interval",
        type=int,
        default=None,
        help="Optional Stage 3 compaction prune interval override (default uses prune_interval=100).",
    )
    parser.add_argument(
        "--smol_opacity_avg_mode",
        type=str,
        choices=["visible", "compaction_window_steps", "window_steps"],
        default="visible",
        help="Opacity denominator mode for pruning ('visible', 'compaction_window_steps', or 'window_steps').",
    )
    parser.add_argument(
        "--smol_rate_loss_norm_mode",
        type=str,
        choices=["per_splat", "per_element"],
        default="per_splat",
        help="NLL rate loss normalization ('per_splat' = sum/N or 'per_element' = sum/(N*(C+3))).",
    )
    parser.add_argument(
        "--smol_rate_loss_ref_channels",
        type=int,
        default=None,
        help="Optional reference channel count denominator for --smol_rate_loss_norm_mode=per_element (e.g. 11 to match baseline C=8 + 3 scales).",
    )
    parser.add_argument(
        "--smol_feature_nll_start_step",
        type=int,
        default=None,
        help="Optional global step at which NLL rate loss starts in Stage 4 (prior steps apply fixed Q_base noise warmup).",
    )
    parser.add_argument(
        "--smol_q_base_feature",
        type=float,
        default=None,
        help="Optional Q_base override for abstract_feature in Stage 4-5 entropy model (default keeps 0.5).",
    )
    parser.add_argument(
        "--smol_q_base_scaling",
        type=float,
        default=None,
        help="Optional Q_base override for log-space _scaling_controller in Stage 4-5 entropy model (default keeps 0.1).",
    )
    parser.add_argument(
        "--smol_q_base_rotation",
        type=float,
        default=None,
        help="Optional Q_base override for explicit Classical Rodrigues rotation v_rp in Stage 4-5 entropy model (default keeps 0.08).",
    )
    parser.add_argument(
        "--smol_rotation_canon_domain",
        type=str,
        choices=["o24", "d2"],
        default="o24",
        help="Symmetry canonicalization domain at Stage 4 quat -> Classical RP v_rp conversion ('o24': 24-fold Liu et al. 2025; 'd2': 4-fold sign-flip).",
    )
    parser.add_argument(
        "--smol_entropy_context_mode",
        type=str,
        choices=["hier_qkv_geom"],
        default="hier_qkv_geom",
        help="Hierarchical GMKC entropy context mode ('hier_qkv_geom').",
    )
    parser.add_argument(
        "--smol_pos_hidden_dim",
        type=int,
        default=16,
        help="Hidden dimension d for LocalGeometricPositionEncoder and cross-layer modules (default 16).",
    )
    parser.add_argument(
        "--smol_cross_k",
        type=int,
        default=8,
        help="Cross-layer neighbor count K_nbr for hier_qkv_geom L1->L0 and L2->L0UL1 (default 8).",
    )
    parser.add_argument(
        "--smol_cross_attn_mode",
        type=str,
        choices=["maha_kernel", "fixed_dist"],
        default="maha_kernel",
        help="Cross-layer weighting mode for hier_qkv_geom ('maha_kernel' GMKC or 'fixed_dist' ablation).",
    )
    parser.add_argument(
        "--smol_hier_feature_context",
        action="store_true",
        default=False,
        help="Enable Phase 3 hierarchical cross-layer context for 8D appearance features (Option 1B + G1 + L0-A).",
    )
    parser.add_argument(
        "--smol_hier_detach_ref_feat",
        action="store_true",
        default=False,
        help="Detach lower-layer decoded features in the Feature Reference anchor (Option G2 ablation; default False = G1).",
    )
    parser.add_argument(
        "--smol_hier_local_rot_frame",
        action="store_true",
        default=False,
        help="Enable Phase 4 deterministic local reference frame R_loc (zero-eigensolver sign-aligned neighbor frame + D2 RP residual + causal scale-conditioned 3-axis rotation steps).",
    )
    parser.add_argument(
        "--smol_topology_refresh_interval",
        type=int,
        default=500,
        help="Stage 4 (22k-30k) topology refresh interval in steps for hier_qkv_geom (default 500).",
    )
    parser.add_argument(
        "--smol_disable_scu",
        action="store_true",
        default=False,
        help="Hard kill-switch disabling Strided Context Update (forces --smol_entropy_update_interval=1 for ablations).",
    )
    parser.add_argument(
        "--smol_entropy_update_interval",
        type=int,
        default=1,
        help="Strided Context Update (SCU) interval K for Stage 4-5 entropy context forward/NLL (default 1 = off).",
    )
    parser.add_argument(
        "--smol_entropy_dense_warmup_steps",
        type=int,
        default=200,
        help="Dense K=1 warmup steps at Stage 4 NLL start (and half-window at Stage 5 entry & final polish) when SCU K>1 (default 200).",
    )
    parser.add_argument(
        "--no_smol_entropy_stride_scale_lambda",
        action="store_false",
        dest="smol_entropy_stride_scale_lambda",
        default=True,
        help="Disable unbiased K*lambda_q rate-loss scaling on strided active steps when SCU K>1 (ablation only).",
    )
    parser.add_argument(
        "--no_smol_entropy_step_recon_scale",
        action="store_false",
        dest="smol_entropy_step_recon_scale",
        default=True,
        help="Disable unbiased K* recon-grad scaling for quantization step heads on strided active steps (ablation only).",
    )
    parser.add_argument(
        "--smol_scu_cached_rot_mode",
        type=str,
        choices=["local_d2", "global_iso"],
        default="local_d2",
        help="Cached-step rotation noise mode under SCU ('local_d2' = Option R1 anisotropic local D2; 'global_iso' = Option R2 isotropic ablation).",
    )
    parser.add_argument(
        "--smol_stage3_prune_mode",
        type=str,
        choices=["opacity", "d_l1_rel", "d_l1_abs"],
        default="opacity",
        help="Stage 3 compaction pruning criterion ('opacity': baseline avg_opacity; 'd_l1_rel': exact CUDA D_L1 / train_L1 < threshold; 'd_l1_abs': exact CUDA D_L1 < threshold).",
    )
    parser.add_argument(
        "--smol_stage3_d1_threshold",
        type=float,
        default=0.0,
        help="Dimensionless threshold for Stage 3 CUDA D_L1 pruning (used when --smol_stage3_prune_mode != 'opacity').",
    )
    parser.add_argument(
        "--smol_stage3_d1_max_round_frac",
        type=float,
        default=0.35,
        help="Maximum fraction of active Gaussians pruned per Stage 3 round (co-redundancy guard; dead/zero-impact splats are always removed).",
    )
    parser.add_argument(
        "--smol_stage3_d1_stop_step",
        type=int,
        default=19500,
        help="Last completed step at which Stage 3 D_L1 pruning runs (steps between stop_step and 20000 act as clean polish before Stage 4).",
    )
    parser.add_argument(
        "--smol_stage3_d1_dead_eps",
        type=float,
        default=1e-10,
        help="Unconditional zero-impact D_L1 / W_sum dead-splat threshold in Stage 3 D_L1 pruning.",
    )
    parser.add_argument(
        "--smol_densify_percent_dense",
        type=float,
        default=0.01,
        help="Dimensionless clone/split scale threshold ratio relative to scene_extent.",
    )
    parser.add_argument(
        "--smol_stage2_d1_start_step",
        type=int,
        default=2000,
        help="First completed step for Stage 2 periodic gentle CUDA D_L1 pruning (default 2000).",
    )
    parser.add_argument(
        "--smol_stage2_d1_interval",
        type=int,
        default=1500,
        help="Stage 2 periodic gentle CUDA D_L1 pruning interval (default 1500; 0 disables).",
    )
    parser.add_argument(
        "--smol_stage2_d1_stop_step",
        type=int,
        default=12500,
        help="Last completed step for Stage 2 periodic gentle CUDA D_L1 pruning (default 12500, leaving 2500 steps polish before 15k).",
    )
    parser.add_argument(
        "--smol_stage2_d1_threshold",
        type=float,
        default=2e-8,
        help="Dimensionless d_l1_abs threshold for Stage 2 periodic gentle CUDA D_L1 pruning (default 2e-8).",
    )
    parser.add_argument(
        "--smol_stage2_d1_max_round_frac",
        type=float,
        default=0.35,
        help="Per-round active prune fraction cap for Stage 2 periodic CUDA D_L1 pruning.",
    )
    parser.add_argument(
        "--smol_depth_var_interval",
        type=int,
        default=4,
        help="Step interval for computing ray depth compactness loss (default 4).",
    )
    parser.add_argument(
        "--smol_scale_step_mode",
        type=str,
        choices=["shared", "dual"],
        default="shared",
        help="Scale quantization step mode ('shared': 1 step Q_s; 'dual': Q_s1 for l1 and Q_delta for d12/d23).",
    )
    parser.add_argument(
        "--smol_q_base_s1",
        type=float,
        default=None,
        help="Optional Q_base override for primary scale l1 in dual-step mode (defaults to --smol_q_base_scaling).",
    )
    parser.add_argument(
        "--smol_q_base_delta",
        type=float,
        default=None,
        help="Optional Q_base override for shape deltas (d12, d23) in dual-step mode (defaults to --smol_q_base_scaling).",
    )
    parser.add_argument(
        "--smol_mlp_oct_bias_init",
        type=float,
        default=None,
        help="Optional hidden-layer bias initialization value for mlp_oct (default keeps PyTorch Kaiming init).",
    )
    parser.add_argument(
        "--smol_override_lr_on_resume",
        action="store_true",
        default=False,
        help="Rebuild base model LR configs/schedulers from CLI opt flags after loading --start_checkpoint.",
    )
    parser.add_argument(
        "--smol_compaction_min_opacity",
        type=float,
        default=None,
        help="Optional Stage 3 compaction-only opacity pruning threshold override (default keeps --min_opacity).",
    )
    parser.add_argument(
        "--smol_canonicalize_at_step",
        type=int,
        default=0,
        help=(
            "Optional step (>0, e.g. 18000) to perform one-shot Sigma-invariant joint scale+rotation "
            "canonicalization from unordered_log to canonical_ordered via pure-MLP distillation."
        ),
    )
    parser.add_argument(
        "--smol_canonicalize_distill_steps",
        type=int,
        default=800,
        help="Number of pure-MLP covariance-weighted distillation steps during joint canonicalization.",
    )
    parser.add_argument(
        "--smol_canonicalize_rotation_mode",
        type=str,
        default="canonical_qw_max",
        choices=["canonical_qw_max", "min_angle"],
        help="Quaternion compensation domain during joint canonicalization (default: 48-fold canonical_qw_max).",
    )
    parser.add_argument(
        "--smol_scale_order_lambda",
        type=float,
        default=0.0,
        help="Smooth soft scale ordering loss weight (sum of ReLU(u1-u0)^2 + ReLU(u2-u1)^2) for unordered_log.",
    )
    parser.add_argument(
        "--smol_scale_order_start_step",
        type=int,
        default=500,
        help="Global step at which soft scale ordering regularization activates.",
    )
    parser.add_argument(
        "--smol_scale_order_ramp_steps",
        type=int,
        default=2000,
        help="Linear warmup steps for soft scale ordering regularization.",
    )
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    model_path = args.model_path
    os.makedirs(model_path, exist_ok=True)

    logger = get_logger(model_path)
    logger.info(f"args: {args}")

    if args.gpu != "-1":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        os.system("echo $CUDA_VISIBLE_DEVICES")
        logger.info(f"using GPU {args.gpu}")

    representation = str(getattr(args, "representation", "geometry_gs")).lower()
    if representation in ("geometry_gs", "geometry-gs"):
        representation = "smol"
    if representation != "smol":
        raise ValueError(
            f"Unsupported representation {args.representation!r}. "
            "Expected 'geometry_gs' or 'smol'."
        )

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    if int(args.iterations) != 30_000:
        logger.warning(
            "--iterations=%d is ignored by Smol Stage 1-3; --smol_target_steps=%d controls stopping.",
            int(args.iterations),
            int(args.smol_target_steps),
        )
    from utils.smol_stage_entry import run_smol_stage_training

    final_ckpt = run_smol_stage_training(
        cli_args=args,
        dataset=lp.extract(args),
        opt=op.extract(args),
        pipe=pp.extract(args),
        logger=logger,
    )
    logger.info(
        "Smol training complete (target_steps=%d): %s",
        int(args.smol_target_steps),
        final_ckpt,
    )
    if int(args.smol_target_steps) <= 20_000:
        logger.info("Feature compression was not started.")
    for handler in logger.handlers:
        handler.flush()
    sys.exit(0)
