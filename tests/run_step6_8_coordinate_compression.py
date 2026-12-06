"""Step 6.8 runner: Stage 5 (30k-35k) Coordinate Compression Training & Final Bitstream Verification."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from argparse import ArgumentParser
from typing import Any, Dict, List

import lpips
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from scene.smol_gaussian_model import SmolGaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.smol_adc import (
    SmolDensificationConfig,
    SmolOpacityRegularizationConfig,
    SmolPruningConfig,
    resolve_invisible_steps_threshold,
)
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
    evaluate_stage5_boundary_abcd,
    export_stage5_bitstreams,
)
from utils.smol_feature_compression import evaluate_stage4_snapshot
from utils.smol_scheduler import (
    SmolStageScheduleConfig,
    SmolStageTrainer,
    SmolTrainerConfig,
)
from utils.smol_stage_entry import _load_scene_info
from utils.system_utils import mkdir_p


DEFAULT_CKPT_30K = os.path.join(
    REPO_ROOT,
    "outputs/smol_stage4_truck/checkpoints/stage_ckpt_step30000.pth",
)
DEFAULT_SOURCE_PATH = os.path.join(REPO_ROOT, "data/tandt/truck")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "outputs/smol_stage5_truck")


def _build_args(
    source_path: str,
    model_path: str,
    resolution: int,
    eval_split: bool,
    white_background: bool = False,
    images: str = "images",
    lod: int = 0,
):
    parser = ArgumentParser(description="Smol-GS Step 6.8 internal dataset/opt/pipe parser")
    mp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    raw = [
        "--source_path",
        source_path,
        "--model_path",
        model_path,
        "--resolution",
        str(int(resolution)),
        "--images",
        str(images),
        "--lod",
        str(int(lod)),
    ]
    if white_background:
        raw.append("--white_background")
    if eval_split:
        raw.append("--eval")
    else:
        raw.append("--no_eval")
    parsed = parser.parse_args(raw)
    return mp.extract(parsed), op.extract(parsed), pp.extract(parsed)


def _create_empty_trainer_for_30k(
    dataset: Any,
    opt: Any,
    pipe: Any,
    scene_info: Any,
    train_cams: List[Any],
    seed: int,
    use_prefilter: bool,
) -> SmolStageTrainer:
    spatial_lr_scale = float(scene_info.nerf_normalization["radius"])
    scene_center = tuple(float(-v) for v in scene_info.nerf_normalization["translate"])
    bg_color = (1.0, 1.0, 1.0) if bool(dataset.white_background) else (0.0, 0.0, 0.0)
    schedule = SmolStageScheduleConfig(lambda_ssim=float(opt.lambda_dssim))

    model = SmolGaussianModel(
        feat_dim=int(dataset.smol_feat_dim),
        feat_init_std=float(dataset.smol_feat_init_std),
        scale_xyz_lr_by_extent=bool(opt.smol_scale_xyz_lr_by_extent),
        octree_depth=int(dataset.smol_octree_depth),
        octree_embedding_dim=int(dataset.smol_octree_embedding_dim),
        pos_enc_dim=int(dataset.smol_pos_enc_dim),
        mlp_hidden_dim=int(dataset.smol_mlp_hidden_dim),
        octree_hidden_dim=int(dataset.smol_octree_hidden_dim),
        mlp_num_layers=int(dataset.smol_mlp_num_layers),
        positional_encoding="octree",
        aabb_update_mode="dynamic",
        device="cuda",
    )
    model.create_from_pcd(scene_info.point_cloud, spatial_lr_scale=spatial_lr_scale)
    model.training_setup(opt)

    trainer_cfg = SmolTrainerConfig(
        schedule=schedule,
        densify=SmolDensificationConfig(
            gradient_threshold=float(opt.densify_grad_threshold),
            min_grad_observations=1,
            max_sampling_scale=2.0 * spatial_lr_scale,
        ),
        prune=SmolPruningConfig(
            opacity_threshold=float(opt.min_opacity),
            invisible_steps_threshold=resolve_invisible_steps_threshold(len(train_cams)),
            max_distance_from_center=100.0 * spatial_lr_scale,
            scene_center=scene_center,
        ),
        opacity_reg=SmolOpacityRegularizationConfig(
            lambda_opacity=schedule.lambda_opacity,
            chunk_size=65536,
            use_checkpoint=False,
            mode="full",
        ),
        use_prefilter=bool(use_prefilter),
        grad_space="viewspace",
        bg_color=bg_color,
        seed=int(seed),
        require_octree_pe=True,
        log_scale_min=-12.0,
        log_scale_max=5.0,
    )
    hooks = SmolCoordinateCompressionHooks(
        SmolCoordinateCompressionConfig(
            octree_depth=16,
            dedup_policy="first",
            freeze_xyz=True,
        )
    )
    return SmolStageTrainer(
        model=model,
        train_cameras=train_cams,
        pipe=pipe,
        config=trainer_cfg,
        compression_hooks=hooks,
    )


def _optimizer_summary(model: SmolGaussianModel) -> Dict[str, Any]:
    groups = []
    for g in model.optimizer.param_groups:
        n_params = sum(int(p.numel()) for p in g["params"])
        groups.append(
            {
                "name": str(g.get("name", "")),
                "lr": float(g.get("lr", 0.0)),
                "num_tensors": len(g["params"]),
                "numel": int(n_params),
                "requires_grad": [bool(p.requires_grad) for p in g["params"]],
                "shapes": [list(p.shape) for p in g["params"]],
            }
        )
    adam_state_shapes = {}
    for g in model.optimizer.param_groups:
        name = str(g.get("name", ""))
        for p in g["params"]:
            st = model.optimizer.state.get(p)
            if st is not None and "exp_avg" in st:
                adam_state_shapes[name] = {
                    "step": int(st["step"].item()) if torch.is_tensor(st["step"]) else int(st["step"]),
                    "exp_avg_shape": list(st["exp_avg"].shape),
                    "exp_avg_sq_shape": list(st["exp_avg_sq"].shape),
                }
    return {
        "num_groups": len(groups),
        "groups": groups,
        "adam_state_summary": adam_state_shapes,
        "xyz_requires_grad": bool(model._xyz.requires_grad),
    }


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def run_step6_8(args: argparse.Namespace) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run Step 6.8.")

    mkdir_p(args.out_dir)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    mkdir_p(ckpt_dir)
    log_path = os.path.join(args.out_dir, "stage5_log.jsonl")
    summary_path = os.path.join(args.out_dir, "step6_8_summary.json")

    dataset, opt, pipe = _build_args(
        source_path=args.source_path,
        model_path=args.out_dir,
        resolution=args.resolution,
        eval_split=not args.no_eval,
        white_background=bool(args.white_background),
        images=str(args.images),
        lod=int(args.lod),
    )
    scene_info = _load_scene_info(dataset)
    train_cams = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
    test_cams = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)
    use_prefilter = not bool(args.disable_prefilter)

    trainer = _create_empty_trainer_for_30k(
        dataset=dataset,
        opt=opt,
        pipe=pipe,
        scene_info=scene_info,
        train_cams=train_cams,
        seed=args.seed,
        use_prefilter=use_prefilter,
    )
    loaded_step = trainer.load_checkpoint(
        args.ckpt_30k,
        override_lambda_q=args.lambda_q,
    )
    if loaded_step != 30_000:
        raise RuntimeError(f"Expected 30k checkpoint, got global_step={loaded_step}.")

    model = trainer.model
    model.verify_optimizer_registration()
    if model.geometry_committed or model.xyz_frozen:
        raise RuntimeError("Loaded 30k checkpoint already has committed/frozen geometry.")
    if not model.has_entropy_context or model.aabb is None:
        raise RuntimeError("Loaded 30k checkpoint is missing entropy_context or frozen aabb.")

    opt_before_commit = _optimizer_summary(model)
    lpips_fn = lpips.LPIPS(net="vgg").to(device="cuda").eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    torch.cuda.reset_peak_memory_stats()
    wall_t0 = time.perf_counter()

    abcd_eval = None
    if not args.skip_abcd:
        print("[Step 6.8] Evaluating boundary A / B1 / B2 / C1 / D on 30k checkpoint...", flush=True)
        abcd_eval = evaluate_stage5_boundary_abcd(
            model=model,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=trainer.bg_color,
            lpips_fn=lpips_fn,
            depth=16,
            policy="first",
            use_prefilter=use_prefilter,
        )
        if model.geometry_committed or model.xyz_frozen:
            raise RuntimeError("evaluate_stage5_boundary_abcd unexpectedly mutated model state.")

    print("[Step 6.8] Committing single atomic coordinate quantization + dedup + Morton reorder...", flush=True)
    commit_info = trainer.ensure_coordinate_compression_initialized()
    model.verify_optimizer_registration()
    if not model.geometry_committed or not model.xyz_frozen:
        raise RuntimeError("Stage 5 commit failed to mark geometry_committed and xyz_frozen.")

    opt_after_commit = _optimizer_summary(model)
    committed_xyz_ref = model._xyz.detach().clone()
    committed_n = int(model.num_gaussians)
    committed_morton_ref = model._committed_morton_codes.detach().clone()

    hash_30k_bin_ref = model.entropy_context.hash_grid.get_binary_params(flat=True).detach().clone()
    hash_30k_raw_ref = [
        p.detach().clone() for p in model.entropy_context.hash_grid.parameters()
    ]
    with torch.no_grad():
        hash_feat_30k_ref = model.entropy_context.hash_grid(
            committed_xyz_ref, detach_coords=True
        ).detach().clone()
    mlp_h_30k_ref = [p.detach().clone() for p in model.entropy_context.mlp_h.parameters()]

    ckpt_30k_committed_path = os.path.join(ckpt_dir, "stage_ckpt_step30000_committed.pth")
    trainer.save_checkpoint(ckpt_30k_committed_path)

    total_steps = int(args.target_steps) - 30_000
    if total_steps < 1:
        raise ValueError(f"--target-steps must be > 30000, got {args.target_steps}.")

    mid_eval = None
    mid_ckpt_path = None
    log_rows: List[Dict[str, Any]] = []
    train_t0 = time.perf_counter()

    with open(log_path, "w", encoding="utf-8") as log_handle:
        for local_idx in range(total_steps):
            step_t0 = time.perf_counter()
            next_step = trainer.global_step + 1
            should_log = (
                next_step == 30_001
                or (next_step % args.log_interval == 0)
                or (next_step == int(args.target_steps))
            )
            entry = trainer.run_single_iteration(collect_compression_metrics=should_log)
            trainer.history.clear()
            step_ms = (time.perf_counter() - step_t0) * 1000.0

            if next_step == 32_500 and int(args.target_steps) >= 32_500:
                mid_ckpt_path = os.path.join(ckpt_dir, "stage_ckpt_step32500.pth")
                trainer.save_checkpoint(mid_ckpt_path)
                mid_eval = evaluate_stage4_snapshot(
                    model=model,
                    test_cams=test_cams,
                    pipe=pipe,
                    bg_color=trainer.bg_color,
                    use_prefilter=use_prefilter,
                    eval_unquantized=True,
                    lpips_fn=lpips_fn,
                )
                print(
                    f"[Step 6.8 @ 32500] PSNR_hard={mid_eval['hard_quantized_metrics']['psnr']:.4f}, "
                    f"SSIM={mid_eval['hard_quantized_metrics']['ssim']:.4f}, "
                    f"LPIPS={mid_eval['hard_quantized_metrics']['lpips']:.4f}, "
                    f"rate={mid_eval['rate_metrics']['rate_total_bits_per_splat']:.4f} b/splat",
                    flush=True,
                )

            if should_log:
                if not torch.equal(model._xyz.detach(), committed_xyz_ref):
                    raise RuntimeError(f"Frozen _xyz drifted at global_step={next_step}.")
                if model._xyz.grad is not None or model._xyz.requires_grad:
                    raise RuntimeError(f"Frozen _xyz grad/requires_grad violated at global_step={next_step}.")
                if int(model.num_gaussians) != committed_n:
                    raise RuntimeError(
                        f"Gaussian count changed during Stage 5 at step {next_step}: {model.num_gaussians} != {committed_n}"
                    )
                if entry["densification_enabled"] or entry["pruning_enabled"] or entry["opacity_reg_enabled"]:
                    raise RuntimeError(f"Unexpected ADC/OpacityReg active at Stage 5 step {next_step}.")
                if float(entry["learning_rates"]["xyz"]) != 0.0:
                    raise RuntimeError(f"Expected xyz lr == 0.0, got {entry['learning_rates']['xyz']}.")

                comp = entry.get("compression_metrics") or {}
                losses = entry["losses"]
                row = {
                    "global_step": int(entry["global_step"]),
                    "current_stage": str(entry["current_stage"]),
                    "num_gaussians": int(entry["num_gaussians"]),
                    "total_loss": float(losses["total_loss"]),
                    "recon_loss": float(losses["recon_loss"]),
                    "rate_loss": float(losses["rate_loss"]) if losses.get("rate_loss") is not None else 0.0,
                    "weighted_rate_loss": float(losses["weighted_rate_loss"]) if losses.get("weighted_rate_loss") is not None else 0.0,
                    "rate_total_bits_per_splat": float(losses["rate_loss"]) if losses.get("rate_loss") is not None else 0.0,
                    "feature_bits_per_splat": float(losses["rate_f"]) if losses.get("rate_f") is not None else 0.0,
                    "scaling_bits_per_splat": float(losses["rate_s"]) if losses.get("rate_s") is not None else 0.0,
                    "hash_grad_norm": comp.get("hash_grad_norm"),
                    "mlp_h_grad_norm": comp.get("mlp_h_grad_norm"),
                    "lr_hash": float(entry["learning_rates"].get("hash", 0.0)),
                    "lr_mlp_h": float(entry["learning_rates"].get("mlp_h", 0.0)),
                    "lr_feature": float(entry["learning_rates"].get("feature", 0.0)),
                    "lr_scaling_controller": float(entry["learning_rates"].get("scaling_controller", 0.0)),
                    "lr_xyz": float(entry["learning_rates"].get("xyz", 0.0)),
                    "geometry_committed": bool(entry["geometry_committed"]),
                    "xyz_frozen": bool(entry["xyz_frozen"]),
                    "xyz_bit_exact": True,
                    "step_time_ms": round(step_ms, 3),
                }
                log_rows.append(row)
                log_handle.write(json.dumps(row) + "\n")
                if next_step % max(250, args.log_interval * 5) == 0 or next_step == int(args.target_steps):
                    log_handle.flush()
                    print(
                        f"[step {next_step}/{args.target_steps}] loss={row['total_loss']:.5f} "
                        f"(recon={row['recon_loss']:.5f}, rate={row['rate_loss']:.5f}, "
                        f"bpp_splat={row['rate_total_bits_per_splat']:.3f}, "
                        f"lr_hash={row['lr_hash']:.6f}, {step_ms:.1f} ms)",
                        flush=True,
                    )

    train_elapsed_s = time.perf_counter() - train_t0
    final_step = int(trainer.global_step)
    final_ckpt_path = os.path.join(ckpt_dir, f"stage_ckpt_step{final_step}.pth")
    trainer.save_checkpoint(final_ckpt_path)

    print(f"[Step 6.8] Evaluating final Stage 5 model at step {final_step}...", flush=True)
    final_eval = evaluate_stage4_snapshot(
        model=model,
        test_cams=test_cams,
        pipe=pipe,
        bg_color=trainer.bg_color,
        use_prefilter=use_prefilter,
        eval_unquantized=True,
        lpips_fn=lpips_fn,
    )

    # Measure Hash & MLP_h evolution during 30k-35k fine-tuning
    hash_35k_bin = model.entropy_context.hash_grid.get_binary_params(flat=True).detach()
    flips = int((hash_35k_bin != hash_30k_bin_ref).sum().item())
    total_hash_params = int(hash_30k_bin_ref.numel())
    hash_raw_l2 = math.sqrt(
        sum(
            float((p.detach() - b).float().norm().item()) ** 2
            for b, p in zip(hash_30k_raw_ref, model.entropy_context.hash_grid.parameters())
        )
    )
    with torch.no_grad():
        hash_feat_35k = model.entropy_context.hash_grid(committed_xyz_ref, detach_coords=True).detach()
    hf_diff = (hash_feat_35k - hash_feat_30k_ref).float().abs()
    mlp_h_l2 = math.sqrt(
        sum(
            float((p.detach() - b).float().norm().item()) ** 2
            for b, p in zip(mlp_h_30k_ref, model.entropy_context.mlp_h.parameters())
        )
    )
    context_evolution = {
        "total_hash_parameters": total_hash_params,
        "binary_hash_flips_30k_committed_to_final": flips,
        "binary_hash_flip_ratio": float(flips) / float(total_hash_params),
        "raw_hash_table_l2_delta": hash_raw_l2,
        "hash_feature_mae": float(hf_diff.mean().item()),
        "hash_feature_max_abs": float(hf_diff.max().item()),
        "mlp_h_param_l2_delta": mlp_h_l2,
    }

    reload_check = None
    if not args.skip_reload_check:
        print(f"[Step 6.8] Verifying checkpoint reload from {final_ckpt_path}...", flush=True)
        trainer_re = _create_empty_trainer_for_30k(
            dataset=dataset,
            opt=opt,
            pipe=pipe,
            scene_info=scene_info,
            train_cams=train_cams,
            seed=args.seed,
            use_prefilter=use_prefilter,
        )
        re_step = trainer_re.load_checkpoint(final_ckpt_path)
        m_re = trainer_re.model
        m_re.verify_optimizer_registration()
        re_eval = evaluate_stage4_snapshot(
            model=m_re,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=trainer_re.bg_color,
            use_prefilter=use_prefilter,
            eval_unquantized=False,
            lpips_fn=lpips_fn,
        )
        reload_check = {
            "loaded_global_step": int(re_step),
            "schedule_current_stage": str(trainer_re.scheduler.get_stage_info(re_step).stage_name),
            "geometry_committed": bool(m_re.geometry_committed),
            "xyz_frozen": bool(m_re.xyz_frozen),
            "xyz_requires_grad": bool(m_re._xyz.requires_grad),
            "xyz_bit_exact": bool(torch.equal(m_re._xyz.detach(), committed_xyz_ref)),
            "morton_bit_exact": bool(torch.equal(m_re._committed_morton_codes, committed_morton_ref)),
            "hard_psnr_abs_diff": abs(
                float(re_eval["hard_quantized_metrics"]["psnr"])
                - float(final_eval["hard_quantized_metrics"]["psnr"])
            ),
            "rate_abs_diff": abs(
                float(re_eval["rate_metrics"]["rate_total_bits_per_splat"])
                - float(final_eval["rate_metrics"]["rate_total_bits_per_splat"])
            ),
        }
        del trainer_re
        torch.cuda.empty_cache()

    bitstream_export = None
    if not args.skip_export:
        bitstream_dir = os.path.join(args.out_dir, "final_bitstreams")
        print(f"[Step 6.8] Exporting & verifying final Stage 5 bitstreams in {bitstream_dir}...", flush=True)
        bitstream_export = export_stage5_bitstreams(
            model=model,
            out_dir=bitstream_dir,
            context_batch_size=4096,
            cuda_chunk_size=10000,
            mlp_dtype="float32",
            verify_decode=True,
            verify_subprocess=True,
        )

    peak_mem_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    total_wall_s = time.perf_counter() - wall_t0

    summary = {
        "ckpt_30k": os.path.abspath(args.ckpt_30k),
        "source_path": os.path.abspath(args.source_path),
        "out_dir": os.path.abspath(args.out_dir),
        "resolution": int(args.resolution),
        "num_train_cameras": len(train_cams),
        "num_test_cameras": len(test_cams),
        "target_steps": int(args.target_steps),
        "final_global_step": final_step,
        "train_elapsed_seconds": round(train_elapsed_s, 3),
        "mean_step_time_ms": round((train_elapsed_s * 1000.0) / float(total_steps), 3),
        "total_wall_seconds": round(total_wall_s, 3),
        "peak_cuda_memory_mb": round(peak_mem_mb, 3),
        "optimizer_before_commit": opt_before_commit,
        "commit_info": commit_info,
        "optimizer_after_commit": opt_after_commit,
        "abcd_boundary_eval": abcd_eval,
        "mid_step_eval_32500": mid_eval,
        "final_eval": final_eval,
        "context_evolution_30k_to_final": context_evolution,
        "checkpoint_paths": {
            "step30000_committed": os.path.abspath(ckpt_30k_committed_path),
            "step32500": os.path.abspath(mid_ckpt_path) if mid_ckpt_path else None,
            "final": os.path.abspath(final_ckpt_path),
        },
        "reload_check": reload_check,
        "final_bitstream_export": bitstream_export,
    }
    _write_json(summary_path, summary)
    print(f"[Step 6.8] Done! Summary written to {summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Smol-GS Step 6.8 Stage 5 training.")
    parser.add_argument("--ckpt-30k", type=str, default=DEFAULT_CKPT_30K)
    parser.add_argument("--source-path", type=str, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--images", type=str, default="images")
    parser.add_argument("--lod", type=int, default=0)
    parser.add_argument("--white_background", action="store_true", default=False)
    parser.add_argument("--lambda-q", type=float, default=None)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--disable-prefilter", action="store_true")
    parser.add_argument("--target-steps", type=int, default=35_000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-abcd", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--skip-reload-check", action="store_true")
    args = parser.parse_args()
    run_step6_8(args)


if __name__ == "__main__":
    main()
