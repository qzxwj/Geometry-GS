"""Run and verify Smol-GS Stage 4 (20k-30k Feature Compression Training) on tandt/truck.

Usage:
  Smoke test (20 steps):
    CUDA_VISIBLE_DEVICES=3 /home/lsh/Documents/miniconda3/envs/HAC++/bin/python \
      tests/run_step6_7_feature_compression.py --target-steps 20020 \
      --out-dir outputs/smol_stage4_truck_r2_smoke --log-interval 5

  Official 20k -> 30k run:
    CUDA_VISIBLE_DEVICES=3 /home/lsh/Documents/miniconda3/envs/HAC++/bin/python \
      tests/run_step6_7_feature_compression.py --target-steps 30000 \
      --out-dir outputs/smol_stage4_truck_r2 --log-interval 50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import lpips
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from arguments import ModelParams, OptimizationParams, PipelineParams
from scene.smol_gaussian_model import SmolGaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.smol_feature_compression import (
    SmolFeatureCompressionConfig,
    SmolFeatureCompressionHooks,
    _render_and_score_views,
    evaluate_stage4_snapshot,
    run_real_attribute_bitrate_snapshot,
)
from utils.smol_scheduler import SmolStageScheduleConfig, SmolStageTrainer, SmolTrainerConfig
from utils.smol_stage_entry import _load_scene_info
from utils.smol_adc import SmolDensificationConfig, SmolPruningConfig, SmolOpacityRegularizationConfig, resolve_invisible_steps_threshold


DEFAULT_CKPT_20K = os.path.join(
    ROOT_DIR,
    "outputs/smol_stage123_truck/checkpoints/stage_ckpt_step20000.pth",
)
DEFAULT_SCENE_PATH = os.path.join(ROOT_DIR, "data/tandt/truck")
DEFAULT_OUT_DIR = os.path.join(ROOT_DIR, "outputs/smol_stage4_truck")


def _build_trainer_from_20k(
    ckpt_path: str,
    scene_path: str,
    resolution: int = -1,
    seed: int = 0,
    lambda_q: float = 5e-4,
    white_background: bool = False,
    images: str = "images",
    lod: int = 0,
    eval_split: bool = True,
) -> tuple:
    parser = argparse.ArgumentParser()
    mp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    raw = [
        "-s",
        scene_path,
        "-r",
        str(resolution),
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
    dataset = mp.extract(parsed)
    opt_args = op.extract(parsed)
    pipe = pp.extract(parsed)

    scene_info = _load_scene_info(dataset)
    train_cams = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
    test_cams = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)
    spatial_lr_scale = float(scene_info.nerf_normalization["radius"])
    scene_center = tuple(float(-v) for v in scene_info.nerf_normalization["translate"])
    bg_color = (1.0, 1.0, 1.0) if bool(dataset.white_background) else (0.0, 0.0, 0.0)

    schedule = SmolStageScheduleConfig(
        warmup_end=500,
        densification_end=15000,
        compaction_end=20000,
        feature_compression_end=30000,
        coordinate_compression_end=35000,
        lambda_ssim=0.2,
        lambda_opacity=3e-7,
        lambda_q=float(lambda_q),
        lr_decay_max_steps=30000,
    )
    trainer_cfg = SmolTrainerConfig(
        schedule=schedule,
        densify=SmolDensificationConfig(
            gradient_threshold=float(opt_args.densify_grad_threshold),
            min_grad_observations=1,
            max_sampling_scale=2.0 * spatial_lr_scale,
        ),
        prune=SmolPruningConfig(
            opacity_threshold=float(opt_args.min_opacity),
            invisible_steps_threshold=resolve_invisible_steps_threshold(len(train_cams)),
            max_distance_from_center=100.0 * spatial_lr_scale,
            scene_center=scene_center,
        ),
        opacity_reg=SmolOpacityRegularizationConfig(
            lambda_opacity=schedule.lambda_opacity,
            chunk_size=262144,
            use_checkpoint=False,
            mode="full",
        ),
        use_prefilter=True,
        grad_space="viewspace",
        bg_color=bg_color,
        seed=int(seed),
        require_octree_pe=True,
        log_scale_min=-12.0,
        log_scale_max=5.0,
    )

    model = SmolGaussianModel(
        feat_dim=int(dataset.smol_feat_dim),
        positional_encoding="octree",
        device="cuda",
    )
    model.create_from_pcd(scene_info.point_cloud, spatial_lr_scale=spatial_lr_scale)
    model.training_setup(opt_args)

    hooks = SmolFeatureCompressionHooks(SmolFeatureCompressionConfig())
    trainer = SmolStageTrainer(
        model=model,
        train_cameras=train_cams,
        pipe=pipe,
        config=trainer_cfg,
        compression_hooks=hooks,
    )
    ckpt_payload = torch.load(ckpt_path, map_location="cpu")
    restored_step = trainer.restore_checkpoint(
        ckpt_payload,
        override_lambda_q=float(lambda_q),
    )
    if restored_step != 20000:
        raise RuntimeError(f"Expected 20k checkpoint, got global_step={restored_step}.")
    return trainer, train_cams, test_cams, pipe, opt_args, dataset, scene_info


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Smol-GS Stage 4 (20k-30k) Feature Compression.")
    ap.add_argument("--ckpt-20k", default=DEFAULT_CKPT_20K)
    ap.add_argument("--scene-path", default=DEFAULT_SCENE_PATH)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--target-steps", type=int, default=30000)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--resolution", type=int, default=-1)
    ap.add_argument("--images", type=str, default="images")
    ap.add_argument("--lod", type=int, default=0)
    ap.add_argument("--white_background", action="store_true", default=False)
    ap.add_argument("--no-eval", action="store_true", default=False)
    ap.add_argument("--lambda-q", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--finalize-from-checkpoints",
        action="store_true",
        default=False,
        help="Evaluate existing 20k_init/25k/30k checkpoints and stage4_log.jsonl without overwriting checkpoints.",
    )
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Step 6.7 training.")
    target_steps = int(args.target_steps)
    if not (20000 < target_steps <= 30000):
        raise ValueError(f"--target-steps must be in (20000, 30000], got {target_steps}.")

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "stage4_log.jsonl")
    summary_path = os.path.join(args.out_dir, "step6_7_summary.json")

    trainer, train_cams, test_cams, pipe, _opt, _dataset, _scene_info = _build_trainer_from_20k(
        ckpt_path=args.ckpt_20k,
        scene_path=args.scene_path,
        resolution=int(args.resolution),
        seed=int(args.seed),
        lambda_q=float(args.lambda_q),
        white_background=bool(args.white_background),
        images=str(args.images),
        lod=int(args.lod),
        eval_split=not bool(args.no_eval),
    )
    model = trainer.model
    lpips_fn = lpips.LPIPS(net="vgg").to(model.device).eval()

    # 1. Verify pre-compression 20k unquantized baseline BEFORE attaching new modules
    with torch.no_grad():
        baseline_20k_unq = _render_and_score_views(
            model=model,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=trainer.bg_color,
            use_prefilter=True,
            lpips_fn=lpips_fn,
        )
    print(
        f"[Step 6.7] 20k Baseline (pre-compression): N={model.num_gaussians} "
        f"PSNR={baseline_20k_unq['psnr']:.4f} SSIM={baseline_20k_unq['ssim']:.4f} "
        f"LPIPS={baseline_20k_unq['lpips']:.4f}",
        flush=True,
    )

    # Snapshot 8 original optimizer groups' Adam state before attaching Hash + MLP_h
    adam_step_before = {
        g["name"]: int(model.optimizer.state.get(g["params"][0], {}).get("step", 0))
        for g in model.optimizer.param_groups
    }

    # 2. Initialize Stage 4 (Binary Hash Grid + MLP_h) and verify 10 groups
    init_info = trainer.ensure_feature_compression_initialized()
    lrs_20k = model.update_learning_rate(20000)
    adam_step_after = {
        g["name"]: int(model.optimizer.state.get(g["params"][0], {}).get("step", 0))
        for g in model.optimizer.param_groups
    }
    for name, val in adam_step_before.items():
        if adam_step_after[name] != val:
            raise RuntimeError(f"Original Adam step changed for group {name}: {val} -> {adam_step_after[name]}.")

    if args.finalize_from_checkpoints:
        ckpt_20k_init = os.path.join(ckpt_dir, "stage_ckpt_step20000_init.pth")
        ckpt_25k = os.path.join(ckpt_dir, "stage_ckpt_step25000.pth")
        ckpt_30k = os.path.join(ckpt_dir, "stage_ckpt_step30000.pth")
        for req_p in (ckpt_20k_init, ckpt_25k, ckpt_30k, log_path):
            if not os.path.exists(req_p):
                raise FileNotFoundError(f"Missing required artifact for finalize-from-checkpoints: {req_p}")

        with open(log_path, "r", encoding="utf-8") as lf:
            logged_entries = [json.loads(line) for line in lf if line.strip()]

        peak_vals = [
            float(e["compression_metrics"]["gpu_memory_peak_mb"])
            for e in logged_entries
            if isinstance(e.get("compression_metrics"), dict)
            and e["compression_metrics"].get("gpu_memory_peak_mb") is not None
        ]
        iter_vals = [
            float(e["compression_metrics"]["iter_time_ms"])
            for e in logged_entries
            if isinstance(e.get("compression_metrics"), dict)
            and e["compression_metrics"].get("iter_time_ms") is not None
        ]
        peak_gpu_mb = max(peak_vals) if peak_vals else 0.0
        avg_iter_ms = sum(iter_vals) / max(1, len(iter_vals))
        total_train_sec = float(os.path.getmtime(ckpt_30k) - os.path.getmtime(ckpt_20k_init))

        saved_checkpoints = {
            "20000_init": os.path.abspath(ckpt_20k_init),
            "25000": os.path.abspath(ckpt_25k),
            "30000": os.path.abspath(ckpt_30k),
        }
        eval_snapshots = {}
        bitrate_snapshots = {}

        trainer.load_checkpoint(ckpt_20k_init)
        eval_snapshots["20000"] = evaluate_stage4_snapshot(
            model=model,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=trainer.bg_color,
            use_prefilter=True,
            eval_unquantized=False,
            lpips_fn=lpips_fn,
        )
        eval_snapshots["20000"]["unquantized_metrics"] = baseline_20k_unq
        bitrate_snapshots["20000"] = run_real_attribute_bitrate_snapshot(model, verify_decode=True)

        for step_str, cpath in (("25000", ckpt_25k), ("30000", ckpt_30k)):
            trainer.load_checkpoint(cpath)
            eval_snapshots[step_str] = evaluate_stage4_snapshot(
                model=model,
                test_cams=test_cams,
                pipe=pipe,
                bg_color=trainer.bg_color,
                use_prefilter=True,
                eval_unquantized=True,
                lpips_fn=lpips_fn,
            )
            bitrate_snapshots[step_str] = run_real_attribute_bitrate_snapshot(model, verify_decode=True)

        # Reload 30k into fresh trainer and check Stage 5 refusal
        model_re = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
        model_re.create_from_pcd(_scene_info.point_cloud, spatial_lr_scale=model.spatial_lr_scale)
        model_re.training_setup(_opt)
        trainer_re = SmolStageTrainer(
            model_re,
            train_cams,
            pipe,
            trainer.config,
            compression_hooks=SmolFeatureCompressionHooks(),
        )
        re_step = trainer_re.load_checkpoint(ckpt_30k)
        stage5_blocked = False
        try:
            trainer_re.scheduler.validate_step_runnable(30000)
        except NotImplementedError:
            stage5_blocked = True
        reloaded_check = {
            "restored_step": int(re_step),
            "num_gaussians": int(model_re.num_gaussians),
            "num_optimizer_groups": len(model_re.optimizer.param_groups),
            "has_entropy_context": bool(model_re.has_entropy_context),
            "has_hash_bound": bool(model_re.entropy_context.has_hash_bound),
            "has_aabb": bool(model_re.aabb is not None),
            "xyz_exact_match": bool(torch.equal(model_re._xyz, model._xyz)),
            "feature_exact_match": bool(torch.equal(model_re._feature, model._feature)),
            "scaling_exact_match": bool(
                torch.equal(model_re._scaling_controller, model._scaling_controller)
            ),
            "stage5_coordinate_quantization_refused": stage5_blocked,
        }
        del model_re, trainer_re

        summary = {
            "ckpt_20k_source": os.path.abspath(args.ckpt_20k),
            "scene_path": os.path.abspath(args.scene_path),
            "resolution": int(args.resolution),
            "target_steps": 30000,
            "completed_steps": int(trainer.global_step),
            "num_train_cameras": len(train_cams),
            "num_test_cameras": len(test_cams),
            "num_gaussians_initial": int(model.num_gaussians),
            "num_gaussians_final": int(model.num_gaussians),
            "total_train_sec": float(total_train_sec),
            "avg_ms_per_step": float(total_train_sec * 1000.0 / 10000.0),
            "avg_logged_iter_ms": float(avg_iter_ms),
            "peak_gpu_memory_mb": float(peak_gpu_mb),
            "baseline_20k_unquantized": baseline_20k_unq,
            "init_info": init_info,
            "lrs_at_20000_init": lrs_20k,
            "optimizer_group_count": len(model.optimizer.param_groups),
            "optimizer_group_names": [g["name"] for g in model.optimizer.param_groups],
            "adam_steps_preserved_on_attach": adam_step_after,
            "saved_checkpoints": saved_checkpoints,
            "eval_snapshots": eval_snapshots,
            "bitrate_snapshots": bitrate_snapshots,
            "reload_verification_30k": reloaded_check,
            "stage4_log_path": os.path.abspath(log_path),
            "num_logged_entries": len(logged_entries),
        }
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"[Step 6.7] Finalized summary written to {summary_path}", flush=True)
        return

    # Save 20k_init checkpoint
    ckpt_20k_init = os.path.join(ckpt_dir, "stage_ckpt_step20000_init.pth")
    trainer.save_checkpoint(ckpt_20k_init)

    # 3. Initial 20k hard-quantized evaluation & real attribute bitrate snapshot
    eval_snapshots: Dict[str, Any] = {}
    bitrate_snapshots: Dict[str, Any] = {}

    eval_snapshots["20000"] = evaluate_stage4_snapshot(
        model=model,
        test_cams=test_cams,
        pipe=pipe,
        bg_color=trainer.bg_color,
        use_prefilter=True,
        eval_unquantized=False,
        lpips_fn=lpips_fn,
    )
    eval_snapshots["20000"]["unquantized_metrics"] = baseline_20k_unq
    bitrate_snapshots["20000"] = run_real_attribute_bitrate_snapshot(model, verify_decode=True)
    print(
        f"[Step 6.7] 20k-init eval_hard PSNR={eval_snapshots['20000']['hard_quantized_metrics']['psnr']:.4f} "
        f"rate={eval_snapshots['20000']['rate_metrics']['rate_total_bits_per_splat']:.4f} bits/splat "
        f"real_attr={bitrate_snapshots['20000']['actual_bits']['actual_attr_bits_per_splat']:.4f} bits/splat",
        flush=True,
    )

    # Milestones
    eval_steps = {22500, 25000, 27500, 30000, target_steps}
    unq_eval_steps = {25000, 30000, target_steps}
    bitrate_steps = {25000, 30000, target_steps}
    ckpt_steps = {25000, 30000, target_steps}

    saved_checkpoints: Dict[str, str] = {"20000_init": os.path.abspath(ckpt_20k_init)}
    n_initial = int(model.num_gaussians)
    torch.cuda.reset_peak_memory_stats()
    t_train0 = time.perf_counter()

    logged_entries: List[Dict[str, Any]] = []
    with open(log_path, "w", encoding="utf-8") as log_f:
        while trainer.global_step < target_steps:
            next_completed = trainer.global_step + 1
            should_log = (
                (next_completed % int(args.log_interval) == 0)
                or next_completed in (20001, 20002, 20005, 20010, target_steps)
            )
            entry = trainer.run_single_iteration(collect_compression_metrics=should_log)
            if int(entry["num_gaussians"]) != n_initial:
                raise RuntimeError(
                    f"Gaussian count changed during Stage 4 at step {next_completed}: "
                    f"{n_initial} -> {entry['num_gaussians']}."
                )

            if should_log:
                log_f.write(json.dumps(entry) + "\n")
                logged_entries.append(entry)
                if next_completed <= 20020 or next_completed % 500 == 0 or next_completed == target_steps:
                    losses = entry["losses"]
                    cm = entry["compression_metrics"]
                    print(
                        f"step={next_completed} N={entry['num_gaussians']} "
                        f"recon={losses['recon_loss']:.5f} "
                        f"rate_f={losses['rate_f']:.3f} rate_s={losses['rate_s']:.3f} "
                        f"rate={losses['rate_loss']:.3f} total={losses['total_loss']:.5f} "
                        f"psnr={losses['train_psnr']:.3f} "
                        f"hash_g={cm['hash_grad_norm']:.4e} mlp_h_g={cm['mlp_h_grad_norm']:.4e} "
                        f"lr_h={entry['learning_rates']['hash']:.6e} "
                        f"t={cm['iter_time_ms']:.1f}ms",
                        flush=True,
                    )
            trainer.history.clear()

            if next_completed in eval_steps:
                ev = evaluate_stage4_snapshot(
                    model=model,
                    test_cams=test_cams,
                    pipe=pipe,
                    bg_color=trainer.bg_color,
                    use_prefilter=True,
                    eval_unquantized=(next_completed in unq_eval_steps),
                    lpips_fn=lpips_fn,
                )
                eval_snapshots[str(next_completed)] = ev
                hm = ev["hard_quantized_metrics"]
                print(
                    f"[Eval step={next_completed}] hard_PSNR={hm['psnr']:.4f} "
                    f"hard_SSIM={hm['ssim']:.4f} hard_LPIPS={hm.get('lpips', -1):.4f} "
                    f"rate={ev['rate_metrics']['rate_total_bits_per_splat']:.4f} bits/splat",
                    flush=True,
                )

            if next_completed in bitrate_steps:
                br = run_real_attribute_bitrate_snapshot(model, verify_decode=True)
                bitrate_snapshots[str(next_completed)] = br
                print(
                    f"[Bitrate step={next_completed}] attr_bytes={br['actual_bytes']['attributes_only_bytes']} "
                    f"actual={br['actual_bits']['actual_attr_bits_per_splat']:.4f} bits/splat "
                    f"(NLL={br['nll_estimated_bits']['bits_per_splat']:.4f}, "
                    f"ratio={br['actual_bits']['actual_to_nll_ratio']:.4f})",
                    flush=True,
                )

            if next_completed in ckpt_steps:
                cpath = os.path.join(ckpt_dir, f"stage_ckpt_step{next_completed}.pth")
                trainer.save_checkpoint(cpath)
                saved_checkpoints[str(next_completed)] = os.path.abspath(cpath)

    total_train_sec = time.perf_counter() - t_train0
    peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))

    # 4. Verify final checkpoint reloadability and Stage 5 refusal (without running coordinate quant)
    final_ckpt_path = saved_checkpoints[str(target_steps)]
    reloaded_check: Dict[str, Any] = {}
    if target_steps == 30000:
        model_re = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
        model_re.create_from_pcd(_scene_info.point_cloud, spatial_lr_scale=model.spatial_lr_scale)
        model_re.training_setup(_opt)
        trainer_re = SmolStageTrainer(
            model_re,
            train_cams,
            pipe,
            trainer.config,
            compression_hooks=SmolFeatureCompressionHooks(),
        )
        re_step = trainer_re.load_checkpoint(final_ckpt_path)
        stage5_blocked = False
        try:
            trainer_re.scheduler.validate_step_runnable(30000)
        except NotImplementedError:
            stage5_blocked = True
        reloaded_check = {
            "restored_step": int(re_step),
            "num_gaussians": int(model_re.num_gaussians),
            "num_optimizer_groups": len(model_re.optimizer.param_groups),
            "has_entropy_context": bool(model_re.has_entropy_context),
            "has_hash_bound": bool(model_re.entropy_context.has_hash_bound),
            "has_aabb": bool(model_re.aabb is not None),
            "xyz_exact_match": bool(torch.equal(model_re._xyz, model._xyz)),
            "feature_exact_match": bool(torch.equal(model_re._feature, model._feature)),
            "scaling_exact_match": bool(
                torch.equal(model_re._scaling_controller, model._scaling_controller)
            ),
            "stage5_coordinate_quantization_refused": stage5_blocked,
        }
        del model_re, trainer_re

    summary = {
        "ckpt_20k_source": os.path.abspath(args.ckpt_20k),
        "scene_path": os.path.abspath(args.scene_path),
        "resolution": int(args.resolution),
        "target_steps": int(target_steps),
        "completed_steps": int(trainer.global_step),
        "num_train_cameras": len(train_cams),
        "num_test_cameras": len(test_cams),
        "num_gaussians_initial": n_initial,
        "num_gaussians_final": int(model.num_gaussians),
        "total_train_sec": float(total_train_sec),
        "avg_ms_per_step": float(total_train_sec * 1000.0 / float(target_steps - 20000)),
        "peak_gpu_memory_mb": peak_gpu_mb,
        "baseline_20k_unquantized": baseline_20k_unq,
        "init_info": init_info,
        "lrs_at_20000_init": lrs_20k,
        "optimizer_group_count": len(model.optimizer.param_groups),
        "optimizer_group_names": [g["name"] for g in model.optimizer.param_groups],
        "adam_steps_preserved_on_attach": adam_step_after,
        "saved_checkpoints": saved_checkpoints,
        "eval_snapshots": eval_snapshots,
        "bitrate_snapshots": bitrate_snapshots,
        "reload_verification_30k": reloaded_check,
        "stage4_log_path": os.path.abspath(log_path),
        "num_logged_entries": len(logged_entries),
    }
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[Step 6.7] Completed target_steps={target_steps}. Summary written to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
