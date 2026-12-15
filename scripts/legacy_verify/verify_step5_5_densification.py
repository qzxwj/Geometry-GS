"""Real-scene Step 5.5 diagnostic verification on /home/lsh/Data/xwj/data/tandt/truck."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_smol
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.smol_gaussian_model import SmolGaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
from utils.smol_adc import SmolDensificationConfig, densify_gaussians


@torch.no_grad()
def evaluate_test_psnr(
    model: SmolGaussianModel,
    test_cams: List[Any],
    pipe: PipelineParams,
    bg_color: torch.Tensor,
    max_views: int = 5,
) -> float:
    views = test_cams[:max_views]
    psnr_vals: List[float] = []
    for cam in views:
        pkg = render_smol(cam, model, pipe, bg_color, use_prefilter=True, retain_grad=False)
        rendered = torch.clamp(pkg["render"], 0.0, 1.0)
        gt = torch.clamp(cam.original_image.to(rendered.device), 0.0, 1.0)
        psnr_vals.append(float(psnr(rendered.unsqueeze(0), gt.unsqueeze(0)).mean().item()))
    return float(sum(psnr_vals) / max(1, len(psnr_vals)))


def main() -> None:
    scene_path = "/home/lsh/Data/xwj/data/tandt/truck"
    output_dir = os.path.join(REPO_ROOT, "outputs", "step5_5_verify")
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "step5_5_summary.json")

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    parser = argparse.ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args(["-s", scene_path, "--eval", "--resolution", "2"])

    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)

    scene_info = sceneLoadTypeCallbacks["Colmap"](
        dataset.source_path,
        dataset.images,
        dataset.eval,
        dataset.lod,
    )
    train_cams = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
    test_cams = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)
    spatial_lr_scale = float(scene_info.nerf_normalization["radius"])

    model = SmolGaussianModel(
        feat_dim=8,
        octree_depth=16,
        positional_encoding="octree",
        aabb_update_mode="dynamic",
        device="cuda",
    )
    init_gen = torch.Generator(device="cuda").manual_seed(42)
    model.create_from_pcd(scene_info.point_cloud, spatial_lr_scale=spatial_lr_scale, generator=init_gen)
    model.training_setup(opt)

    bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    densify_cfg = SmolDensificationConfig(
        gradient_threshold=2e-4,
        min_grad_observations=1,
        max_new_gaussians_per_step=None,
    )
    densify_gen = torch.Generator(device="cuda").manual_seed(2026)

    total_steps = 900
    warmup_end_step = 499
    densify_steps = {599, 699, 799, 899}

    torch.cuda.reset_peak_memory_stats()
    view_order = list(range(len(train_cams)))
    rng = random.Random(123)
    rng.shuffle(view_order)
    cursor = 0

    losses: List[float] = []
    densification_events: List[Dict[str, Any]] = []
    eval_psnr_step499 = None
    eval_psnr_step899_pre_densify = None
    eval_psnr_step899_post_densify = None

    start_time = time.perf_counter()

    for step in range(total_steps):
        if cursor >= len(view_order):
            rng.shuffle(view_order)
            cursor = 0
        cam = train_cams[view_order[cursor]]
        cursor += 1

        model.update_learning_rate(step)
        pkg = render_smol(cam, model, pipe, bg_color, use_prefilter=True, retain_grad=True)
        image = pkg["render"]
        gt_image = cam.original_image.to(image.device)

        ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        loss.backward()

        model.update_gaussian_statistics(
            pkg,
            iteration=step,
            collect_grad=True,
            collect_opacity=True,
            grad_space="viewspace",
        )
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        losses.append(float(loss.item()))

        if step == warmup_end_step:
            eval_psnr_step499 = evaluate_test_psnr(model, test_cams, pipe, bg_color, max_views=5)
            model.reset_adc_window_statistics(
                reset_grad=True,
                reset_opacity=False,
                reset_visibility_window=False,
            )

        if step in densify_steps:
            if step == 899:
                eval_psnr_step899_pre_densify = evaluate_test_psnr(
                    model, test_cams, pipe, bg_color, max_views=5
                )

            n_before = model.num_gaussians
            codes_before = model.compute_octree_positional_code()
            event = densify_gaussians(
                model=model,
                viewpoint_camera=cam,
                config=densify_cfg,
                generator=densify_gen,
                reset_grad_stats=True,
            )
            codes_after = model.compute_octree_positional_code()
            changed_existing = int(
                torch.any(codes_after[:n_before] != codes_before, dim=-1).sum().item()
            )
            validation = model.validate_dynamic_state(check_optimizer=True)

            event_record = {
                "step": step,
                "num_before": int(event["num_before"]),
                "num_after": int(event["num_after"]),
                "num_added": int(event["num_added"]),
                "candidate_ratio": float(event["num_added"] / max(1, event["num_before"])),
                "raw_candidate_count": int(event["raw_candidate_count"]),
                "safety_cap_triggered": bool(event["safety_cap_triggered"]),
                "offset_norm_mean": float(event["offset_norm_mean"]),
                "offset_norm_max": float(event["offset_norm_max"]),
                "predicted_scale_mean": float(event["predicted_scale_mean"]),
                "predicted_scale_max": float(event["predicted_scale_max"]),
                "aabb_changed": bool(event["aabb_changed"]),
                "aabb_min_delta": float(event["aabb_min_delta"]),
                "aabb_max_delta": float(event["aabb_max_delta"]),
                "aabb_min": [float(v) for v in model.aabb.xyz_min.detach().cpu().tolist()],
                "aabb_max": [float(v) for v in model.aabb.xyz_max.detach().cpu().tolist()],
                "existing_morton_changed_count": changed_existing,
                "existing_morton_changed_ratio": float(changed_existing / max(1, n_before)),
                "validated_num_gaussians": int(validation["num_gaussians"]),
            }
            densification_events.append(event_record)
            print(
                f"[Step {step}] N: {n_before} -> {event['num_after']} "
                f"(+{event['num_added']}, {100.0 * event_record['candidate_ratio']:.2f}%), "
                f"offset_mean={event['offset_norm_mean']:.5f}, "
                f"scale_mean={event['predicted_scale_mean']:.5f}, "
                f"aabb_changed={event['aabb_changed']}, "
                f"morton_changed={100.0 * event_record['existing_morton_changed_ratio']:.2f}%"
            )

            if step == 899:
                eval_psnr_step899_post_densify = evaluate_test_psnr(
                    model, test_cams, pipe, bg_color, max_views=5
                )

    elapsed_sec = time.perf_counter() - start_time
    peak_gpu_memory_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))

    summary = {
        "scene": scene_path,
        "resolution": 2,
        "train_cams": len(train_cams),
        "test_cams": len(test_cams),
        "spatial_lr_scale": spatial_lr_scale,
        "initial_gaussians": int(scene_info.point_cloud.points.shape[0]),
        "final_gaussians": int(model.num_gaussians),
        "total_steps": total_steps,
        "warmup_steps": 500,
        "densification_steps": sorted(list(densify_steps)),
        "gradient_threshold": densify_cfg.gradient_threshold,
        "min_grad_observations": densify_cfg.min_grad_observations,
        "max_new_gaussians_per_step": densify_cfg.max_new_gaussians_per_step,
        "pruning_enabled": False,
        "opacity_regularization_enabled": False,
        "warmup_tail50_loss": float(sum(losses[450:500]) / 50.0),
        "late_tail50_loss": float(sum(losses[850:900]) / 50.0),
        "eval_psnr_step499": eval_psnr_step499,
        "eval_psnr_step899_pre_densify": eval_psnr_step899_pre_densify,
        "eval_psnr_step899_post_densify": eval_psnr_step899_post_densify,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "total_elapsed_sec": float(elapsed_sec),
        "avg_iter_time_ms": float((elapsed_sec * 1000.0) / total_steps),
        "densification_events": densification_events,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
