"""Three-way compaction diagnostic experiment on /home/lsh/Data/xwj/data/tandt/truck."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

import lpips
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_smol
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.smol_attribute_decoder import build_augmented_feature, compute_viewing_information
from scene.smol_gaussian_model import SmolGaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.image_utils import psnr
from utils.loss_utils import ssim
from utils.smol_adc import (
    SmolDensificationConfig,
    SmolLossConfig,
    SmolOpacityRegularizationConfig,
    SmolPruningConfig,
    compute_smol_training_loss,
    densify_gaussians,
    prune_gaussians_by_criteria,
    resolve_invisible_steps_threshold,
)


@torch.no_grad()
def evaluate_all_test_views(
    model: SmolGaussianModel,
    test_cams: List[Any],
    pipe: PipelineParams,
    bg_color: torch.Tensor,
    lpips_fn: lpips.LPIPS,
) -> Dict[str, float]:
    psnr_vals: List[float] = []
    ssim_vals: List[float] = []
    lpips_vals: List[float] = []

    for cam in test_cams:
        pkg = render_smol(cam, model, pipe, bg_color, use_prefilter=True, retain_grad=False)
        rendered = torch.clamp(pkg["render"], 0.0, 1.0)
        gt = torch.clamp(cam.original_image.to(rendered.device), 0.0, 1.0)

        psnr_vals.append(float(psnr(rendered.unsqueeze(0), gt.unsqueeze(0)).mean().item()))
        ssim_vals.append(float(ssim(rendered, gt).item()))
        lp_val = lpips_fn(rendered.unsqueeze(0) * 2.0 - 1.0, gt.unsqueeze(0) * 2.0 - 1.0)
        lpips_vals.append(float(lp_val.mean().item()))

    return {
        "num_views": len(test_cams),
        "psnr": float(sum(psnr_vals) / max(1, len(psnr_vals))),
        "ssim": float(sum(ssim_vals) / max(1, len(ssim_vals))),
        "lpips": float(sum(lpips_vals) / max(1, len(lpips_vals))),
    }


@torch.no_grad()
def inspect_full_opacity_distribution(
    model: SmolGaussianModel,
    ref_camera: Any,
    chunk_size: int = 262144,
) -> Dict[str, Any]:
    """Compute view-dependent Abs(Tanh) opacity statistics across ALL N Gaussians."""
    n_pts = model.num_gaussians
    if n_pts == 0:
        return {"num_gaussians": 0, "mean_opacity": 0.0, "below_0_005_ratio": 0.0, "histogram_10bins": [0] * 10}

    decoder = model.attribute_decoder
    cam_center = ref_camera.camera_center.to(device=model.device, dtype=model._xyz.dtype)
    octree_code = (
        model.compute_octree_positional_code()
        if model.pos_encoding_mode == "octree_code"
        else None
    )

    chunks: List[torch.Tensor] = []
    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        xyz_c = model._xyz[start:end]
        feat_c = model._feature[start:end]
        code_c = octree_code[start:end] if octree_code is not None else None
        vdir, vdist = compute_viewing_information(xyz_c, cam_center, eps=decoder.view_eps)
        oct_emb, _ = decoder.resolve_octree_embedding(
            num_gaussians=xyz_c.shape[0],
            dtype=feat_c.dtype,
            device=feat_c.device,
            pos_encoding_mode=model.pos_encoding_mode,
            octree_code=code_c,
        )
        aug = build_augmented_feature(feat_c, vdir, vdist, oct_emb)
        opa = torch.abs(decoder.mlp_opacity(aug)).squeeze(-1)
        chunks.append(opa)

    all_opa = torch.cat(chunks, dim=0)
    qs = torch.quantile(
        all_opa,
        torch.tensor([0.10, 0.50, 0.90], dtype=torch.float32, device=all_opa.device),
    )
    hist = torch.histc(all_opa, bins=10, min=0.0, max=1.0).to(torch.int64).cpu().tolist()
    below_thresh = float((all_opa < 0.005).to(torch.float32).mean().item())
    return {
        "num_gaussians": n_pts,
        "mean_opacity": float(all_opa.mean().item()),
        "opacity_sum": float(all_opa.sum().item()),
        "min_opacity": float(all_opa.min().item()),
        "p10_opacity": float(qs[0].item()),
        "p50_opacity": float(qs[1].item()),
        "p90_opacity": float(qs[2].item()),
        "max_opacity": float(all_opa.max().item()),
        "below_0_005_ratio": below_thresh,
        "histogram_10bins": hist,
    }


def _build_fresh_model(
    dataset_radius: float,
    pcd: Any,
    opt: OptimizationParams,
) -> SmolGaussianModel:
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = SmolGaussianModel(
        feat_dim=8,
        octree_depth=16,
        positional_encoding="octree",
        aabb_update_mode="dynamic",
        device="cuda",
    )
    init_gen = torch.Generator(device="cuda").manual_seed(42)
    model.create_from_pcd(pcd, spatial_lr_scale=dataset_radius, generator=init_gen)
    model.training_setup(opt)
    return model


def build_base_checkpoint(
    base_ckpt_path: str,
    train_cams: List[Any],
    test_cams: List[Any],
    pipe: PipelineParams,
    opt: OptimizationParams,
    bg_color: torch.Tensor,
    pcd: Any,
    spatial_lr_scale: float,
    lpips_fn: lpips.LPIPS,
) -> Dict[str, Any]:
    """Train 700 steps (500 warmup + 2 densifications at 599/699) to obtain a shared base checkpoint."""
    model = _build_fresh_model(spatial_lr_scale, pcd, opt)
    densify_cfg = SmolDensificationConfig(gradient_threshold=2e-4, min_grad_observations=1)
    densify_gen = torch.Generator(device="cuda").manual_seed(2026)

    view_order = list(range(len(train_cams)))
    rng = random.Random(100)
    rng.shuffle(view_order)
    cursor = 0

    for step in range(700):
        if cursor >= len(view_order):
            rng.shuffle(view_order)
            cursor = 0
        cam = train_cams[view_order[cursor]]
        cursor += 1

        model.update_learning_rate(step)
        pkg = render_smol(cam, model, pipe, bg_color, use_prefilter=True, retain_grad=True)
        loss_dict = compute_smol_training_loss(
            pkg["render"],
            cam.original_image.to(pkg["render"].device),
            config=SmolLossConfig(lambda_ssim=opt.lambda_dssim, enable_opacity_reg=False),
        )
        loss_dict["total_loss"].backward()

        model.update_gaussian_statistics(
            pkg,
            iteration=step,
            collect_grad=True,
            collect_opacity=True,
            grad_space="viewspace",
        )
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        if step == 499:
            model.reset_adc_window_statistics(
                reset_grad=True,
                reset_opacity=False,
                reset_visibility_window=False,
            )
        if step in {599, 699}:
            densify_gaussians(
                model=model,
                viewpoint_camera=cam,
                config=densify_cfg,
                generator=densify_gen,
                reset_grad_stats=True,
            )

    ckpt = model.capture(iteration=699)
    torch.save(ckpt, base_ckpt_path)

    eval_metrics = evaluate_all_test_views(model, test_cams, pipe, bg_color, lpips_fn)
    opa_dist = inspect_full_opacity_distribution(model, test_cams[0])
    return {
        "base_ckpt_path": base_ckpt_path,
        "step": 700,
        "num_gaussians": int(model.num_gaussians),
        "eval_metrics": eval_metrics,
        "opacity_distribution": opa_dist,
    }


def run_compaction_branch(
    branch_name: str,
    base_ckpt_path: str,
    enable_pruning: bool,
    enable_opacity_reg: bool,
    train_cams: List[Any],
    test_cams: List[Any],
    pipe: PipelineParams,
    opt: OptimizationParams,
    bg_color: torch.Tensor,
    spatial_lr_scale: float,
    pcd: Any,
    lpips_fn: lpips.LPIPS,
) -> Dict[str, Any]:
    """Run controlled 600-step continuation [700, 1300) from the exact same base checkpoint."""
    model = _build_fresh_model(spatial_lr_scale, pcd, opt)
    ckpt = torch.load(base_ckpt_path, map_location="cuda")
    model.restore(ckpt, training_args=opt)

    start_step = 700
    end_step = 1300
    prune_steps = {799, 899, 999, 1099, 1199, 1299}
    prune_cfg = SmolPruningConfig(
        opacity_threshold=0.005,
        min_opacity_observations=5,
        invisible_steps_threshold=resolve_invisible_steps_threshold(len(train_cams), 2, 500),
    )
    loss_cfg = SmolLossConfig(
        lambda_ssim=opt.lambda_dssim,
        enable_opacity_reg=enable_opacity_reg,
        opacity_reg=SmolOpacityRegularizationConfig(
            lambda_opacity=3e-7,
            chunk_size=262144,
            use_checkpoint=False,
            mode="full",
        ),
    )

    view_order = list(range(len(train_cams)))
    rng = random.Random(2026)
    rng.shuffle(view_order)
    cursor = 0

    recon_losses: List[float] = []
    opacity_losses: List[float] = []
    weighted_opacity_losses: List[float] = []
    pruning_events: List[Dict[str, Any]] = []

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    for step in range(start_step, end_step):
        if cursor >= len(view_order):
            rng.shuffle(view_order)
            cursor = 0
        cam = train_cams[view_order[cursor]]
        cursor += 1

        model.update_learning_rate(step)
        pkg = render_smol(
            cam,
            model,
            pipe,
            bg_color,
            use_prefilter=True,
            retain_grad=False,
            return_octree_code=enable_opacity_reg,
        )
        loss_dict = compute_smol_training_loss(
            pkg["render"],
            cam.original_image.to(pkg["render"].device),
            model=model,
            viewpoint_camera=cam,
            render_pkg=pkg,
            config=loss_cfg,
        )
        loss_dict["total_loss"].backward()

        model.update_gaussian_statistics(
            pkg,
            iteration=step,
            collect_grad=False,
            collect_opacity=True,
        )
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        recon_losses.append(float(loss_dict["recon_loss"].item()))
        if enable_opacity_reg and loss_dict["opacity_loss"] is not None:
            opacity_losses.append(float(loss_dict["opacity_loss"].item()))
            weighted_opacity_losses.append(float(loss_dict["weighted_opacity_loss"].item()))

        if enable_pruning and step in prune_steps:
            prune_res = prune_gaussians_by_criteria(model, config=prune_cfg)
            model.validate_dynamic_state(check_optimizer=True)
            pruning_events.append(
                {
                    "step": step,
                    "num_before": int(prune_res["num_before"]),
                    "num_after": int(prune_res["num_after"]),
                    "num_pruned": int(prune_res["num_pruned"]),
                    "low_opacity_only_count": int(prune_res["low_opacity_only_count"]),
                    "invisible_only_count": int(prune_res["invisible_only_count"]),
                    "both_conditions_count": int(prune_res["both_conditions_count"]),
                    "fallback_triggered": bool(prune_res["fallback_triggered"]),
                    "aabb_changed": bool(prune_res["aabb_changed"]),
                }
            )
            print(
                f"[{branch_name} | step {step}] N: {prune_res['num_before']} -> {prune_res['num_after']} "
                f"(-{prune_res['num_pruned']}: low_opa={prune_res['low_opacity_only_count']}, "
                f"invis={prune_res['invisible_only_count']}, both={prune_res['both_conditions_count']})"
            )

    elapsed_sec = time.perf_counter() - t0
    peak_mem_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))

    eval_metrics = evaluate_all_test_views(model, test_cams, pipe, bg_color, lpips_fn)
    opa_dist = inspect_full_opacity_distribution(model, test_cams[0])

    return {
        "branch": branch_name,
        "enable_pruning": enable_pruning,
        "enable_opacity_reg": enable_opacity_reg,
        "invisible_steps_threshold": prune_cfg.invisible_steps_threshold,
        "final_gaussians": int(model.num_gaussians),
        "total_pruned": int(sum(e["num_pruned"] for e in pruning_events)),
        "recon_loss_first50": float(sum(recon_losses[:50]) / 50.0),
        "recon_loss_last50": float(sum(recon_losses[-50:]) / 50.0),
        "opacity_reg_raw_first50": float(sum(opacity_losses[:50]) / 50.0) if opacity_losses else None,
        "opacity_reg_raw_last50": float(sum(opacity_losses[-50:]) / 50.0) if opacity_losses else None,
        "opacity_reg_weighted_first50": float(sum(weighted_opacity_losses[:50]) / 50.0) if weighted_opacity_losses else None,
        "opacity_reg_weighted_last50": float(sum(weighted_opacity_losses[-50:]) / 50.0) if weighted_opacity_losses else None,
        "eval_metrics": eval_metrics,
        "opacity_distribution": opa_dist,
        "pruning_events": pruning_events,
        "peak_gpu_memory_mb": peak_mem_mb,
        "elapsed_sec": float(elapsed_sec),
        "avg_iter_time_ms": float((elapsed_sec * 1000.0) / (end_step - start_step)),
    }


def main() -> None:
    scene_path = "/home/lsh/Data/xwj/data/tandt/truck"
    output_dir = os.path.join(REPO_ROOT, "outputs", "step5_6_verify")
    os.makedirs(output_dir, exist_ok=True)
    base_ckpt_path = os.path.join(output_dir, "base_ckpt_step700.pth")
    summary_path = os.path.join(output_dir, "step5_6_summary.json")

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
    bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    lpips_fn = lpips.LPIPS(net="vgg").cuda().eval()

    base_info = build_base_checkpoint(
        base_ckpt_path=base_ckpt_path,
        train_cams=train_cams,
        test_cams=test_cams,
        pipe=pipe,
        opt=opt,
        bg_color=bg_color,
        pcd=scene_info.point_cloud,
        spatial_lr_scale=spatial_lr_scale,
        lpips_fn=lpips_fn,
    )
    print(f"[Base Checkpoint step=700] N={base_info['num_gaussians']}, PSNR={base_info['eval_metrics']['psnr']:.3f}")

    exp_a = run_compaction_branch(
        branch_name="ExpA_Baseline",
        base_ckpt_path=base_ckpt_path,
        enable_pruning=False,
        enable_opacity_reg=False,
        train_cams=train_cams,
        test_cams=test_cams,
        pipe=pipe,
        opt=opt,
        bg_color=bg_color,
        spatial_lr_scale=spatial_lr_scale,
        pcd=scene_info.point_cloud,
        lpips_fn=lpips_fn,
    )
    exp_b = run_compaction_branch(
        branch_name="ExpB_PruneOnly",
        base_ckpt_path=base_ckpt_path,
        enable_pruning=True,
        enable_opacity_reg=False,
        train_cams=train_cams,
        test_cams=test_cams,
        pipe=pipe,
        opt=opt,
        bg_color=bg_color,
        spatial_lr_scale=spatial_lr_scale,
        pcd=scene_info.point_cloud,
        lpips_fn=lpips_fn,
    )
    exp_c = run_compaction_branch(
        branch_name="ExpC_PruneAndOpacityReg",
        base_ckpt_path=base_ckpt_path,
        enable_pruning=True,
        enable_opacity_reg=True,
        train_cams=train_cams,
        test_cams=test_cams,
        pipe=pipe,
        opt=opt,
        bg_color=bg_color,
        spatial_lr_scale=spatial_lr_scale,
        pcd=scene_info.point_cloud,
        lpips_fn=lpips_fn,
    )

    collapse_check = {
        "exp_c_mean_opacity_lt_1e4": bool(exp_c["opacity_distribution"]["mean_opacity"] < 1e-4),
        "exp_c_psnr_delta_vs_exp_a": float(exp_c["eval_metrics"]["psnr"] - exp_a["eval_metrics"]["psnr"]),
        "exp_b_psnr_delta_vs_exp_a": float(exp_b["eval_metrics"]["psnr"] - exp_a["eval_metrics"]["psnr"]),
        "scene_collapse_detected": bool(
            exp_c["opacity_distribution"]["mean_opacity"] < 1e-4
            or (exp_a["eval_metrics"]["psnr"] - exp_c["eval_metrics"]["psnr"]) > 5.0
        ),
    }

    summary = {
        "scene": scene_path,
        "resolution": 2,
        "train_cams": len(train_cams),
        "test_cams": len(test_cams),
        "base_checkpoint": base_info,
        "experiments": {
            "A_baseline": exp_a,
            "B_prune_only": exp_b,
            "C_prune_and_opacity_reg": exp_c,
        },
        "collapse_check": collapse_check,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
