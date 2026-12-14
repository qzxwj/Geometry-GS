import json
import os
import random
import sys
import time
from argparse import ArgumentParser

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_smol
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.smol_gaussian_model import SmolGaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim


def _summarize_world_grads(world_accum: torch.Tensor, world_count: torch.Tensor, threshold: float = 2e-4) -> dict:
    n_pts = int(world_count.shape[0])
    valid = world_count[:, 0] >= 1
    vals = world_accum[valid, 0] / world_count[valid, 0].to(torch.float32)
    if vals.numel() == 0:
        return {"count": 0}
    qs = torch.quantile(vals, torch.tensor([0.10, 0.50, 0.90, 0.95, 0.99], device=vals.device))
    cand_cnt = int((vals > threshold).sum().item())
    return {
        "count": int(vals.numel()),
        "unobserved_count": int((world_count[:, 0] == 0).sum().item()),
        "min": float(vals.min().item()),
        "mean": float(vals.mean().item()),
        "p10": float(qs[0].item()),
        "p50": float(qs[1].item()),
        "p90": float(qs[2].item()),
        "p95": float(qs[3].item()),
        "p99": float(qs[4].item()),
        "max": float(vals.max().item()),
        "cand_densify_count": cand_cnt,
        "cand_densify_ratio": float(cand_cnt / n_pts),
    }


def main() -> None:
    scene_path = "/home/lsh/Data/xwj/data/tandt/truck"
    out_dir = os.path.join(REPO_ROOT, "outputs", "step5_4_verify")
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    cam_rng = random.Random(0)

    parser = ArgumentParser()
    mp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parsed = parser.parse_args(["-s", scene_path, "--eval", "--resolution", "2"])
    model_args = mp.extract(parsed)
    opt_args = op.extract(parsed)
    pipe_args = pp.extract(parsed)

    scene_info = sceneLoadTypeCallbacks["Colmap"](
        model_args.source_path, model_args.images, model_args.eval, model_args.lod
    )
    train_cams = cameraList_from_camInfos(scene_info.train_cameras, 1.0, model_args)
    num_train_cams = len(train_cams)
    bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    gen = torch.Generator(device="cuda").manual_seed(1234)
    model = SmolGaussianModel(
        positional_encoding="octree",
        aabb_update_mode="dynamic",
        device="cuda",
    )
    model.create_from_pcd(
        scene_info.point_cloud,
        scene_info.nerf_normalization["radius"],
        generator=gen,
    )
    model.training_setup(opt_args)
    initial_n = model.num_gaussians

    warmup_steps = 500
    first_window_end = 600  # 100 stats steps [500, 600)
    two_epoch_stats_steps = 2 * num_train_cams  # 2 * 219 = 438
    total_steps = warmup_steps + two_epoch_stats_steps  # 938 steps

    # Side-by-side read-only world-space (_xyz.grad) accumulator for threshold diagnostics
    world_grad_accum = torch.zeros((initial_n, 1), dtype=torch.float32, device="cuda")
    world_grad_count = torch.zeros((initial_n, 1), dtype=torch.int64, device="cuda")

    cam_stack = []
    milestones = []
    snapshot_100 = None
    snapshot_2epochs = None

    t0 = time.time()
    for step in range(total_steps):
        if not cam_stack:
            cam_stack = list(train_cams)
        cam = cam_stack.pop(cam_rng.randrange(len(cam_stack)))

        model.update_learning_rate(step)
        collect_stats = step >= warmup_steps
        pkg = render_smol(
            cam,
            model,
            pipe_args,
            bg_color,
            use_prefilter=True,
            retain_grad=collect_stats,
        )
        img = pkg["render"]
        gt = cam.original_image.cuda()
        loss = (1.0 - opt_args.lambda_dssim) * l1_loss(img, gt) + opt_args.lambda_dssim * (
            1.0 - ssim(img, gt)
        )
        loss.backward()

        if collect_stats:
            model.update_gaussian_statistics(
                pkg,
                iteration=step,
                collect_grad=True,
                collect_opacity=True,
                grad_space="viewspace",
            )
            with torch.no_grad():
                vis_idx = pkg["visible_abstract_idx"]
                if vis_idx.numel() > 0 and model._xyz.grad is not None:
                    w_norm = torch.linalg.norm(
                        model._xyz.grad[vis_idx].detach(), dim=-1, keepdim=True
                    )
                    world_grad_accum.index_add_(0, vis_idx, w_norm)
                    world_grad_count.index_add_(
                        0, vis_idx, torch.ones((vis_idx.shape[0], 1), dtype=torch.int64, device="cuda")
                    )

        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        assert model.num_gaussians == initial_n, "Step 5.4 must NOT mutate Gaussian count."

        if step in (0, 99, 249, 499, 599, 749, total_steps - 1):
            with torch.no_grad():
                step_psnr = float(
                    psnr(
                        img.detach().clamp(0.0, 1.0).unsqueeze(0),
                        gt.clamp(0.0, 1.0).unsqueeze(0),
                    )
                    .mean()
                    .item()
                )
            milestones.append(
                {
                    "global_step": step,
                    "loss": float(loss.item()),
                    "psnr": step_psnr,
                    "num_rendered": int(pkg["num_rendered"]),
                    "num_visible": int(pkg["visible_abstract_idx"].shape[0]),
                }
            )
            print(
                f"[Step {step:4d}/{total_steps}] loss={loss.item():.5f}, psnr={step_psnr:.2f} dB, "
                f"rendered={pkg['num_rendered']}, visible={pkg['visible_abstract_idx'].shape[0]}"
            )

        if step == first_window_end - 1:
            summary_100 = model.summarize_adc_statistics(
                grad_threshold=2e-4,
                opacity_threshold=0.005,
                min_grad_observations=1,
                min_opacity_observations=5,
                invisible_steps_threshold=two_epoch_stats_steps,
            )
            snapshot_100 = {
                "stats_steps": 100,
                "viewspace_summary": summary_100,
                "world_grad_summary": _summarize_world_grads(world_grad_accum, world_grad_count, threshold=2e-4),
            }

        if step == total_steps - 1:
            summary_2ep = model.summarize_adc_statistics(
                grad_threshold=2e-4,
                opacity_threshold=0.005,
                min_grad_observations=1,
                min_opacity_observations=5,
                invisible_steps_threshold=two_epoch_stats_steps,
            )
            snapshot_2epochs = {
                "stats_steps": two_epoch_stats_steps,
                "viewspace_summary": summary_2ep,
                "world_grad_summary": _summarize_world_grads(world_grad_accum, world_grad_count, threshold=2e-4),
            }

    elapsed = time.time() - t0
    report = {
        "scene": scene_path,
        "resolution": 2,
        "num_train_cameras": num_train_cams,
        "initial_num_gaussians": initial_n,
        "final_num_gaussians": model.num_gaussians,
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "elapsed_seconds": float(elapsed),
        "milestones": milestones,
        "snapshot_100_steps": snapshot_100,
        "snapshot_438_steps_2epochs": snapshot_2epochs,
    }
    summary_path = os.path.join(out_dir, "step5_4_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nDiagnostic completed in {elapsed:.2f}s. Saved summary to {summary_path}")
    for tag, snap in (("100-step window [500,600)", snapshot_100), (f"{two_epoch_stats_steps}-step 2-epoch window [500,{total_steps})", snapshot_2epochs)):
        vs = snap["viewspace_summary"]
        wg = snap["world_grad_summary"]
        print(f"\n=== {tag} ===")
        print("  Viewspace Grad Score:", json.dumps(vs["gradient"], indent=4))
        print("  World Grad Score    :", json.dumps(wg, indent=4))
        print("  Opacity Distribution:", json.dumps(vs["opacity"], indent=4))
        print("  Visibility Dist     :", json.dumps(vs["visibility"], indent=4))
        print(
            f"  Prune Union (opacity<0.005 OR invis>={two_epoch_stats_steps}): "
            f"{vs['cand_prune_union_count']} ({vs['cand_prune_union_ratio']*100:.2f}%)"
        )


if __name__ == "__main__":
    main()
