import json
import os
import sys
import time
from argparse import ArgumentParser

import torch
import torchvision

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_smol
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.smol_gaussian_model import SmolGaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.loss_utils import l1_loss, ssim


def _tensor_stats(t: torch.Tensor) -> dict:
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "device": str(t.device),
        "min": float(t.min().item()),
        "max": float(t.max().item()),
        "mean": float(t.mean().item()),
        "finite": bool(torch.isfinite(t).all().item()),
    }


def main() -> None:
    scene_path = "/home/lsh/Data/xwj/data/tandt/truck"
    out_dir = os.path.join(REPO_ROOT, "outputs", "step3_4_verify")
    os.makedirs(out_dir, exist_ok=True)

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
    cam0 = train_cams[0]
    cam1 = train_cams[1]

    torch.manual_seed(0)
    model = SmolGaussianModel(device="cuda")
    model.create_from_pcd(scene_info.point_cloud, scene_info.nerf_normalization["radius"])
    model.training_setup(opt_args)
    bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    # 1. Single-camera forward: reference path (use_prefilter=False) vs conservative prefilter (True)
    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_full = render_smol(
            cam0, model, pipe_args, bg_color, use_prefilter=False, validate_inputs=True
        )
        torch.cuda.synchronize()
        t_full_ms = (time.perf_counter() - t0) * 1000.0
        mem_full_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        out_pref = render_smol(
            cam0, model, pipe_args, bg_color, use_prefilter=True, validate_inputs=True
        )
        torch.cuda.synchronize()
        t_pref_ms = (time.perf_counter() - t1) * 1000.0
        mem_pref_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    img_diff = float((out_full["render"] - out_pref["render"]).abs().max().item())

    # 2. Two different cameras with fixed Gaussian inputs -> direct attribute-level comparison
    with torch.no_grad():
        out_cam0 = render_smol(cam0, model, pipe_args, bg_color, use_prefilter=False)
        out_cam1 = render_smol(cam1, model, pipe_args, bg_color, use_prefilter=False)

    cam_center_dist = float((cam0.camera_center - cam1.camera_center).norm().item())
    attr_diffs = {}
    for k in ("colors", "opacity", "scales", "rotations"):
        diff = (out_cam0[k] - out_cam1[k]).abs()
        attr_diffs[k] = {
            "max_abs_diff": float(diff.max().item()),
            "mean_abs_diff": float(diff.mean().item()),
        }

    # Save initial renders and GTs
    torchvision.utils.save_image(cam0.original_image.clamp(0.0, 1.0), os.path.join(out_dir, "cam0_gt.png"))
    torchvision.utils.save_image(cam1.original_image.clamp(0.0, 1.0), os.path.join(out_dir, "cam1_gt.png"))
    torchvision.utils.save_image(out_cam0["render"].detach().clamp(0.0, 1.0), os.path.join(out_dir, "cam0_step01.png"))
    torchvision.utils.save_image(out_cam1["render"].detach().clamp(0.0, 1.0), os.path.join(out_dir, "cam1_step01.png"))

    # 3. Reconstruction loss, backward, gradient check, and 10 optimizer steps
    losses = []
    step1_grads = {}
    for step in range(1, 11):
        model.update_learning_rate(step)
        cam = cam0 if (step % 2 == 1) else cam1
        pkg = render_smol(cam, model, pipe_args, bg_color, use_prefilter=False)
        rendered = pkg["render"]
        gt = cam.original_image.cuda()
        loss = (1.0 - opt_args.lambda_dssim) * l1_loss(rendered, gt) + opt_args.lambda_dssim * (
            1.0 - ssim(rendered, gt)
        )
        losses.append(float(loss.item()))
        loss.backward()

        if step == 1:
            for p_name, p in (
                ("_xyz", model._xyz),
                ("_feature", model._feature),
                ("_scaling_controller", model._scaling_controller),
            ):
                step1_grads[p_name] = {
                    "has_grad": p.grad is not None,
                    "finite": bool(torch.isfinite(p.grad).all().item()) if p.grad is not None else False,
                    "norm": float(p.grad.norm().item()) if p.grad is not None else 0.0,
                }
            for mlp_name in ("mlp_opacity", "mlp_color", "mlp_rotation", "mlp_scaling", "mlp_oct"):
                mlp = getattr(model, mlp_name)
                grads = [p.grad for p in mlp.parameters()]
                all_none = all(g is None for g in grads)
                all_non_none = all(g is not None for g in grads)
                total_norm = (
                    float(sum(g.pow(2).sum().item() for g in grads if g is not None) ** 0.5)
                    if not all_none
                    else 0.0
                )
                step1_grads[mlp_name] = {
                    "all_none": all_none,
                    "all_non_none": all_non_none,
                    "finite": all(torch.isfinite(g).all().item() for g in grads if g is not None),
                    "norm": total_norm,
                }

        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

    with torch.no_grad():
        out_cam0_final = render_smol(cam0, model, pipe_args, bg_color, use_prefilter=False)
        torchvision.utils.save_image(
            out_cam0_final["render"].clamp(0.0, 1.0), os.path.join(out_dir, "cam0_step10.png")
        )

    summary = {
        "scene_path": scene_path,
        "num_abstract": int(model.num_gaussians),
        "cam0_resolution": [int(cam0.image_height), int(cam0.image_width)],
        "prefilter_comparison": {
            "full_num_rendered": int(out_full["num_rendered"]),
            "full_num_visible_raster": int(out_full["visibility_filter"].sum().item()),
            "full_time_ms": round(t_full_ms, 3),
            "full_peak_mem_mb": round(mem_full_mb, 2),
            "prefilter_num_rendered": int(out_pref["num_rendered"]),
            "prefilter_num_visible_raster": int(out_pref["visibility_filter"].sum().item()),
            "prefilter_time_ms": round(t_pref_ms, 3),
            "prefilter_peak_mem_mb": round(mem_pref_mb, 2),
            "render_max_abs_diff": img_diff,
        },
        "cam0_attribute_stats": {
            k: _tensor_stats(out_full[k])
            for k in ("means3D", "colors", "opacity", "scales", "rotations")
        },
        "two_camera_view_dependency": {
            "cam_center_distance": cam_center_dist,
            "attr_diffs": attr_diffs,
        },
        "step1_gradients": step1_grads,
        "losses_10_steps": losses,
        "saved_images": sorted(os.listdir(out_dir)),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
