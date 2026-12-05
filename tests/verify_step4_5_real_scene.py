import json
import os
import sys
from argparse import ArgumentParser

import lpips
import torch
import torchvision

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_geometry_snapshot, render_smol, render_smol_explicit
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.smol_gaussian_model import SmolGaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
from utils.smol_dedup import analyze_voxel_conflicts
from utils.smol_geometry import (
    compute_aabb,
    compute_quantization_error_stats,
    dequantize_xyz,
    morton_encode,
    morton_to_binary,
    quantize_xyz,
)


def _eval_views(render_fn, eval_cams, lpips_fn):
    psnrs, ssims, lpipss = [], [], []
    first_render = None
    with torch.no_grad():
        for i, cam in enumerate(eval_cams):
            out = render_fn(cam)
            img = out["render"].clamp(0.0, 1.0)
            if i == 0:
                first_render = img.detach().clone()
            gt = cam.original_image.cuda().clamp(0.0, 1.0)
            psnrs.append(float(psnr(img.unsqueeze(0), gt.unsqueeze(0)).mean().item()))
            ssims.append(float(ssim(img, gt).mean().item()))
            lpipss.append(float(lpips_fn(img.unsqueeze(0), gt.unsqueeze(0), normalize=False).mean().item()))
    return {
        "psnr": sum(psnrs) / len(psnrs),
        "ssim": sum(ssims) / len(ssims),
        "lpips": sum(lpipss) / len(lpipss),
    }, first_render


def main() -> None:
    scene_path = "/home/lsh/Data/xwj/data/tandt/truck"
    out_dir = os.path.join(REPO_ROOT, "outputs", "step4_5_verify")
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
    eval_cams = train_cams[:5]
    bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    lpips_fn = lpips.LPIPS(net="vgg").to("cuda")

    # Train a Step 4.4 SmolGaussianModel(positional_encoding='octree') for 20 steps across 5 views
    torch.manual_seed(0)
    gen = torch.Generator(device="cuda").manual_seed(1234)
    model = SmolGaussianModel(positional_encoding="octree", device="cuda")
    model.create_from_pcd(
        scene_info.point_cloud,
        scene_info.nerf_normalization["radius"],
        generator=gen,
    )
    model.training_setup(opt_args)

    for step in range(1, 21):
        model.update_learning_rate(step)
        cam = eval_cams[(step - 1) % len(eval_cams)]
        pkg = render_smol(cam, model, pipe_args, bg_color, use_prefilter=False)
        gt = cam.original_image.cuda()
        loss = (1.0 - opt_args.lambda_dssim) * l1_loss(pkg["render"], gt) + opt_args.lambda_dssim * (
            1.0 - ssim(pkg["render"], gt)
        )
        loss.backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

    # Snapshot live model state before compression diagnostics to verify strict immutability
    xyz_before = model._xyz.detach().clone()
    feat_before = model._feature.detach().clone()
    scale_before = model._scaling_controller.detach().clone()
    n_orig = model.num_gaussians

    # Shared Group A baseline (continuous XYZ, no dedup, R=16 octree positional encoding)
    metrics_a, img_a = _eval_views(
        lambda c: render_smol(c, model, pipe_args, bg_color, use_prefilter=False),
        eval_cams,
        lpips_fn,
    )
    torchvision.utils.save_image(img_a, os.path.join(out_dir, "cam0_groupA_continuous.png"))
    torchvision.utils.save_image(
        eval_cams[0].original_image.cuda().clamp(0.0, 1.0),
        os.path.join(out_dir, "cam0_gt.png"),
    )

    results = {
        "num_original_gaussians": n_orig,
        "group_A_continuous": {
            "num_gaussians": n_orig,
            "metrics": metrics_a,
        },
        "depths": {},
    }

    # Evaluate B (quantized, no dedup) and C (quantized + dedup) at R=16 (default) and R=14/12 (stress collision counts)
    for depth in (16, 14, 12):
        # Note: model.attribute_decoder.mlp_oct expects 48-dim input (R=16).
        # For diagnostic depths R != 16, we still quantize/dedup at 'depth' and compute
        # positional codes using the model's trained R=16 grid on the quantized coordinates,
        # so the EXACT SAME trained attribute_decoder & mlp_oct weights are compared cleanly!
        frozen_aabb_r = compute_aabb(model._xyz.detach(), depth=depth, is_frozen=True)
        q_all = quantize_xyz(model._xyz.detach(), frozen_aabb_r, depth=depth)
        xyz_hat_all = dequantize_xyz(q_all, frozen_aabb_r, depth=depth)
        err_all = compute_quantization_error_stats(model._xyz.detach(), xyz_hat_all, frozen_aabb_r, numerical_tol=1e-4)

        aabb_r16 = compute_aabb(model._xyz.detach(), depth=16, is_frozen=True)
        if depth == 16:
            morton_b = morton_encode(q_all, depth=16)
        else:
            q_for_pe_b = quantize_xyz(xyz_hat_all, aabb_r16, depth=16, out_of_bounds="clamp")
            morton_b = morton_encode(q_for_pe_b, depth=16)
        oct_code_b = morton_to_binary(morton_b, depth=16, dtype=model._feature.dtype)

        metrics_b, img_b = _eval_views(
            lambda c: render_smol_explicit(
                c,
                xyz=xyz_hat_all,
                abstract_feature=model.get_feature.detach(),
                scaling_controller=model.get_scaling_controller.detach(),
                attribute_decoder=model.attribute_decoder,
                pipe=pipe_args,
                bg_color=bg_color,
                positional_encoding="octree",
                octree_code=oct_code_b,
            ),
            eval_cams,
            lpips_fn,
        )
        if depth in (16, 12):
            torchvision.utils.save_image(img_b, os.path.join(out_dir, f"cam0_groupB_quant_R{depth}.png"))

        conflict_info = analyze_voxel_conflicts(model._xyz.detach(), aabb=frozen_aabb_r, depth=depth)["stats"]

        c_by_policy = {}
        for policy in ("first", "nearest_center"):
            snap = model.create_geometry_snapshot(depth=depth, policy=policy, aabb=frozen_aabb_r)
            if depth == 16:
                snap_for_eval = snap
                code_c = snap.octree_code
            else:
                q_c_16 = quantize_xyz(snap.quantized_xyz, aabb_r16, depth=16, out_of_bounds="clamp")
                code_c = morton_to_binary(morton_encode(q_c_16, depth=16), depth=16, dtype=model._feature.dtype)
                snap_for_eval = snap

            # Kept points' coordinate error relative to their original continuous positions
            orig_xyz_kept = model._xyz.detach()[snap.dedup_result.sorted_keep_indices]
            err_kept = compute_quantization_error_stats(
                orig_xyz_kept, snap.quantized_xyz, frozen_aabb_r, numerical_tol=1e-4
            )

            metrics_c, img_c = _eval_views(
                lambda c: render_smol_explicit(
                    c,
                    xyz=snap_for_eval.quantized_xyz,
                    abstract_feature=snap_for_eval.abstract_feature,
                    scaling_controller=snap_for_eval.scaling_controller,
                    attribute_decoder=model.attribute_decoder,
                    pipe=pipe_args,
                    bg_color=bg_color,
                    positional_encoding="octree",
                    octree_code=code_c,
                ),
                eval_cams,
                lpips_fn,
            )
            if depth in (16, 12):
                torchvision.utils.save_image(
                    img_c, os.path.join(out_dir, f"cam0_groupC_dedup_{policy}_R{depth}.png")
                )

            c_by_policy[policy] = {
                "num_gaussians": snap.dedup_result.stats.num_unique_voxels,
                "num_removed": snap.dedup_result.stats.num_duplicate_gaussians,
                "collision_ratio": snap.dedup_result.stats.collision_ratio,
                "kept_coord_mae": err_kept["mae"],
                "kept_coord_max_abs_err": err_kept["max_abs_err"],
                "kept_coord_rmse": err_kept["rmse"],
                "metrics": metrics_c,
            }

        results["depths"][str(depth)] = {
            "conflict_stats": {
                "num_original": conflict_info.num_original,
                "num_unique_voxels": conflict_info.num_unique_voxels,
                "num_duplicate_gaussians": conflict_info.num_duplicate_gaussians,
                "collision_ratio": conflict_info.collision_ratio,
                "num_colliding_voxels": conflict_info.num_colliding_voxels,
                "max_collision_count": conflict_info.max_collision_count,
                "voxel_occupancy_histogram": conflict_info.voxel_occupancy_histogram,
            },
            "group_B_quantized_no_dedup": {
                "num_gaussians": n_orig,
                "coord_mae": err_all["mae"],
                "coord_max_abs_err": err_all["max_abs_err"],
                "coord_rmse": err_all["rmse"],
                "metrics": metrics_b,
            },
            "group_C_quantized_dedup": c_by_policy,
        }

    # Verify live model immutability after all diagnostics
    assert model.num_gaussians == n_orig
    assert torch.equal(model._xyz.detach(), xyz_before)
    assert torch.equal(model._feature.detach(), feat_before)
    assert torch.equal(model._scaling_controller.detach(), scale_before)

    with open(os.path.join(out_dir, "step4_5_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"=== Step 4.5 A/B/C Distortion Separation (tandt/truck, N={n_orig}) ===")
    print(
        f"Group A (Continuous, no dedup): N={n_orig}, "
        f"PSNR={metrics_a['psnr']:.4f}, SSIM={metrics_a['ssim']:.5f}, LPIPS={metrics_a['lpips']:.5f}"
    )
    for depth_key, dval in results["depths"].items():
        cs = dval["conflict_stats"]
        gb = dval["group_B_quantized_no_dedup"]
        print(
            f"\n--- Depth R={depth_key} | U={cs['num_unique_voxels']}, removed={cs['num_duplicate_gaussians']} "
            f"({cs['collision_ratio']*100:.4f}%), max_coll={cs['max_collision_count']}, "
            f"hist={cs['voxel_occupancy_histogram']} ---"
        )
        print(
            f"  Group B (Quantized, no dedup): N={gb['num_gaussians']}, "
            f"coord_MAE={gb['coord_mae']:.6e}, coord_RMSE={gb['coord_rmse']:.6e}, "
            f"PSNR={gb['metrics']['psnr']:.4f}, SSIM={gb['metrics']['ssim']:.5f}, LPIPS={gb['metrics']['lpips']:.5f}"
        )
        for pol, gc in dval["group_C_quantized_dedup"].items():
            print(
                f"  Group C ({pol:14s})      : U={gc['num_gaussians']}, "
                f"coord_MAE={gc['kept_coord_mae']:.6e}, "
                f"PSNR={gc['metrics']['psnr']:.4f}, SSIM={gc['metrics']['ssim']:.5f}, LPIPS={gc['metrics']['lpips']:.5f}"
            )


if __name__ == "__main__":
    main()
