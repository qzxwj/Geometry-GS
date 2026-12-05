import json
import os
import sys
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
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim


def _group_norm_and_grad_norm(group) -> tuple:
    p_sq = 0.0
    g_sq = 0.0
    for p in group["params"]:
        p_sq += float(p.detach().pow(2).sum().item())
        if p.grad is not None:
            g_sq += float(p.grad.detach().pow(2).sum().item())
    return p_sq ** 0.5, g_sq ** 0.5


def _run_short_training(
    positional_encoding: str,
    scene_info,
    train_cams,
    opt_args,
    pipe_args,
    bg_color: torch.Tensor,
    num_steps: int = 10,
    out_dir: str = "",
):
    torch.manual_seed(0)
    gen = torch.Generator(device="cuda").manual_seed(1234)
    model = SmolGaussianModel(positional_encoding=positional_encoding, device="cuda")
    model.create_from_pcd(
        scene_info.point_cloud,
        scene_info.nerf_normalization["radius"],
        generator=gen,
    )
    model.training_setup(opt_args)
    initial_n = model.num_gaussians
    assert model.positional_encoding == positional_encoding

    history = []
    step1_groups = None
    ckpt_metrics = None
    cam0 = train_cams[0]
    cam1 = train_cams[1]

    for step in range(1, num_steps + 1):
        lrs = model.update_learning_rate(step)
        cam = cam0 if (step % 2 == 1) else cam1
        pkg = render_smol(cam, model, pipe_args, bg_color, use_prefilter=False)
        img = pkg["render"]
        gt = cam.original_image.cuda()
        loss = (1.0 - opt_args.lambda_dssim) * l1_loss(img, gt) + opt_args.lambda_dssim * (
            1.0 - ssim(img, gt)
        )
        loss.backward()

        snap = {g["name"]: [p.detach().clone() for p in g["params"]] for g in model.optimizer.param_groups}
        grad_norms = {}
        for g in model.optimizer.param_groups:
            _, gn = _group_norm_and_grad_norm(g)
            grad_norms[g["name"]] = gn

        model.optimizer.step()

        update_norms = {}
        for g in model.optimizer.param_groups:
            name = g["name"]
            upd_sq = sum(float((pa.detach() - pb).pow(2).sum().item()) for pb, pa in zip(snap[name], g["params"]))
            update_norms[name] = upd_sq ** 0.5

        model.optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            img_clamped = img.detach().clamp(0.0, 1.0)
            step_psnr = float(psnr(img_clamped.unsqueeze(0), gt.clamp(0.0, 1.0).unsqueeze(0)).mean().item())

        assert model.num_gaussians == initial_n, "Gaussian count must not change during PE training"

        if step == 1:
            step1_groups = {
                name: {
                    "lr": float(lrs[name]),
                    "grad_norm": float(grad_norms[name]),
                    "update_norm": float(update_norms[name]),
                }
                for name in grad_norms
            }

        history.append(
            {
                "step": step,
                "cam": 0 if (step % 2 == 1) else 1,
                "loss": float(loss.item()),
                "psnr": step_psnr,
                "xyz_grad_norm": float(grad_norms["xyz"]),
                "xyz_update_norm": float(update_norms["xyz"]),
                "mlp_oct_grad_norm": float(grad_norms["mlp_oct"]),
                "mlp_oct_update_norm": float(update_norms["mlp_oct"]),
            }
        )

        if step == 5 and out_dir:
            ckpt_path = os.path.join(out_dir, f"ckpt_{positional_encoding}_step5.pth")
            model.save_checkpoint(ckpt_path, iteration=5)
            with torch.no_grad():
                r_before = render_smol(cam0, model, pipe_args, bg_color, use_prefilter=False)["render"]
                pe_before = model.compute_octree_positional_code() if positional_encoding == "octree" else None

            restored = SmolGaussianModel(device="cuda")
            restored_iter = restored.load_checkpoint(ckpt_path)
            with torch.no_grad():
                r_after = render_smol(cam0, restored, pipe_args, bg_color, use_prefilter=False)["render"]
                pe_after = restored.compute_octree_positional_code() if positional_encoding == "octree" else None
            ckpt_metrics = {
                "restored_iter": restored_iter,
                "restored_pe": restored.positional_encoding,
                "restored_depth": restored.octree_depth,
                "render_max_diff": float((r_before - r_after).abs().max().item()),
                "pe_code_max_diff": (
                    float((pe_before - pe_after).abs().max().item()) if pe_before is not None else 0.0
                ),
                "aabb_min_diff": float((model.aabb.xyz_min - restored.aabb.xyz_min).abs().max().item()),
                "aabb_max_diff": float((model.aabb.xyz_max - restored.aabb.xyz_max).abs().max().item()),
            }

    if out_dir:
        with torch.no_grad():
            final_img = render_smol(cam0, model, pipe_args, bg_color, use_prefilter=False)["render"].clamp(0.0, 1.0)
            torchvision.utils.save_image(final_img, os.path.join(out_dir, f"cam0_step{num_steps}_{positional_encoding}.png"))

    return {
        "positional_encoding": positional_encoding,
        "num_gaussians": initial_n,
        "step1_groups": step1_groups,
        "history": history,
        "ckpt_step5": ckpt_metrics,
    }


def main() -> None:
    scene_path = "/home/lsh/Data/xwj/data/tandt/truck"
    out_dir = os.path.join(REPO_ROOT, "outputs", "step4_4_verify")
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
    bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    res_none = _run_short_training(
        "none", scene_info, train_cams, opt_args, pipe_args, bg_color, num_steps=10, out_dir=out_dir
    )
    res_octree = _run_short_training(
        "octree", scene_info, train_cams, opt_args, pipe_args, bg_color, num_steps=10, out_dir=out_dir
    )

    assert res_none["step1_groups"]["mlp_oct"]["grad_norm"] == 0.0
    assert res_octree["step1_groups"]["mlp_oct"]["grad_norm"] > 0.0
    assert res_octree["step1_groups"]["mlp_oct"]["update_norm"] > 0.0
    assert res_octree["step1_groups"]["xyz"]["grad_norm"] > 0.0
    assert res_octree["step1_groups"]["xyz"]["update_norm"] > 0.0
    assert res_octree["ckpt_step5"]["render_max_diff"] == 0.0
    assert res_octree["ckpt_step5"]["pe_code_max_diff"] == 0.0

    summary = {"none": res_none, "octree": res_octree}
    with open(os.path.join(out_dir, "step4_4_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("=== Step 4.4 Real Scene Integration Summary (tandt/truck, N=%d) ===" % res_octree["num_gaussians"])
    print("Step 1 octree mode group updates:")
    for name, info in res_octree["step1_groups"].items():
        print(f"  {name:18s}: lr={info['lr']:.5e}, grad={info['grad_norm']:.6f}, update={info['update_norm']:.6f}")
    print("\n10-step comparison (none vs octree):")
    for h_n, h_o in zip(res_none["history"], res_octree["history"]):
        print(
            f"  Step {h_o['step']:2d} (cam{h_o['cam']}): "
            f"none[loss={h_n['loss']:.6f}, psnr={h_n['psnr']:.3f}] | "
            f"octree[loss={h_o['loss']:.6f}, psnr={h_o['psnr']:.3f}, "
            f"oct_grad={h_o['mlp_oct_grad_norm']:.6f}, oct_upd={h_o['mlp_oct_update_norm']:.6f}]"
        )
    print("\nStep 5 checkpoint restore (octree):", res_octree["ckpt_step5"])


if __name__ == "__main__":
    main()
