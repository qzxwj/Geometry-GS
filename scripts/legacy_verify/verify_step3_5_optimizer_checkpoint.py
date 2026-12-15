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
from utils.loss_utils import l1_loss, ssim


def _group_norm_and_grad_norm(group) -> tuple:
    p_sq = 0.0
    g_sq = 0.0
    for p in group["params"]:
        p_sq += float(p.detach().pow(2).sum().item())
        if p.grad is not None:
            g_sq += float(p.grad.detach().pow(2).sum().item())
    return p_sq ** 0.5, g_sq ** 0.5


def _snapshot_groups(model: SmolGaussianModel) -> dict:
    snap = {}
    for g in model.optimizer.param_groups:
        snap[g["name"]] = [p.detach().clone() for p in g["params"]]
    return snap


def main() -> None:
    scene_path = "/home/lsh/Data/xwj/data/tandt/truck"
    out_dir = os.path.join(REPO_ROOT, "outputs", "step3_5_verify")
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
    cam0, cam1 = train_cams[0], train_cams[1]
    bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    torch.manual_seed(0)
    model = SmolGaussianModel(device="cuda")
    model.create_from_pcd(scene_info.point_cloud, scene_info.nerf_normalization["radius"])
    model.training_setup(opt_args)

    # 1. Audit optimizer & check Table A5 LR schedule at milestones without changing state
    audit_init = model.audit_optimizer_state()
    lr_milestones = {}
    for step_probe in (0, 1, 5, 15_000, 30_000):
        lr_milestones[str(step_probe)] = model.update_learning_rate(step_probe)
    model.update_learning_rate(0)

    # 2. Run Steps 1..5 with parameter update measurements
    update_records = {}
    for step in range(1, 6):
        lrs = model.update_learning_rate(step)
        cam = cam0 if (step % 2 == 1) else cam1
        pkg = render_smol(cam, model, pipe_args, bg_color, use_prefilter=False)
        gt = cam.original_image.cuda()
        loss = (1.0 - opt_args.lambda_dssim) * l1_loss(pkg["render"], gt) + opt_args.lambda_dssim * (
            1.0 - ssim(pkg["render"], gt)
        )
        loss.backward()

        before_snap = _snapshot_groups(model) if step in (1, 5) else None
        before_stats = {}
        if step in (1, 5):
            for g in model.optimizer.param_groups:
                p_norm, g_norm = _group_norm_and_grad_norm(g)
                before_stats[g["name"]] = {"param_norm_before": p_norm, "grad_norm": g_norm}

        model.optimizer.step()

        if step in (1, 5):
            rec = []
            for g in model.optimizer.param_groups:
                name = g["name"]
                p_after_norm, _ = _group_norm_and_grad_norm(g)
                upd_sq = 0.0
                for p_b, p_a in zip(before_snap[name], g["params"]):
                    upd_sq += float((p_a.detach() - p_b).pow(2).sum().item())
                rec.append(
                    {
                        "name": name,
                        "lr": float(lrs[name]),
                        "grad_norm": before_stats[name]["grad_norm"],
                        "param_norm_before": before_stats[name]["param_norm_before"],
                        "param_norm_after": p_after_norm,
                        "update_norm": upd_sq ** 0.5,
                    }
                )
            update_records[f"step_{step}"] = rec

        model.optimizer.zero_grad(set_to_none=True)

    # 3. Save checkpoint at Step 5, restore into fresh model, verify exact equivalence
    ckpt_path = os.path.join(out_dir, "ckpt_step5.pth")
    mlp_ckpt_path = os.path.join(out_dir, "mlp_step5.pth")
    ply_path = os.path.join(out_dir, "abstract_step5.ply")
    model.save_checkpoint(ckpt_path, iteration=5)
    model.save_mlp_checkpoints(mlp_ckpt_path)
    model.save_ply(ply_path)

    with torch.no_grad():
        out_before = render_smol(cam0, model, pipe_args, bg_color, use_prefilter=False)
    torchvision.utils.save_image(
        out_before["render"].clamp(0.0, 1.0), os.path.join(out_dir, "cam0_step5_before.png")
    )

    restored = SmolGaussianModel(device="cuda")
    restored_iter = restored.load_checkpoint(ckpt_path)
    restored_mlp_probe = SmolGaussianModel(device="cuda")
    restored_mlp_probe.load_ply_sparse_gaussian(ply_path)
    restored_mlp_probe.load_mlp_checkpoints(mlp_ckpt_path)

    with torch.no_grad():
        out_after = render_smol(cam0, restored, pipe_args, bg_color, use_prefilter=False)
    torchvision.utils.save_image(
        out_after["render"].clamp(0.0, 1.0), os.path.join(out_dir, "cam0_step5_after_restore.png")
    )

    # Compare parameters, Adam states, predicted attributes, and rendered image at Step 5
    param_max_diff = 0.0
    for p_a, p_b in zip(model.parameters(), restored.parameters()):
        param_max_diff = max(param_max_diff, float((p_a - p_b).abs().max().item()))

    adam_state_max_diff = 0.0
    for g_a, g_b in zip(model.optimizer.param_groups, restored.optimizer.param_groups):
        for p_a, p_b in zip(g_a["params"], g_b["params"]):
            if p_a in model.optimizer.state:
                st_a = model.optimizer.state[p_a]
                st_b = restored.optimizer.state[p_b]
                adam_state_max_diff = max(
                    adam_state_max_diff,
                    float((st_a["exp_avg"] - st_b["exp_avg"]).abs().max().item()),
                    float((st_a["exp_avg_sq"] - st_b["exp_avg_sq"]).abs().max().item()),
                    abs(float(st_a["step"]) - float(st_b["step"])),
                )

    attr_restore_diffs = {
        k: float((out_before[k] - out_after[k]).abs().max().item())
        for k in ("colors", "opacity", "scales", "rotations")
    }
    render_restore_max_diff = float((out_before["render"] - out_after["render"]).abs().max().item())

    # Incompatible checkpoint rejection checks
    rejection_msgs = {}
    try:
        restored.restore({"format_name": SmolGaussianModel.FORMAT_NAME, "format_version": 2, "params": {}, "mlp_state_dicts": {}})
    except ValueError as e:
        rejection_msgs["step2_v2_capture"] = str(e)
    try:
        restored.restore((torch.zeros(1), torch.zeros(1)))
    except ValueError as e:
        rejection_msgs["hac_legacy_tuple"] = str(e)

    # 4. Continue training Steps 6..10 on both original and restored models
    resume_trace = []
    for step in range(6, 11):
        lrs_a = model.update_learning_rate(step)
        lrs_b = restored.update_learning_rate(step)
        cam = cam0 if (step % 2 == 1) else cam1
        gt = cam.original_image.cuda()

        pkg_a = render_smol(cam, model, pipe_args, bg_color, use_prefilter=False)
        loss_a = (1.0 - opt_args.lambda_dssim) * l1_loss(pkg_a["render"], gt) + opt_args.lambda_dssim * (
            1.0 - ssim(pkg_a["render"], gt)
        )
        loss_a.backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        pkg_b = render_smol(cam, restored, pipe_args, bg_color, use_prefilter=False)
        loss_b = (1.0 - opt_args.lambda_dssim) * l1_loss(pkg_b["render"], gt) + opt_args.lambda_dssim * (
            1.0 - ssim(pkg_b["render"], gt)
        )
        loss_b.backward()
        restored.optimizer.step()
        restored.optimizer.zero_grad(set_to_none=True)

        lr_max_diff = max(abs(lrs_a[k] - lrs_b[k]) for k in lrs_a)
        resume_trace.append(
            {
                "step": step,
                "loss_orig": float(loss_a.item()),
                "loss_resumed": float(loss_b.item()),
                "loss_abs_diff": abs(float(loss_a.item()) - float(loss_b.item())),
                "lr_max_diff": lr_max_diff,
            }
        )

    with torch.no_grad():
        out10_a = render_smol(cam0, model, pipe_args, bg_color, use_prefilter=False)
        out10_b = render_smol(cam0, restored, pipe_args, bg_color, use_prefilter=False)
    torchvision.utils.save_image(
        out10_a["render"].clamp(0.0, 1.0), os.path.join(out_dir, "cam0_step10_orig.png")
    )
    torchvision.utils.save_image(
        out10_b["render"].clamp(0.0, 1.0), os.path.join(out_dir, "cam0_step10_resumed.png")
    )

    step10_param_max_diff = 0.0
    for p_a, p_b in zip(model.parameters(), restored.parameters()):
        step10_param_max_diff = max(step10_param_max_diff, float((p_a - p_b).abs().max().item()))
    step10_render_max_diff = float((out10_a["render"] - out10_b["render"]).abs().max().item())

    report = {
        "audit_init": audit_init,
        "lr_milestones": lr_milestones,
        "update_records": update_records,
        "step5_restore": {
            "restored_iter": restored_iter,
            "param_max_diff": param_max_diff,
            "adam_state_max_diff": adam_state_max_diff,
            "attr_restore_diffs": attr_restore_diffs,
            "render_restore_max_diff": render_restore_max_diff,
        },
        "rejection_msgs": rejection_msgs,
        "resume_trace_steps_6_to_10": resume_trace,
        "step10_comparison": {
            "param_max_diff": step10_param_max_diff,
            "render_max_diff": step10_render_max_diff,
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
