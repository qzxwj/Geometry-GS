"""Real-scene verification diagnostics for Step 6.5 (Adaptive Quantization + Gaussian NLL).

Part 1: 80-step Rate-Loss-Only distribution fitting on an N=16,384 deterministic
        subset of the verified 20k tandt/truck checkpoint (optimizing Hash + MLP_h).
Part 2: 50-step short joint optimization on the full N=563,413 20k checkpoint with
        real tandt/truck training cameras (resolution 2), measuring training loss
        dynamics, gradient flow, Q non-degeneracy, hard-quantized test evaluation,
        encode->decode roundtrip parity, and isolated Paper Eq. (7) diagnostics.
"""

from __future__ import annotations

import json
import os
import sys
import time
from argparse import ArgumentParser
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_smol
from scene.smol_gaussian_model import SmolGaussianModel
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
from utils.smol_quantization import (
    compute_gaussian_nll_rate_loss,
    hard_quantization,
    prepare_compression_batch,
    training_quantization,
)
from utils.smol_stage_entry import _load_scene_info
from utils.camera_utils import cameraList_from_camInfos


CKPT_20K_PATH = os.path.join(
    ROOT_DIR,
    "outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth",
)
SCENE_PATH = "/home/lsh/Data/xwj/data/tandt/truck"
OUT_DIR = os.path.join(ROOT_DIR, "outputs/step6_5_verify")
SUMMARY_PATH = os.path.join(OUT_DIR, "step6_5_summary.json")


def _tensor_summary(t: torch.Tensor) -> Dict[str, Any]:
    arr = t.detach().float().reshape(-1).cpu().numpy()
    q = np.quantile(arr, [0.0, 0.05, 0.5, 0.95, 1.0]).tolist()
    return {
        "shape": list(t.shape),
        "min": float(q[0]),
        "p05": float(q[1]),
        "median": float(q[2]),
        "p95": float(q[3]),
        "max": float(q[4]),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def _module_grad_norm(module: torch.nn.Module) -> float:
    total_sq = 0.0
    for p in module.parameters():
        if p.grad is not None:
            g = float(p.grad.detach().float().norm().item())
            total_sq += g * g
    return float(np.sqrt(total_sq))


def _module_delta_norm(before: List[torch.Tensor], module: torch.nn.Module) -> float:
    total_sq = 0.0
    for b, p in zip(before, module.parameters()):
        d = float((p.detach() - b).float().norm().item())
        total_sq += d * d
    return float(np.sqrt(total_sq))


@torch.no_grad()
def _evaluate_views(
    model: SmolGaussianModel,
    test_cams: List[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    override_feature: Optional[torch.Tensor] = None,
    override_scaling_controller: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    psnr_vals: List[float] = []
    ssim_vals: List[float] = []
    for cam in test_cams:
        pkg = render_smol(
            viewpoint_camera=cam,
            pc=model,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=True,
            override_feature=override_feature,
            override_scaling_controller=override_scaling_controller,
            retain_grad=False,
        )
        rendered = torch.clamp(pkg["render"], 0.0, 1.0)
        gt = torch.clamp(cam.original_image.to(rendered.device), 0.0, 1.0)
        psnr_vals.append(float(psnr(rendered.unsqueeze(0), gt.unsqueeze(0)).mean().item()))
        ssim_vals.append(float(ssim(rendered, gt).item()))
    return {
        "num_views": int(len(test_cams)),
        "psnr": float(np.mean(psnr_vals)),
        "ssim": float(np.mean(ssim_vals)),
    }


def run_part1_rate_only_fitting(model_state: Dict[str, Any], subset_n: int = 16_384, steps: int = 80) -> Dict[str, Any]:
    torch.manual_seed(2026)
    sub_model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
    sub_model.restore(model_state)
    sub_model.attach_entropy_context(init_hash_bound=True, register_in_optimizer=False)

    full_n = sub_model.num_gaussians
    idx = torch.linspace(0, full_n - 1, steps=subset_n, dtype=torch.long, device="cuda")
    xyz_sub = sub_model.get_xyz.detach()[idx].contiguous()
    raw_feat_sub = sub_model.get_feature.detach()[idx].contiguous()
    raw_log_s_sub = sub_model.get_scaling_controller_raw.detach()[idx].contiguous()
    entropy_ctx = sub_model.entropy_context

    # Freeze attributes; optimize only Hash Grid + MLP_h
    optimizer = torch.optim.Adam(
        [
            {"params": list(entropy_ctx.hash_grid.parameters()), "lr": 5e-3, "name": "hash_grid"},
            {"params": list(entropy_ctx.mlp_h.parameters()), "lr": 5e-3, "name": "mlp_h"},
        ],
        eps=1e-15,
    )

    gen = torch.Generator(device="cuda").manual_seed(99)
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    with torch.no_grad():
        ep_init = entropy_ctx(xyz_sub, mode="eval", detach_coords=True)
        q_feat_init, _ = hard_quantization(raw_feat_sub, ep_init.feature_step)
        q_s_init, _ = hard_quantization(raw_log_s_sub, ep_init.scaling_step)
        nll_init = compute_gaussian_nll_rate_loss(
            q_feat_init, q_s_init, ep_init, include_eq7_diagnostic=True
        )

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        ep = entropy_ctx(xyz_sub, mode="train", detach_coords=True)
        z_f = training_quantization(raw_feat_sub, ep.feature_step, generator=gen)
        z_s = training_quantization(raw_log_s_sub, ep.scaling_step, generator=gen)
        nll = compute_gaussian_nll_rate_loss(z_f, z_s, ep, include_eq7_diagnostic=False)
        loss = nll["rate_loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Part 1 produced non-finite rate_loss at step {step}.")
        loss.backward()
        optimizer.step()

        if step in (1, 10, 20, 40, 60, steps):
            history.append(
                {
                    "step": int(step),
                    "rate_loss": float(nll["rate_loss"].item()),
                    "rate_f": float(nll["rate_f"].item()),
                    "rate_s": float(nll["rate_s"].item()),
                    "q_f_median": float(ep.feature_step.detach().median().item()),
                    "q_s_median": float(ep.scaling_step.detach().median().item()),
                    "f_clamped_frac": float(nll["lower_bound_stats"]["feature_clamped_fraction"]),
                    "s_clamped_frac": float(nll["lower_bound_stats"]["scaling_clamped_fraction"]),
                }
            )

    with torch.no_grad():
        ep_final = entropy_ctx(xyz_sub, mode="eval", detach_coords=True)
        q_feat_final, _ = hard_quantization(raw_feat_sub, ep_final.feature_step)
        q_s_final, _ = hard_quantization(raw_log_s_sub, ep_final.scaling_step)
        nll_final = compute_gaussian_nll_rate_loss(
            q_feat_final, q_s_final, ep_final, include_eq7_diagnostic=True
        )

    elapsed = time.perf_counter() - t0
    return {
        "subset_n": int(subset_n),
        "steps": int(steps),
        "elapsed_sec": float(elapsed),
        "eval_hard_init": {
            "rate_loss": float(nll_init["rate_loss"].item()),
            "rate_f": float(nll_init["rate_f"].item()),
            "rate_s": float(nll_init["rate_s"].item()),
            "lower_bound_stats": nll_init["lower_bound_stats"],
            "eq7_diagnostic": nll_init["eq7_diagnostic"],
            "feature_step": _tensor_summary(ep_init.feature_step),
            "scaling_step": _tensor_summary(ep_init.scaling_step),
        },
        "eval_hard_final": {
            "rate_loss": float(nll_final["rate_loss"].item()),
            "rate_f": float(nll_final["rate_f"].item()),
            "rate_s": float(nll_final["rate_s"].item()),
            "lower_bound_stats": nll_final["lower_bound_stats"],
            "eq7_diagnostic": nll_final["eq7_diagnostic"],
            "feature_step": _tensor_summary(ep_final.feature_step),
            "scaling_step": _tensor_summary(ep_final.scaling_step),
        },
        "history": history,
    }


def run_part2_short_joint_optimization(
    model_state: Dict[str, Any],
    train_cams: List[Any],
    test_cams: List[Any],
    pipe: Any,
    opt_args: Any,
    steps: int = 50,
    lambda_q: float = 5e-4,
) -> Dict[str, Any]:
    torch.manual_seed(2026)
    device = torch.device("cuda")
    bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=device)

    model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
    restored_iter = model.restore(model_state)
    model.attach_entropy_context(init_hash_bound=True, register_in_optimizer=True)

    # Snapshot initial parameters to measure movement after 50 joint steps
    init_xyz = model._xyz.detach().clone()
    init_feat = model._feature.detach().clone()
    init_log_s = model._scaling_controller.detach().clone()
    init_decoder = [p.detach().clone() for p in model.attribute_decoder.parameters()]
    init_hash = [p.detach().clone() for p in model.entropy_context.hash_grid.parameters()]
    init_mlp_h = [p.detach().clone() for p in model.entropy_context.mlp_h.parameters()]

    with torch.no_grad():
        unq_init = _evaluate_views(model, test_cams, pipe, bg_color)
        b_init = prepare_compression_batch(
            model, mode="eval_hard", include_eq7_diagnostic=True, return_stats=True
        )
        hard_init = _evaluate_views(
            model,
            test_cams,
            pipe,
            bg_color,
            override_feature=b_init.quantized_feature,
            override_scaling_controller=b_init.effective_scaling_controller,
        )

    rng = np.random.default_rng(1234)
    cam_order = rng.permutation(len(train_cams)).tolist()
    gen = torch.Generator(device="cuda").manual_seed(777)

    train_history: List[Dict[str, Any]] = []
    grad_snapshots: Dict[str, Dict[str, float]] = {}
    total_clamped_scales = 0
    t0 = time.perf_counter()

    for idx_step in range(steps):
        global_step = restored_iter + idx_step + 1
        lrs = model.update_learning_rate(global_step)

        cam = train_cams[cam_order[idx_step % len(cam_order)]]
        model.optimizer.zero_grad(set_to_none=True)

        batch = prepare_compression_batch(
            model,
            mode="train",
            generator=gen,
            detach_coords=True,
            include_eq7_diagnostic=False,
        )
        render_pkg = render_smol(
            viewpoint_camera=cam,
            pc=model,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=True,
            override_feature=batch.quantized_feature,
            override_scaling_controller=batch.effective_scaling_controller,
        )
        gt = cam.original_image.to(device=device)
        recon_loss = (1.0 - float(opt_args.lambda_dssim)) * l1_loss(
            render_pkg["render"], gt
        ) + float(opt_args.lambda_dssim) * (1.0 - ssim(render_pkg["render"], gt))
        total_loss = recon_loss + float(lambda_q) * batch.rate_loss

        if not (torch.isfinite(recon_loss) and torch.isfinite(batch.rate_loss) and torch.isfinite(total_loss)):
            raise RuntimeError(f"Non-finite loss encountered at step {global_step}.")

        total_loss.backward()

        if idx_step in (0, 1, steps - 1):
            grad_snapshots[f"step_{global_step}"] = {
                "xyz_grad_norm": float(model._xyz.grad.norm().item()) if model._xyz.grad is not None else 0.0,
                "feature_grad_norm": float(model._feature.grad.norm().item()) if model._feature.grad is not None else 0.0,
                "scaling_ctrl_grad_norm": float(model._scaling_controller.grad.norm().item())
                if model._scaling_controller.grad is not None
                else 0.0,
                "decoder_grad_norm": _module_grad_norm(model.attribute_decoder),
                "hash_grad_norm": _module_grad_norm(model.entropy_context.hash_grid),
                "mlp_h_grad_norm": _module_grad_norm(model.entropy_context.mlp_h),
            }

        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        n_clamped = model.project_log_scaling_controller(min_log=-12.0, max_log=5.0)
        total_clamped_scales += int(n_clamped)

        if idx_step in (0, 9, 19, 29, 39, steps - 1):
            train_history.append(
                {
                    "global_step": int(global_step),
                    "recon_loss": float(recon_loss.detach().item()),
                    "rate_loss": float(batch.rate_loss.detach().item()),
                    "rate_f": float(batch.rate_f.detach().item()),
                    "rate_s": float(batch.rate_s.detach().item()),
                    "total_loss": float(total_loss.detach().item()),
                    "lr_hash": float(lrs["hash"]),
                    "lr_mlp_h": float(lrs["mlp_h"]),
                    "q_f_median": float(batch.entropy_params.feature_step.detach().median().item()),
                    "q_s_median": float(batch.entropy_params.scaling_step.detach().median().item()),
                    "clamped_scales": int(n_clamped),
                }
            )

    elapsed = time.perf_counter() - t0
    torch.cuda.synchronize()

    with torch.no_grad():
        unq_final = _evaluate_views(model, test_cams, pipe, bg_color)
        b_final = prepare_compression_batch(
            model, mode="eval_hard", include_eq7_diagnostic=True, return_stats=True
        )
        hard_final = _evaluate_views(
            model,
            test_cams,
            pipe,
            bg_color,
            override_feature=b_final.quantized_feature,
            override_scaling_controller=b_final.effective_scaling_controller,
        )

        # Encode -> Decode roundtrip parity on full N=563,413 Gaussians and view 0
        b_enc = prepare_compression_batch(model, mode="encode")
        b_dec = prepare_compression_batch(
            model,
            mode="decode",
            feature_symbols=b_enc.feature_symbols,
            scaling_symbols=b_enc.scaling_symbols,
        )
        img_enc = render_smol(
            test_cams[0],
            model,
            pipe,
            bg_color,
            use_prefilter=True,
            override_feature=b_enc.quantized_feature,
            override_scaling_controller=b_enc.effective_scaling_controller,
        )["render"]
        img_dec = render_smol(
            test_cams[0],
            model,
            pipe,
            bg_color,
            use_prefilter=True,
            override_feature=b_dec.quantized_feature,
            override_scaling_controller=b_dec.effective_scaling_controller,
        )["render"]
        encode_decode_roundtrip = {
            "feature_max_diff": float((b_enc.quantized_feature - b_dec.quantized_feature).abs().max().item()),
            "scaling_max_diff": float(
                (b_enc.effective_scaling_controller - b_dec.effective_scaling_controller).abs().max().item()
            ),
            "rate_loss_diff": float((b_enc.rate_loss - b_dec.rate_loss).abs().item()),
            "view0_render_max_diff": float((img_enc - img_dec).abs().max().item()),
            "feature_symbol_min": int(b_enc.feature_symbols.min().item()),
            "feature_symbol_max": int(b_enc.feature_symbols.max().item()),
            "scaling_symbol_min": int(b_enc.scaling_symbols.min().item()),
            "scaling_symbol_max": int(b_enc.scaling_symbols.max().item()),
        }

    param_deltas = {
        "xyz_delta_norm": float((model._xyz.detach() - init_xyz).float().norm().item()),
        "feature_delta_norm": float((model._feature.detach() - init_feat).float().norm().item()),
        "scaling_ctrl_delta_norm": float((model._scaling_controller.detach() - init_log_s).float().norm().item()),
        "decoder_delta_norm": _module_delta_norm(init_decoder, model.attribute_decoder),
        "hash_delta_norm": _module_delta_norm(init_hash, model.entropy_context.hash_grid),
        "mlp_h_delta_norm": _module_delta_norm(init_mlp_h, model.entropy_context.mlp_h),
    }

    return {
        "restored_iteration": int(restored_iter),
        "num_gaussians": int(model.num_gaussians),
        "steps": int(steps),
        "lambda_q": float(lambda_q),
        "elapsed_sec": float(elapsed),
        "ms_per_step": float(elapsed * 1000.0 / steps),
        "total_clamped_scales": int(total_clamped_scales),
        "peak_allocated_mb": float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)),
        "eval_init": {
            "unquantized": unq_init,
            "eval_hard": hard_init,
            "rate_loss": float(b_init.rate_loss.item()),
            "rate_f": float(b_init.rate_f.item()),
            "rate_s": float(b_init.rate_s.item()),
            "lower_bound_stats": b_init.lower_bound_stats,
            "eq7_diagnostic": b_init.eq7_diagnostic,
            "feature_step": _tensor_summary(b_init.entropy_params.feature_step),
            "scaling_step": _tensor_summary(b_init.entropy_params.scaling_step),
        },
        "eval_final": {
            "unquantized": unq_final,
            "eval_hard": hard_final,
            "rate_loss": float(b_final.rate_loss.item()),
            "rate_f": float(b_final.rate_f.item()),
            "rate_s": float(b_final.rate_s.item()),
            "lower_bound_stats": b_final.lower_bound_stats,
            "eq7_diagnostic": b_final.eq7_diagnostic,
            "feature_step": _tensor_summary(b_final.entropy_params.feature_step),
            "scaling_step": _tensor_summary(b_final.entropy_params.scaling_step),
            "feature_std": _tensor_summary(b_final.entropy_params.feature_std),
            "scaling_std": _tensor_summary(b_final.entropy_params.scaling_std),
        },
        "grad_snapshots": grad_snapshots,
        "param_deltas": param_deltas,
        "encode_decode_roundtrip": encode_decode_roundtrip,
        "train_history": train_history,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Step 6.5 verification.")
    if not os.path.exists(CKPT_20K_PATH):
        raise FileNotFoundError(f"20k checkpoint not found: {CKPT_20K_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args(["-s", SCENE_PATH, "-r", "2", "--eval"])
    dataset = lp.extract(args)
    opt_args = op.extract(args)
    pipe = pp.extract(args)

    scene_info = _load_scene_info(dataset)
    train_cams = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
    test_cams = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)

    stage_ckpt = torch.load(CKPT_20K_PATH, map_location="cpu")
    model_state = stage_ckpt["model_state"]

    part1 = run_part1_rate_only_fitting(model_state, subset_n=16_384, steps=80)
    torch.cuda.reset_peak_memory_stats()
    part2 = run_part2_short_joint_optimization(
        model_state=model_state,
        train_cams=train_cams,
        test_cams=test_cams,
        pipe=pipe,
        opt_args=opt_args,
        steps=50,
        lambda_q=5e-4,
    )

    summary = {
        "checkpoint_path": CKPT_20K_PATH,
        "scene_path": SCENE_PATH,
        "resolution": int(dataset.resolution),
        "num_train_cameras": int(len(train_cams)),
        "num_test_cameras": int(len(test_cams)),
        "part1_rate_only_fitting": part1,
        "part2_short_joint_optimization": part2,
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
