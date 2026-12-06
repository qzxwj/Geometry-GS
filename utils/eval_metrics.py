"""Canonical image quality metric helpers shared across Smol-GS and HAC++ evaluations."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import torch
import torchvision.transforms.functional as tf
from PIL import Image

from utils.image_utils import psnr as compute_psnr
from utils.loss_utils import ssim as compute_ssim


def _to_4d_rgb_float(img: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.is_tensor(img):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(img).__name__}.")
    if img.ndim == 3:
        if img.shape[0] < 3:
            raise ValueError(f"{name} must have >= 3 channels, got shape {tuple(img.shape)}.")
        out = img[:3, :, :].unsqueeze(0)
    elif img.ndim == 4:
        if img.shape[0] != 1 or img.shape[1] < 3:
            raise ValueError(
                f"4D {name} must have shape [1, >=3, H, W], got {tuple(img.shape)}."
            )
        out = img[:, :3, :, :]
    else:
        raise ValueError(f"{name} must be 3D [C,H,W] or 4D [1,C,H,W], got {tuple(img.shape)}.")
    return torch.clamp(out.to(dtype=torch.float32), 0.0, 1.0)


def quantize_image_uint8(img: torch.Tensor) -> torch.Tensor:
    """Clamp to [0, 1] and simulate exact 8-bit PNG quantization matching torchvision.utils.save_image."""
    clamped = torch.clamp(img.to(dtype=torch.float32), 0.0, 1.0)
    return torch.clamp(torch.floor(clamped * 255.0 + 0.5), 0.0, 255.0) / 255.0


@torch.no_grad()
def compute_view_metrics(
    rendered: torch.Tensor,
    gt: torch.Tensor,
    lpips_fn: Optional[Any] = None,
    quantize_uint8: bool = False,
) -> Dict[str, float]:
    """Compute canonical 4D PSNR, 4D SSIM, and VGG LPIPS (normalized [0,1] -> [-1,1])."""
    pred_4d = _to_4d_rgb_float(rendered, "rendered")
    gt_4d = _to_4d_rgb_float(gt, "gt").to(device=pred_4d.device)
    if tuple(pred_4d.shape) != tuple(gt_4d.shape):
        raise ValueError(
            f"Shape mismatch between rendered {tuple(pred_4d.shape)} and gt {tuple(gt_4d.shape)}."
        )

    if quantize_uint8:
        pred_4d = quantize_image_uint8(pred_4d)
        gt_4d = quantize_image_uint8(gt_4d)

    psnr_val = float(compute_psnr(pred_4d, gt_4d).mean().item())
    ssim_val = float(compute_ssim(pred_4d, gt_4d).mean().item())
    out: Dict[str, float] = {
        "psnr": psnr_val,
        "ssim": ssim_val,
    }
    if lpips_fn is not None:
        lp_val = float(lpips_fn(pred_4d, gt_4d, normalize=True).detach().mean().item())
        out["lpips"] = lp_val
    return out


@torch.no_grad()
def evaluate_image_directories(
    renders_dir: str,
    gt_dir: str,
    device: str = "cuda",
    lpips_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate matching PNG images in `renders_dir` and `gt_dir` under canonical metrics."""
    if not os.path.isdir(renders_dir):
        raise FileNotFoundError(f"renders_dir not found: {renders_dir}")
    if not os.path.isdir(gt_dir):
        raise FileNotFoundError(f"gt_dir not found: {gt_dir}")

    render_names = sorted(f for f in os.listdir(renders_dir) if f.lower().endswith(".png"))
    gt_names = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith(".png"))
    if not render_names:
        raise ValueError(f"No PNG files found in renders_dir: {renders_dir}")
    if render_names != gt_names:
        raise ValueError(
            f"Filename mismatch between renders_dir ({len(render_names)} files) and gt_dir ({len(gt_names)} files)."
        )

    target_dev = torch.device(device)
    if lpips_fn is None:
        import lpips as lpips_pkg

        lpips_fn = lpips_pkg.LPIPS(net="vgg").to(device=target_dev).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)

    psnr_vals: List[float] = []
    ssim_vals: List[float] = []
    lpips_vals: List[float] = []
    per_view: List[Dict[str, Any]] = []

    for idx, fname in enumerate(render_names):
        with Image.open(os.path.join(renders_dir, fname)) as r_im:
            r_t = tf.to_tensor(r_im.convert("RGB")).unsqueeze(0).to(device=target_dev)
        with Image.open(os.path.join(gt_dir, fname)) as g_im:
            g_t = tf.to_tensor(g_im.convert("RGB")).unsqueeze(0).to(device=target_dev)
        m = compute_view_metrics(r_t, g_t, lpips_fn=lpips_fn, quantize_uint8=False)
        psnr_vals.append(m["psnr"])
        ssim_vals.append(m["ssim"])
        lpips_vals.append(m["lpips"])
        per_view.append({"view_index": idx, "image_name": fname, **m})

    n = len(render_names)
    return {
        "num_views": n,
        "psnr": float(sum(psnr_vals) / n),
        "ssim": float(sum(ssim_vals) / n),
        "lpips": float(sum(lpips_vals) / n),
        "per_view_metrics": per_view,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Canonical 3DGS/Smol-GS PNG directory evaluator.")
    parser.add_argument("--renders-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    res = evaluate_image_directories(
        renders_dir=args.renders_dir,
        gt_dir=args.gt_dir,
        device=args.device,
    )
    if args.out_json:
        out_dir = os.path.dirname(os.path.abspath(args.out_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(res, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print(
        json.dumps(
            {
                "num_views": res["num_views"],
                "psnr": res["psnr"],
                "ssim": res["ssim"],
                "lpips": res["lpips"],
            }
        )
    )


if __name__ == "__main__":
    main()
