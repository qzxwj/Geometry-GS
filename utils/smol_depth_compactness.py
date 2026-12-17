"""Differentiable Ray Depth Compactness Loss (Grabber B) for Geometry-GS.

Zero-CUDA-modification implementation reusing the existing `GaussianRasterizer`
via `colors_precomp = [u, 1, u^2]`, where `u = log(max(z_cam, z_min) / z_min) >= 0`.

Mathematical properties:
  - Scale-invariant relative ray thickness: Var(log z) ~= (sigma_z / D)^2,
    automatically unified across indoor and unbounded outdoor scenes.
  - Immune to float32 catastrophic cancellation at large depths (u in [0, ~10]).
  - Keeps accumulated alpha A differentiable in Var(u) = M2 / A - (M1 / A)^2 so that
      dVar / dw_k = ((u_k - u_bar)^2 - Var) / A,
    which simultaneously suppresses off-surface fog splats (|u_k - u_bar| > sigma_u)
    and reinforces core on-surface splats (|u_k - u_bar| < sigma_u).
  - Masks to solid interior pixels (A.detach() > alpha_min), downweights strong GT
    image edges via exp(-||grad I_gt|| / edge_sigma), and applies log-robust scaling
    log(1 + Var / eps_rel^2) to prevent silhouette erosion.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from diff_gaussian_rasterization import GaussianRasterizer
from gaussian_renderer.smol_renderer import _make_raster_settings


@dataclass
class SmolDepthCompactnessConfig:
    """Configuration for edge-aware robust log-depth ray variance regularization."""

    lambda_depth_var: float = 0.0
    start_step: int = 15000
    end_step: int = 30000
    ramp_steps: int = 500
    eps_rel: float = 0.05
    alpha_min: float = 0.90
    edge_sigma: float = 0.10
    z_min: float = 0.01
    interval: int = 4

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.lambda_depth_var)) or float(self.lambda_depth_var) < 0.0:
            raise ValueError(
                f"lambda_depth_var must be finite and >= 0.0, got {self.lambda_depth_var}."
            )
        if int(self.start_step) < 0:
            raise ValueError(f"start_step must be >= 0, got {self.start_step}.")
        if int(self.end_step) < 0:
            raise ValueError(f"end_step must be >= 0 (0 = no upper bound), got {self.end_step}.")
        if int(self.end_step) > 0 and int(self.end_step) <= int(self.start_step):
            raise ValueError(
                f"end_step ({self.end_step}) must be 0 or > start_step ({self.start_step})."
            )
        if int(self.ramp_steps) < 0:
            raise ValueError(f"ramp_steps must be >= 0, got {self.ramp_steps}.")
        if not math.isfinite(float(self.eps_rel)) or float(self.eps_rel) <= 0.0:
            raise ValueError(f"eps_rel must be finite and > 0.0, got {self.eps_rel}.")
        if not (0.0 < float(self.alpha_min) < 1.0):
            raise ValueError(f"alpha_min must lie in (0, 1), got {self.alpha_min}.")
        if not math.isfinite(float(self.edge_sigma)) or float(self.edge_sigma) < 0.0:
            raise ValueError(f"edge_sigma must be finite and >= 0.0, got {self.edge_sigma}.")
        if not math.isfinite(float(self.z_min)) or float(self.z_min) <= 0.0:
            raise ValueError(f"z_min must be finite and > 0.0, got {self.z_min}.")
        if int(self.interval) < 1:
            raise ValueError(f"interval must be >= 1, got {self.interval}.")

    def effective_lambda(self, global_step: int) -> float:
        base = float(self.lambda_depth_var)
        if base <= 0.0:
            return 0.0
        step = int(global_step)
        if step < int(self.start_step):
            return 0.0
        if int(self.end_step) > 0 and step >= int(self.end_step):
            return 0.0
        itv = int(self.interval)
        completed_step = step + 1
        if itv > 1 and ((completed_step - int(self.start_step)) % itv != 0):
            return 0.0
        ramp = int(self.ramp_steps)
        if ramp > 0:
            frac = min(1.0, float(step - int(self.start_step) + 1) / float(ramp))
            return base * frac
        return base

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "lambda_depth_var": float(self.lambda_depth_var),
            "start_step": int(self.start_step),
            "end_step": int(self.end_step),
            "ramp_steps": int(self.ramp_steps),
            "eps_rel": float(self.eps_rel),
            "alpha_min": float(self.alpha_min),
            "edge_sigma": float(self.edge_sigma),
            "z_min": float(self.z_min),
            "interval": int(self.interval),
        }
        return out


def _compute_gt_edge_weight(gt_image: torch.Tensor, edge_sigma: float) -> torch.Tensor:
    """Compute detached [H, W] edge-aware weight exp(-||grad I_gt|| / edge_sigma)."""
    with torch.no_grad():
        img = gt_image.detach().float()
        if img.ndim == 3 and img.shape[0] >= 3:
            gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
        elif img.ndim == 3:
            gray = img.mean(dim=0)
        else:
            gray = img
        if edge_sigma <= 0.0:
            return torch.ones_like(gray)
        gx = torch.abs(gray[:, 1:] - gray[:, :-1])
        gy = torch.abs(gray[1:, :] - gray[:-1, :])
        gx = F.pad(gx, (1, 0), mode="constant", value=0.0)
        gy = F.pad(gy, (0, 0, 1, 0), mode="constant", value=0.0)
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
        return torch.exp(-grad_mag / float(edge_sigma))


def compute_ray_depth_compactness_loss(
    viewpoint_camera: Any,
    means3d: torch.Tensor,
    opacity: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    gt_image: torch.Tensor,
    pipe: Any,
    config: SmolDepthCompactnessConfig,
    effective_lambda: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute differentiable edge-aware robust log-depth ray variance loss.

    Args:
        viewpoint_camera: Current training camera with `world_view_transform`.
        means3d: `[M, 3]` active Gaussian world centers (autograd-connected).
        opacity: `[M, 1]` decoded opacities (autograd-connected).
        scales: `[M, 3]` decoded physical scales (autograd-connected).
        rotations: `[M, 4]` normalized unit quaternions (autograd-connected).
        gt_image: `[3, H, W]` ground-truth RGB image in `[0, 1]`.
        pipe: PipelineParams object.
        config: `SmolDepthCompactnessConfig`.
        effective_lambda: Optional precomputed schedule-ramped lambda.

    Returns:
        Dict with `depth_var_loss` (unweighted scalar tensor),
        `weighted_depth_var_loss` (scalar tensor), `effective_lambda`,
        `valid_pixel_frac`, `rel_sigma_p50`, and `rel_sigma_mean`.
    """
    lam = float(config.lambda_depth_var if effective_lambda is None else effective_lambda)
    device = means3d.device
    dtype = means3d.dtype

    if means3d.shape[0] == 0 or lam <= 0.0:
        zero = torch.zeros((), dtype=dtype, device=device)
        return {
            "depth_var_loss": zero,
            "weighted_depth_var_loss": zero,
            "effective_lambda": lam,
            "valid_pixel_frac": 0.0,
            "rel_sigma_p50": 0.0,
            "rel_sigma_mean": 0.0,
        }

    # Differentiable camera-space depth z_cam = (means3d_h @ world_view_transform)[:, 2]
    wvt = viewpoint_camera.world_view_transform.to(device=device, dtype=dtype)
    z_cam = (
        means3d[:, 0] * wvt[0, 2]
        + means3d[:, 1] * wvt[1, 2]
        + means3d[:, 2] * wvt[2, 2]
        + wvt[3, 2]
    )
    z_min = float(config.z_min)
    z_safe = torch.clamp(z_cam, min=z_min)
    u = torch.log(z_safe / z_min)  # strictly >= 0, scale-invariant relative log-depth
    z_attr = torch.stack((u, torch.ones_like(u), u * u), dim=-1).contiguous()

    bg_zero = torch.zeros(3, dtype=dtype, device=device)
    settings = _make_raster_settings(
        viewpoint_camera=viewpoint_camera,
        bg_color=bg_zero,
        scaling_modifier=1.0,
        debug=bool(getattr(pipe, "debug", False)),
    )
    rasterizer = GaussianRasterizer(raster_settings=settings)
    screenspace = torch.zeros_like(means3d)

    moments, _ = rasterizer(
        means3D=means3d,
        means2D=screenspace,
        shs=None,
        colors_precomp=z_attr,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
    )

    m1 = moments[0]
    alpha = moments[1]
    m2 = moments[2]

    # Mask strictly to solid interior pixels (detached mask); keep alpha differentiable inside
    # m2/alpha - (m1/alpha)^2 so dVar/dw_k = ((u_k - u_bar)^2 - Var)/alpha cleanly suppresses
    # off-surface splats while reinforcing core on-surface splats.
    solid_mask = alpha.detach() > float(config.alpha_min)
    if not bool(solid_mask.any().item()):
        zero = (m1.sum() * 0.0)
        return {
            "depth_var_loss": zero,
            "weighted_depth_var_loss": zero,
            "effective_lambda": lam,
            "valid_pixel_frac": 0.0,
            "rel_sigma_p50": 0.0,
            "rel_sigma_mean": 0.0,
        }

    alpha_safe = torch.where(solid_mask, alpha, torch.ones_like(alpha))
    mean_u = m1 / alpha_safe
    mean_u2 = m2 / alpha_safe
    var_u = torch.clamp(mean_u2 - mean_u * mean_u, min=0.0)

    eps2 = float(config.eps_rel) ** 2
    robust_map = torch.log1p(var_u / eps2)

    edge_w = _compute_gt_edge_weight(gt_image, float(config.edge_sigma)).to(device=device, dtype=dtype)
    pixel_w = torch.where(solid_mask, edge_w, torch.zeros_like(edge_w))
    w_sum = pixel_w.sum()
    if float(w_sum.detach().item()) <= 1e-8:
        zero = (m1.sum() * 0.0)
        return {
            "depth_var_loss": zero,
            "weighted_depth_var_loss": zero,
            "effective_lambda": lam,
            "valid_pixel_frac": 0.0,
            "rel_sigma_p50": 0.0,
            "rel_sigma_mean": 0.0,
        }

    depth_var_loss = (pixel_w * robust_map).sum() / w_sum
    weighted_loss = lam * depth_var_loss

    with torch.no_grad():
        rel_sigma_valid = torch.sqrt(var_u[solid_mask])
        rel_sigma_p50 = float(torch.median(rel_sigma_valid).item())
        rel_sigma_mean = float(rel_sigma_valid.mean().item())
        valid_frac = float(solid_mask.float().mean().item())

    return {
        "depth_var_loss": depth_var_loss,
        "weighted_depth_var_loss": weighted_loss,
        "effective_lambda": lam,
        "valid_pixel_frac": valid_frac,
        "rel_sigma_p50": rel_sigma_p50,
        "rel_sigma_mean": rel_sigma_mean,
    }
