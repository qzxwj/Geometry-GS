"""CUDA Footprint-Integrated Adaptive Dual-2D Effective Rank Regularization for Geometry-GS.

Implements Scheme 1:
  1. Pixel-space dimensionless 1D-structure / detail demand map a(p) in [0, 1]:
     - 2D GT image structure tensor coherence * saturating gradient energy
       (protects 1D sharp edges/lines while keeping smooth planes and isotropic 2D textures low).
     - Projective-invariant inverse-depth curvature kappa_d = |G_s1(1/z) - G_s2(1/z)| / max(G_s1, G_s2)
       (identically zero on any tilted 3D flat plane; spikes on 1D bars, spokes, silhouettes, foliage).
  2. Standalone read-only CUDA footprint integrator (`csrc/smol_footprint_structure.cu`):
     - Reuses exact tile-sorted buffers from unmodified `diff_gaussian_rasterization` forward pass.
     - Integrates pixel demand a(p) over each Gaussian's exact visibility footprint w_{p,k} = alpha * T.
     - Immune to occluded Stage 2 fog; strictly detached (zero opacity gradient leakage); 0% inference overhead.
  3. Symmetric Dual-2D Effective Rank Regularization on sorted physical scales s_1 >= s_2 >= s_3:
     - Tangential 2D rank erank_par(s_1, s_2) in [1, 2]: pushes smooth-surface needles toward healthy disks
       with adaptive floor tau_par(k) = 1 + (tau_par_max - 1) * s_k. Strictly dL/dl_3 == 0 (never inflates spheres).
     - Cross-sectional 2D rank erank_perp(s_2, s_3) in [1, 2]: suppresses cylinder needles and fat spheres
       on 2D surfaces (erank_perp > tau_perp) while leaving true 1D cylindrical spokes/foliage untouched.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import _C as dgr_C
from torch.utils.cpp_extension import load as load_cpp_extension

from gaussian_renderer.smol_renderer import (
    _make_raster_settings,
    decode_abstract_gaussians,
    prefilter_abstract_gaussians,
)
from scene.smol_gaussian_model import SmolGaussianModel

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CUDA_SRC = _REPO_ROOT / "csrc" / "smol_footprint_structure.cu"
_BUILD_DIR = _REPO_ROOT / "build" / "smol_footprint_structure_cuda"
_EXTENSION_MODULE: Optional[Any] = None


def get_footprint_structure_cuda_extension(verbose: bool = False) -> Any:
    """Lazily compile and cache the standalone read-only CUDA footprint structure extension."""
    global _EXTENSION_MODULE
    if _EXTENSION_MODULE is not None:
        return _EXTENSION_MODULE
    if not _CUDA_SRC.exists():
        raise FileNotFoundError(f"CUDA footprint structure source not found: {_CUDA_SRC}")
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    _EXTENSION_MODULE = load_cpp_extension(
        name="smol_footprint_structure_ext",
        sources=[str(_CUDA_SRC)],
        build_directory=str(_BUILD_DIR),
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=bool(verbose),
    )
    return _EXTENSION_MODULE


@dataclass
class SmolAdaptiveErankConfig:
    """Configuration for CUDA footprint-integrated adaptive dual-2D effective rank regularization."""

    lambda_par: float = 0.0
    lambda_perp: float = 0.0
    tau_par_max: float = 1.80
    tau_perp: float = 1.25
    eps: float = 0.01
    sigma_img: float = 0.08
    sigma_depth: float = 0.05
    blur_sigma_img: float = 1.2
    blur_sigma_depth_fine: float = 0.8
    blur_sigma_depth_coarse: float = 2.0
    alpha_min: float = 0.50
    z_min: float = 0.05
    min_w_sum: float = 0.10
    min_vis_views: int = 3
    min_view_w: float = 0.05
    start_step: int = 15000
    end_step: int = 30000
    ramp_steps: int = 500
    refresh_interval: int = 500
    stage2_refresh_interval: int = 1000
    num_refresh_views: int = 24

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.lambda_par)) or float(self.lambda_par) < 0.0:
            raise ValueError(f"lambda_par must be finite >= 0, got {self.lambda_par}")
        if not math.isfinite(float(self.lambda_perp)) or float(self.lambda_perp) < 0.0:
            raise ValueError(f"lambda_perp must be finite >= 0, got {self.lambda_perp}")
        if not (1.0 < float(self.tau_par_max) <= 2.0):
            raise ValueError(f"tau_par_max must lie in (1, 2], got {self.tau_par_max}")
        if not (1.0 <= float(self.tau_perp) < 2.0):
            raise ValueError(f"tau_perp must lie in [1, 2), got {self.tau_perp}")
        if not math.isfinite(float(self.eps)) or float(self.eps) <= 0.0:
            raise ValueError(f"eps must be finite > 0, got {self.eps}")
        if float(self.sigma_img) <= 0.0 or float(self.sigma_depth) <= 0.0:
            raise ValueError("sigma_img and sigma_depth must be > 0.")
        if int(self.start_step) < 0 or int(self.end_step) < 0 or int(self.ramp_steps) < 0:
            raise ValueError("start_step, end_step, ramp_steps must be >= 0.")
        if int(self.end_step) > 0 and int(self.end_step) <= int(self.start_step):
            raise ValueError(f"end_step ({self.end_step}) must be 0 or > start_step ({self.start_step}).")
        if int(self.refresh_interval) < 1 or int(self.stage2_refresh_interval) < 1:
            raise ValueError("refresh intervals must be >= 1.")
        if int(self.num_refresh_views) < 1:
            raise ValueError("num_refresh_views must be >= 1.")
        if int(self.min_vis_views) < 1:
            raise ValueError("min_vis_views must be >= 1.")
        if float(self.min_view_w) < 0.0:
            raise ValueError("min_view_w must be >= 0.")

    @property
    def enabled(self) -> bool:
        return (float(self.lambda_par) > 0.0) or (float(self.lambda_perp) > 0.0)

    def effective_scale(self, global_step: int) -> float:
        """Schedule ramp multiplier in [0, 1] for `global_step`."""
        if not self.enabled:
            return 0.0
        step = int(global_step)
        if step < int(self.start_step):
            return 0.0
        if int(self.end_step) > 0 and step >= int(self.end_step):
            return 0.0
        ramp = int(self.ramp_steps)
        if ramp > 0:
            return min(1.0, float(step - int(self.start_step) + 1) / float(ramp))
        return 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lambda_par": float(self.lambda_par),
            "lambda_perp": float(self.lambda_perp),
            "tau_par_max": float(self.tau_par_max),
            "tau_perp": float(self.tau_perp),
            "eps": float(self.eps),
            "sigma_img": float(self.sigma_img),
            "sigma_depth": float(self.sigma_depth),
            "blur_sigma_img": float(self.blur_sigma_img),
            "blur_sigma_depth_fine": float(self.blur_sigma_depth_fine),
            "blur_sigma_depth_coarse": float(self.blur_sigma_depth_coarse),
            "alpha_min": float(self.alpha_min),
            "z_min": float(self.z_min),
            "min_w_sum": float(self.min_w_sum),
            "min_vis_views": int(self.min_vis_views),
            "min_view_w": float(self.min_view_w),
            "start_step": int(self.start_step),
            "end_step": int(self.end_step),
            "ramp_steps": int(self.ramp_steps),
            "refresh_interval": int(self.refresh_interval),
            "stage2_refresh_interval": int(self.stage2_refresh_interval),
            "num_refresh_views": int(self.num_refresh_views),
        }


def _gaussian_blur_2d(x: torch.Tensor, sigma: float, pad_mode: str = "replicate") -> torch.Tensor:
    """Separable 2D Gaussian blur on `[1, C, H, W]` float32 tensor."""
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(2.5 * float(sigma))))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k1d = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
    k1d = k1d / k1d.sum()
    c = int(x.shape[1])
    kx = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous()
    ky = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous()
    out = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode=pad_mode), kx, groups=c)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode=pad_mode), ky, groups=c)
    return out


@torch.no_grad()
def compute_image_1d_structure_map(
    gt_image: torch.Tensor,
    sigma_img: float = 0.08,
    blur_sigma: float = 1.2,
) -> torch.Tensor:
    """Compute dimensionless pixel-space 2D image 1D-edge demand map a_img in [0, 1], shape [H, W].

    Combines 2D structure tensor directional coherence C = (mu1 - mu2) / (mu1 + mu2 + eps)
    with saturating gradient energy 1 - exp(-sqrt(mu1 + mu2) / sigma_img).
    """
    img = gt_image.detach().float()
    if img.ndim == 3 and img.shape[0] >= 3:
        gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    elif img.ndim == 3:
        gray = img.mean(dim=0)
    else:
        gray = img
    gray4 = gray.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    # Sobel / 4.0 so a 1.0 step edge produces gradient magnitude ~1.0 (consistent with finite diff)
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(2, 3).contiguous()

    g_pad = F.pad(gray4, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(g_pad, kx)
    gy = F.conv2d(g_pad, ky)

    j_stack = torch.cat([gx * gx, gx * gy, gy * gy], dim=1)  # [1, 3, H, W]
    j_blur = _gaussian_blur_2d(j_stack, sigma=float(blur_sigma), pad_mode="replicate")
    jxx = j_blur[0, 0]
    jxy = j_blur[0, 1]
    jyy = j_blur[0, 2]

    tr = (jxx + jyy).clamp_min(0.0)
    diff = jxx - jyy
    delta = torch.sqrt((diff * diff + 4.0 * jxy * jxy).clamp_min(0.0))
    coherence = delta / (tr + 1e-8)
    energy = torch.sqrt(tr + 1e-12)
    sat_energy = 1.0 - torch.exp(-energy / float(sigma_img))
    return (coherence * sat_energy).clamp(0.0, 1.0).contiguous()


@torch.no_grad()
def compute_projective_depth_1d_map(
    inv_z_accum: torch.Tensor,
    alpha_accum: torch.Tensor,
    sigma_depth: float = 0.05,
    blur_sigma_fine: float = 0.8,
    blur_sigma_coarse: float = 2.0,
    alpha_min: float = 0.50,
    border_px: int = 2,
) -> torch.Tensor:
    """Compute projective-invariant inverse-depth curvature map a_depth in [0, 1], shape [H, W].

    Under perspective projection, inverse depth 1/z is strictly affine in screen coords (x, y)
    on any 3D plane at any slant angle. Hence symmetric Gaussian Difference-of-Gaussians
    |G_fine(1/z) - G_coarse(1/z)| / max(G_fine, G_coarse) is identically zero on tilted planes
    and spikes on 1D thin bars, spokes, bench slats, object silhouettes, and foliage.
    """
    solid = alpha_accum >= float(alpha_min)
    inv_z = torch.where(
        solid,
        inv_z_accum / alpha_accum.clamp_min(1e-6),
        torch.zeros_like(inv_z_accum),
    ).float()
    inv_z4 = inv_z.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    d_fine = _gaussian_blur_2d(inv_z4, sigma=float(blur_sigma_fine), pad_mode="replicate")[0, 0]
    d_coarse = _gaussian_blur_2d(inv_z4, sigma=float(blur_sigma_coarse), pad_mode="replicate")[0, 0]

    denom = torch.maximum(d_fine, d_coarse)
    kappa = torch.where(
        denom > 1e-5,
        torch.abs(d_fine - d_coarse) / denom.clamp_min(1e-6),
        torch.zeros_like(denom),
    )
    a_depth = (1.0 - torch.exp(-kappa / float(sigma_depth))).clamp(0.0, 1.0)

    # Suppress replicate-pad boundary artifact on the outermost border pixels
    b = int(border_px)
    if b > 0 and a_depth.shape[0] > 2 * b and a_depth.shape[1] > 2 * b:
        a_depth[:b, :] = 0.0
        a_depth[-b:, :] = 0.0
        a_depth[:, :b] = 0.0
        a_depth[:, -b:] = 0.0
    return a_depth.contiguous()


def _select_evenly_spaced_views(cameras: Sequence[Any], num_views: int) -> List[Any]:
    total = len(cameras)
    if total == 0:
        return []
    m = min(total, int(num_views))
    if m == total:
        return list(cameras)
    idx = np.linspace(0, total - 1, num=m, dtype=np.int64)
    return [cameras[int(i)] for i in idx]


@torch.no_grad()
def compute_multiview_footprint_structure(
    model: SmolGaussianModel,
    cameras: Sequence[Any],
    pipe: Any,
    config: SmolAdaptiveErankConfig,
    use_prefilter: bool = True,
) -> Dict[str, Any]:
    """Aggregate exact CUDA footprint-integrated structure scores across multiple training views.

    Preserves Python/NumPy/Torch RNG states and model train/eval mode.
    """
    dev = model.device
    n_pts = int(model.num_gaussians)
    if n_pts == 0 or len(cameras) == 0:
        z = torch.zeros((n_pts,), dtype=torch.float32, device=dev)
        zb = torch.zeros((n_pts,), dtype=torch.bool, device=dev)
        return {
            "num_views": 0,
            "w_sum": z,
            "vis_views": torch.zeros((n_pts,), dtype=torch.int32, device=dev),
            "a_img": z.clone(),
            "a_depth": z.clone(),
            "a_comb": z.clone(),
            "smooth_score": z.clone(),
            "valid_mask": zb,
            "hit_pixels": z.clone(),
        }

    py_rng = random.getstate()
    np_rng = np.random.get_state()
    torch_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
    was_training = bool(model.training)

    try:
        model.eval()
        sel_cams = _select_evenly_spaced_views(cameras, config.num_refresh_views)
        ext = get_footprint_structure_cuda_extension()

        w_sum_all = torch.zeros((n_pts,), dtype=torch.float32, device=dev)
        vis_views_all = torch.zeros((n_pts,), dtype=torch.int32, device=dev)
        a_img_sum_all = torch.zeros((n_pts,), dtype=torch.float32, device=dev)
        a_dep_sum_all = torch.zeros((n_pts,), dtype=torch.float32, device=dev)
        a_cmb_sum_all = torch.zeros((n_pts,), dtype=torch.float32, device=dev)
        hit_px_all = torch.zeros((n_pts,), dtype=torch.float32, device=dev)

        bg_zero = torch.zeros((3,), dtype=torch.float32, device=dev)
        empty_t = torch.empty((0,), dtype=torch.float32, device=dev)

        for cam in sel_cams:
            vis_mask = None
            if use_prefilter:
                vis_mask = prefilter_abstract_gaussians(
                    viewpoint_camera=cam,
                    pc=model,
                    pipe=pipe,
                    bg_color=bg_zero,
                )
            dec = decode_abstract_gaussians(
                viewpoint_camera=cam,
                pc=model,
                visible_mask=vis_mask,
            )
            idx = dec["rendered_to_abstract_idx"]
            m_pts = int(idx.numel())
            if m_pts == 0:
                continue

            means3d = dec["means3D"].contiguous()
            opacity = dec["opacity"].contiguous()
            scales = dec["scales"].contiguous()
            rotations = dec["rotations"].contiguous()

            # Compute camera-space inverse depth [inv_z, 1.0, 0.0] for single-pass depth + buffer build
            wvt = cam.world_view_transform.to(device=dev, dtype=torch.float32)
            z_cam = (
                means3d[:, 0] * wvt[0, 2]
                + means3d[:, 1] * wvt[1, 2]
                + means3d[:, 2] * wvt[2, 2]
                + wvt[3, 2]
            )
            inv_z_attr = 1.0 / torch.clamp(z_cam, min=float(config.z_min))
            depth_attr = torch.stack(
                (inv_z_attr, torch.ones_like(inv_z_attr), torch.zeros_like(inv_z_attr)),
                dim=-1,
            ).contiguous()

            img_h = int(cam.image_height)
            img_w = int(cam.image_width)
            settings = _make_raster_settings(
                viewpoint_camera=cam,
                bg_color=bg_zero,
                scaling_modifier=1.0,
                debug=bool(getattr(pipe, "debug", False)),
            )
            num_rendered, rendered_depth, _, geom_buf, bin_buf, img_buf = dgr_C.rasterize_gaussians(
                settings.bg,
                means3d,
                depth_attr,
                opacity,
                scales,
                rotations,
                float(settings.scale_modifier),
                empty_t,
                settings.viewmatrix,
                settings.projmatrix,
                float(settings.tanfovx),
                float(settings.tanfovy),
                img_h,
                img_w,
                empty_t,
                int(settings.sh_degree),
                settings.campos,
                bool(settings.prefiltered),
                bool(settings.debug),
            )
            if int(num_rendered) <= 0:
                continue

            gt_img = cam.original_image.to(device=dev, dtype=torch.float32)
            pix_a_img = compute_image_1d_structure_map(
                gt_img,
                sigma_img=float(config.sigma_img),
                blur_sigma=float(config.blur_sigma_img),
            )
            pix_a_depth = compute_projective_depth_1d_map(
                inv_z_accum=rendered_depth[0],
                alpha_accum=rendered_depth[1],
                sigma_depth=float(config.sigma_depth),
                blur_sigma_fine=float(config.blur_sigma_depth_fine),
                blur_sigma_coarse=float(config.blur_sigma_depth_coarse),
                alpha_min=float(config.alpha_min),
            )
            pix_a_comb = (1.0 - (1.0 - pix_a_img) * (1.0 - pix_a_depth)).clamp(0.0, 1.0).contiguous()

            w_v, a_img_v, a_dep_v, a_cmb_v, hit_v = ext.integrate_footprint_structure(
                pix_a_img,
                pix_a_depth,
                pix_a_comb,
                geom_buf,
                bin_buf,
                img_buf,
                img_h,
                img_w,
                m_pts,
                int(num_rendered),
            )
            w_sum_all.index_add_(0, idx, w_v)
            vis_views_all.index_add_(0, idx, (w_v >= float(config.min_view_w)).to(torch.int32))
            a_img_sum_all.index_add_(0, idx, a_img_v)
            a_dep_sum_all.index_add_(0, idx, a_dep_v)
            a_cmb_sum_all.index_add_(0, idx, a_cmb_v)
            hit_px_all.index_add_(0, idx, hit_v)

        eff_min_vis = min(int(config.min_vis_views), len(sel_cams))
        valid = (w_sum_all >= float(config.min_w_sum)) & (vis_views_all >= eff_min_vis)
        denom = w_sum_all.clamp_min(1e-8)
        a_img = torch.where(valid, (a_img_sum_all / denom).clamp(0.0, 1.0), torch.zeros_like(w_sum_all))
        a_depth = torch.where(valid, (a_dep_sum_all / denom).clamp(0.0, 1.0), torch.zeros_like(w_sum_all))
        a_comb = torch.where(valid, (a_cmb_sum_all / denom).clamp(0.0, 1.0), torch.zeros_like(w_sum_all))
        smooth_score = torch.where(valid, (1.0 - a_comb).clamp(0.0, 1.0), torch.zeros_like(w_sum_all))

        return {
            "num_views": len(sel_cams),
            "w_sum": w_sum_all.detach(),
            "vis_views": vis_views_all.detach(),
            "a_img": a_img.detach(),
            "a_depth": a_depth.detach(),
            "a_comb": a_comb.detach(),
            "smooth_score": smooth_score.detach(),
            "valid_mask": valid.detach(),
            "hit_pixels": hit_px_all.detach(),
        }
    finally:
        model.train(was_training)
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, dev)


def compute_dual_2d_erank_from_log_scales(
    log_scales: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute orthogonal tangential erank_par(s_1, s_2) and thickness erank_perp(s_2, s_3) in [1, 2].

    Uses log-space sigmoid/logsigmoid on descending sorted log-scales (l_1 >= l_2 >= l_3) for
    exact numerical stability and zero NaN gradients even at extreme aspect ratios.
    """
    l_sorted, _ = torch.sort(log_scales, dim=-1, descending=True)
    l1 = l_sorted[:, 0]
    l2 = l_sorted[:, 1]
    l3 = l_sorted[:, 2]

    # Clamp log-diff at 20.0 (ratio ~4.8e8) to keep sigmoid*logsigmoid strictly finite
    d12 = torch.clamp(l1 - l2, min=0.0, max=20.0)
    d23 = torch.clamp(l2 - l3, min=0.0, max=20.0)

    two_d12 = 2.0 * d12
    p1 = torch.sigmoid(two_d12)
    p2 = torch.sigmoid(-two_d12)
    h_par = -(p1 * F.logsigmoid(two_d12) + p2 * F.logsigmoid(-two_d12))
    erank_par = torch.exp(h_par)

    two_d23 = 2.0 * d23
    q2 = torch.sigmoid(two_d23)
    q3 = torch.sigmoid(-two_d23)
    h_perp = -(q2 * F.logsigmoid(two_d23) + q3 * F.logsigmoid(-two_d23))
    erank_perp = torch.exp(h_perp)

    return erank_par, erank_perp


def compute_adaptive_erank_loss(
    log_scales: torch.Tensor,
    smooth_score: torch.Tensor,
    valid_mask: torch.Tensor,
    config: SmolAdaptiveErankConfig,
    schedule_scale: float = 1.0,
) -> Dict[str, Any]:
    """Compute symmetric dual-2D adaptive effective rank regularization loss.

    Args:
        log_scales: `[N, 3]` autograd-connected physical log-scales.
        smooth_score: `[M]` detached per-Gaussian smooth surface score s_k in [0, 1].
            If M < N (e.g., newly appended children between refreshes), tail is zero-padded.
        valid_mask: `[M]` detached boolean visibility mask.
        config: `SmolAdaptiveErankConfig`.
        schedule_scale: Ramp multiplier in `[0, 1]`.

    Returns:
        Dict with `loss_par`, `loss_perp`, `weighted_loss`, and summary diagnostics.
    """
    device = log_scales.device
    dtype = log_scales.dtype
    n = int(log_scales.shape[0])
    lam_par = float(config.lambda_par) * float(schedule_scale)
    lam_perp = float(config.lambda_perp) * float(schedule_scale)

    if n == 0 or (lam_par <= 0.0 and lam_perp <= 0.0):
        zero = log_scales.sum() * 0.0
        return {
            "loss_par": zero,
            "loss_perp": zero,
            "weighted_loss": zero,
            "active_frac": 0.0,
            "mean_smooth_score": 0.0,
            "mean_erank_par": 0.0,
            "mean_erank_perp": 0.0,
            "active_par_frac": 0.0,
            "active_perp_frac": 0.0,
        }

    m = int(smooth_score.shape[0])
    if m < n:
        s_k = torch.zeros((n,), device=device, dtype=dtype)
        s_k[:m] = smooth_score.detach().to(device=device, dtype=dtype)
        v_k = torch.zeros((n,), device=device, dtype=torch.bool)
        v_k[:m] = valid_mask.detach().to(device=device, dtype=torch.bool)
    elif m == n:
        s_k = smooth_score.detach().to(device=device, dtype=dtype)
        v_k = valid_mask.detach().to(device=device, dtype=torch.bool)
    else:
        raise ValueError(
            f"Adaptive erank cache size ({m}) exceeds current model num_gaussians ({n}); "
            "cache must be invalidated or refreshed after pruning."
        )

    active_count = int(v_k.sum().item())
    if active_count == 0:
        zero = log_scales.sum() * 0.0
        return {
            "loss_par": zero,
            "loss_perp": zero,
            "weighted_loss": zero,
            "active_frac": 0.0,
            "mean_smooth_score": 0.0,
            "mean_erank_par": 0.0,
            "mean_erank_perp": 0.0,
            "active_par_frac": 0.0,
            "active_perp_frac": 0.0,
        }

    # Restrict autograd graph to valid visible Gaussians for speed & clean normalization
    s_act = s_k[v_k]
    erank_par, erank_perp = compute_dual_2d_erank_from_log_scales(log_scales[v_k])

    eps = float(config.eps)
    tau_par = 1.0 + (float(config.tau_par_max) - 1.0) * s_act
    raw_par = F.relu(
        -torch.log((erank_par - 1.0 + eps).clamp_min(1e-8))
        + torch.log((tau_par - 1.0 + eps).clamp_min(1e-8))
    )
    loss_par = (s_act * raw_par).mean()

    raw_perp = F.relu(erank_perp - float(config.tau_perp))
    loss_perp = (s_act * raw_perp).mean()

    weighted_loss = lam_par * loss_par + lam_perp * loss_perp

    with torch.no_grad():
        return {
            "loss_par": loss_par,
            "loss_perp": loss_perp,
            "weighted_loss": weighted_loss,
            "active_frac": float(active_count) / float(n),
            "mean_smooth_score": float(s_act.mean().item()),
            "mean_erank_par": float(erank_par.mean().item()),
            "mean_erank_perp": float(erank_perp.mean().item()),
            "active_par_frac": float((raw_par > 0.0).float().mean().item()),
            "active_perp_frac": float((raw_perp > 0.0).float().mean().item()),
        }


class AdaptiveErankStructureCache:
    """Periodic multi-view CUDA footprint structure cache with exact persistent gaussian_id alignment."""

    def __init__(self, config: SmolAdaptiveErankConfig) -> None:
        self.config = config
        self.last_refresh_step: int = -1
        self.last_num_gaussians: int = -1
        self.refresh_count: int = 0
        self.cached_ids_sorted: Optional[torch.Tensor] = None
        self.smooth_score_sorted: Optional[torch.Tensor] = None
        self.valid_mask_sorted: Optional[torch.Tensor] = None
        # Fast-path direct tensors aligned to current model rows when no ADC mutation occurred
        self.smooth_score: Optional[torch.Tensor] = None
        self.valid_mask: Optional[torch.Tensor] = None
        self._aligned_version: int = -1
        self._aligned_num_gaussians: int = -1
        self.last_stats: Dict[str, Any] = {}

    def invalidate(self) -> None:
        self.cached_ids_sorted = None
        self.smooth_score_sorted = None
        self.valid_mask_sorted = None
        self.smooth_score = None
        self.valid_mask = None
        self.last_num_gaussians = -1
        self._aligned_version = -1
        self._aligned_num_gaussians = -1

    def needs_refresh(self, global_step: int, num_gaussians: int, is_stage2: bool) -> bool:
        if self.cached_ids_sorted is None or self.smooth_score_sorted is None:
            return True
        interval = (
            int(self.config.stage2_refresh_interval)
            if is_stage2
            else int(self.config.refresh_interval)
        )
        return (int(global_step) - int(self.last_refresh_step)) >= interval

    @torch.no_grad()
    def align_to_model(self, model: SmolGaussianModel) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(smooth_score, valid_mask)` aligned 1-to-1 with current `model.gaussian_id`."""
        n = int(model.num_gaussians)
        ver = int(getattr(model, "geometry_cache_version", -1))
        if (
            self.smooth_score is not None
            and self.valid_mask is not None
            and self._aligned_num_gaussians == n
            and self._aligned_version == ver
        ):
            return self.smooth_score, self.valid_mask

        dev = model.device
        if (
            self.cached_ids_sorted is None
            or self.smooth_score_sorted is None
            or self.valid_mask_sorted is None
            or int(self.cached_ids_sorted.numel()) == 0
            or n == 0
        ):
            z = torch.zeros((n,), dtype=torch.float32, device=dev)
            zb = torch.zeros((n,), dtype=torch.bool, device=dev)
            self.smooth_score = z
            self.valid_mask = zb
            self._aligned_num_gaussians = n
            self._aligned_version = ver
            return z, zb

        cur_ids = model.gaussian_id.detach().to(device=dev, dtype=torch.int64)
        c_ids = self.cached_ids_sorted
        pos = torch.searchsorted(c_ids, cur_ids)
        pos_safe = pos.clamp(max=int(c_ids.numel()) - 1)
        matched = (pos < int(c_ids.numel())) & (c_ids[pos_safe] == cur_ids)

        aligned_s = torch.where(
            matched,
            self.smooth_score_sorted[pos_safe],
            torch.zeros((n,), dtype=torch.float32, device=dev),
        )
        aligned_v = matched & self.valid_mask_sorted[pos_safe]
        self.smooth_score = aligned_s
        self.valid_mask = aligned_v
        self._aligned_num_gaussians = n
        self._aligned_version = ver
        return aligned_s, aligned_v

    @torch.no_grad()
    def maybe_refresh(
        self,
        model: SmolGaussianModel,
        cameras: Sequence[Any],
        pipe: Any,
        global_step: int,
        is_stage2: bool = False,
        force: bool = False,
    ) -> bool:
        if not force and not self.needs_refresh(global_step, model.num_gaussians, is_stage2):
            return False
        out = compute_multiview_footprint_structure(
            model=model,
            cameras=cameras,
            pipe=pipe,
            config=self.config,
            use_prefilter=True,
        )
        cur_ids = model.gaussian_id.detach().to(device=model.device, dtype=torch.int64)
        order = torch.argsort(cur_ids)
        self.cached_ids_sorted = cur_ids[order].contiguous()
        self.smooth_score_sorted = out["smooth_score"][order].contiguous()
        self.valid_mask_sorted = out["valid_mask"][order].contiguous()
        self.smooth_score = out["smooth_score"]
        self.valid_mask = out["valid_mask"]
        self._aligned_num_gaussians = int(model.num_gaussians)
        self._aligned_version = int(getattr(model, "geometry_cache_version", -1))
        self.last_refresh_step = int(global_step)
        self.last_num_gaussians = int(model.num_gaussians)
        self.refresh_count += 1
        valid = self.valid_mask
        self.last_stats = {
            "step": int(global_step),
            "num_gaussians": int(model.num_gaussians),
            "num_views": int(out["num_views"]),
            "valid_frac": float(valid.float().mean().item()) if valid.numel() > 0 else 0.0,
            "mean_smooth": float(self.smooth_score[valid].mean().item()) if bool(valid.any().item()) else 0.0,
            "mean_a_img": float(out["a_img"][valid].mean().item()) if bool(valid.any().item()) else 0.0,
            "mean_a_depth": float(out["a_depth"][valid].mean().item()) if bool(valid.any().item()) else 0.0,
        }
        return True
