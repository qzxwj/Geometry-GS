"""Standalone read-only CUDA per-Gaussian pixel-exact importance scorer for Geometry-GS.

Compiles and caches `csrc/smol_importance_scorer.cu` via PyTorch `cpp_extension.load`
(into `build/smol_importance_cuda`, ignored by git) and reuses the unmodified
`diff_gaussian_rasterization._C.rasterize_gaussians` forward buffers.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from diff_gaussian_rasterization import _C as dgr_C
from torch.utils.cpp_extension import load as load_cpp_extension

from gaussian_renderer.smol_renderer import (
    _make_raster_settings,
    decode_abstract_gaussians,
    prefilter_abstract_gaussians,
)
from scene.smol_gaussian_model import SmolGaussianModel

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CUDA_SRC = _REPO_ROOT / "csrc" / "smol_importance_scorer.cu"
_BUILD_DIR = _REPO_ROOT / "build" / "smol_importance_cuda"
_EXTENSION_MODULE: Optional[Any] = None


def get_importance_cuda_extension(verbose: bool = False) -> Any:
    """Lazily compile and cache the standalone read-only CUDA importance scorer."""
    global _EXTENSION_MODULE
    if _EXTENSION_MODULE is not None:
        return _EXTENSION_MODULE
    if not _CUDA_SRC.exists():
        raise FileNotFoundError(f"CUDA importance scorer source not found: {_CUDA_SRC}")
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    _EXTENSION_MODULE = load_cpp_extension(
        name="smol_importance_scorer_ext",
        sources=[str(_CUDA_SRC)],
        build_directory=str(_BUILD_DIR),
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=bool(verbose),
    )
    return _EXTENSION_MODULE


@torch.no_grad()
def score_view_importance_raw(
    viewpoint_camera: Any,
    means3d: torch.Tensor,
    colors: torch.Tensor,
    opacity: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    bg_color: torch.Tensor,
    scaling_modifier: float = 1.0,
    debug: bool = False,
) -> Dict[str, torch.Tensor]:
    """Run unmodified CUDA forward rasterization + exact pixel-level importance scoring for one view."""
    dev = means3d.device
    num_pts = int(means3d.shape[0])
    img_h = int(viewpoint_camera.image_height)
    img_w = int(viewpoint_camera.image_width)
    bg = bg_color.to(device=dev, dtype=torch.float32).contiguous()

    if num_pts == 0:
        z = torch.empty((0,), dtype=torch.float32, device=dev)
        return {
            "render": bg[:, None, None].expand(3, img_h, img_w).contiguous(),
            "radii": torch.empty((0,), dtype=torch.int32, device=dev),
            "w_sum": z,
            "w_sq_sum": z.clone(),
            "w_peak": z.clone(),
            "d_l1": z.clone(),
            "d_l2": z.clone(),
            "d_peak": z.clone(),
            "hole_l1": z.clone(),
            "hit_pixels": z.clone(),
        }

    settings = _make_raster_settings(
        viewpoint_camera=viewpoint_camera,
        bg_color=bg,
        scaling_modifier=float(scaling_modifier),
        debug=bool(debug),
    )
    empty_t = torch.empty((0,), dtype=torch.float32, device=dev)
    num_rendered, rendered_img, radii, geom_buf, bin_buf, img_buf = dgr_C.rasterize_gaussians(
        settings.bg,
        means3d.contiguous(),
        colors.contiguous(),
        opacity.contiguous(),
        scales.contiguous(),
        rotations.contiguous(),
        float(settings.scale_modifier),
        empty_t,  # cov3Ds_precomp
        settings.viewmatrix,
        settings.projmatrix,
        float(settings.tanfovx),
        float(settings.tanfovy),
        int(settings.image_height),
        int(settings.image_width),
        empty_t,  # sh
        int(settings.sh_degree),
        settings.campos,
        bool(settings.prefiltered),
        bool(settings.debug),
    )

    ext = get_importance_cuda_extension()
    (
        w_sum,
        w_sq_sum,
        w_peak,
        d_l1,
        d_l2,
        d_peak,
        hole_l1,
        hit_pixels,
    ) = ext.score_gaussians_from_buffers(
        settings.bg,
        colors.contiguous(),
        geom_buf,
        bin_buf,
        img_buf,
        int(img_h),
        int(img_w),
        int(num_pts),
        int(num_rendered),
    )

    return {
        "render": rendered_img,
        "radii": radii,
        "w_sum": w_sum,
        "w_sq_sum": w_sq_sum,
        "w_peak": w_peak,
        "d_l1": d_l1,
        "d_l2": d_l2,
        "d_peak": d_peak,
        "hole_l1": hole_l1,
        "hit_pixels": hit_pixels,
    }


@torch.no_grad()
def score_multiview_importance(
    model: SmolGaussianModel,
    cameras: Sequence[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    override_xyz: Optional[torch.Tensor] = None,
    override_feature: Optional[torch.Tensor] = None,
    override_scaling_controller: Optional[torch.Tensor] = None,
    override_rotation: Optional[torch.Tensor] = None,
    use_prefilter: bool = True,
) -> Dict[str, Any]:
    """Aggregate exact zero-variance per-Gaussian pixel importance across multiple views.

    All area-summed quantities are normalized by per-view pixel count (H_v * W_v) so they are
    strictly dimensionless and resolution-invariant. Preserves RNG state and module train/eval mode.
    """
    dev = model.device
    n_pts = int(model.num_gaussians)
    if n_pts == 0 or len(cameras) == 0:
        z = torch.zeros((n_pts,), dtype=torch.float32, device=dev)
        return {
            "num_views": len(cameras),
            "vis_views": torch.zeros((n_pts,), dtype=torch.int32, device=dev),
            "avg_opacity": z,
            "w_sum": z.clone(),
            "w_sum_px": z.clone(),
            "w_view_max": z.clone(),
            "w_view_rms": z.clone(),
            "w_sq_sum": z.clone(),
            "w_peak": z.clone(),
            "d_l1": z.clone(),
            "d_l2": z.clone(),
            "d_peak": z.clone(),
            "hole_l1": z.clone(),
            "hit_pixels": z.clone(),
            "train_mse": 0.0,
            "train_l1": 0.0,
            "train_psnr": 0.0,
        }

    # Preserve RNG & decoder train/eval state
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    was_train = model.attribute_decoder.training

    try:
        model.attribute_decoder.eval()
        # Precompute global octree_code once (shared across all views for this static snapshot)
        oct_code = None
        if model.pos_encoding_mode == "octree_code":
            oct_code = model.compute_octree_positional_code(validate_inputs=False)

        vis_views = torch.zeros((n_pts,), dtype=torch.int32, device=dev)
        opa_sum = torch.zeros((n_pts,), dtype=torch.float64, device=dev)
        w_sum_norm = torch.zeros((n_pts,), dtype=torch.float64, device=dev)
        w_sum_px = torch.zeros((n_pts,), dtype=torch.float64, device=dev)
        w_view_max = torch.zeros((n_pts,), dtype=torch.float32, device=dev)
        w_view_sq_sum = torch.zeros((n_pts,), dtype=torch.float64, device=dev)
        w_sq_sum_norm = torch.zeros((n_pts,), dtype=torch.float64, device=dev)
        w_peak = torch.zeros((n_pts,), dtype=torch.float32, device=dev)
        d_l1_norm = torch.zeros((n_pts,), dtype=torch.float64, device=dev)
        d_l2_norm = torch.zeros((n_pts,), dtype=torch.float64, device=dev)
        d_peak = torch.zeros((n_pts,), dtype=torch.float32, device=dev)
        hole_l1_norm = torch.zeros((n_pts,), dtype=torch.float64, device=dev)
        hit_pixels = torch.zeros((n_pts,), dtype=torch.float64, device=dev)

        total_sse = 0.0
        total_sae = 0.0
        total_elems = 0
        debug_flag = bool(getattr(pipe, "debug", False))

        for cam in cameras:
            vis_mask = None
            if use_prefilter:
                vis_mask = prefilter_abstract_gaussians(
                    viewpoint_camera=cam,
                    pc=model,
                    pipe=pipe,
                    bg_color=bg_color,
                    override_xyz=override_xyz,
                    override_scaling_controller=override_scaling_controller,
                )
            dec = decode_abstract_gaussians(
                viewpoint_camera=cam,
                pc=model,
                visible_mask=vis_mask,
                octree_code=oct_code,
                override_xyz=override_xyz,
                override_feature=override_feature,
                override_scaling_controller=override_scaling_controller,
                override_rotation=override_rotation,
            )
            if dec["num_rendered"] == 0:
                continue

            r2a = dec["rendered_to_abstract_idx"]
            out = score_view_importance_raw(
                viewpoint_camera=cam,
                means3d=dec["means3D"],
                colors=dec["colors"],
                opacity=dec["opacity"],
                scales=dec["scales"],
                rotations=dec["rotations"],
                bg_color=bg_color,
                debug=debug_flag,
            )
            inv_hw = 1.0 / float(max(1, int(cam.image_height) * int(cam.image_width)))

            vfilt = out["radii"] > 0
            vis_idx = r2a[vfilt]
            vis_views.index_add_(0, vis_idx, torch.ones_like(vis_idx, dtype=torch.int32))
            opa_sum.index_add_(0, vis_idx, dec["opacity"][vfilt, 0].double())

            wv = out["w_sum"].double() * inv_hw
            w_sum_norm.index_add_(0, r2a, wv)
            w_sum_px.index_add_(0, r2a, out["w_sum"].double())
            w_view_max[r2a] = torch.maximum(w_view_max[r2a], wv.float())
            w_view_sq_sum.index_add_(0, r2a, wv * wv)

            w_sq_sum_norm.index_add_(0, r2a, out["w_sq_sum"].double() * inv_hw)
            w_peak[r2a] = torch.maximum(w_peak[r2a], out["w_peak"])
            d_l1_norm.index_add_(0, r2a, out["d_l1"].double() * (inv_hw / 3.0))
            d_l2_norm.index_add_(0, r2a, out["d_l2"].double() * (inv_hw / 3.0))
            d_peak[r2a] = torch.maximum(d_peak[r2a], out["d_peak"])
            hole_l1_norm.index_add_(0, r2a, out["hole_l1"].double() * inv_hw)
            hit_pixels.index_add_(0, r2a, out["hit_pixels"].double())

            if hasattr(cam, "original_image") and cam.original_image is not None:
                gt = torch.clamp(cam.original_image.to(dev), 0.0, 1.0)
                diff = torch.clamp(out["render"], 0.0, 1.0) - gt
                total_sse += float((diff * diff).sum().item())
                total_sae += float(diff.abs().sum().item())
                total_elems += int(diff.numel())

        n_cams = float(len(cameras))
        avg_opa = (opa_sum / torch.clamp_min(vis_views.double(), 1.0)).float()
        train_mse = total_sse / max(1, total_elems)
        train_l1 = total_sae / max(1, total_elems)
        return {
            "num_views": len(cameras),
            "vis_views": vis_views,
            "avg_opacity": avg_opa,
            "w_sum": (w_sum_norm / n_cams).float(),
            "w_sum_px": w_sum_px.float(),
            "w_view_max": w_view_max,
            "w_view_rms": torch.sqrt(w_view_sq_sum / n_cams).float(),
            "w_sq_sum": (w_sq_sum_norm / n_cams).float(),
            "w_peak": w_peak,
            "d_l1": (d_l1_norm / n_cams).float(),
            "d_l2": (d_l2_norm / n_cams).float(),
            "d_peak": d_peak,
            "hole_l1": (hole_l1_norm / n_cams).float(),
            "hit_pixels": hit_pixels.float(),
            "train_mse": train_mse,
            "train_l1": train_l1,
            "train_psnr": (-10.0 * math.log10(max(train_mse, 1e-12))) if total_elems > 0 else 0.0,
        }
    finally:
        model.attribute_decoder.train(was_train)
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if cuda_states:
            torch.cuda.set_rng_state_all(cuda_states)
