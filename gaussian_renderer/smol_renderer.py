#
# Smol-GS Minimal 1-to-1 Renderer & Attribute Decoder (Step 2.4)
#
# Implements view-dependent attribute decoding and CUDA rasterization directly
# from independent Abstract Gaussians (Smol-GS v3 Sec. 3.3), without any
# Anchor-Offset generation, Octree positional encoding, or compression logic.
#

import math
from typing import Any, Dict, Optional, Tuple

import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from scene.smol_gaussian_model import SmolGaussianModel


def _make_raster_settings(
    viewpoint_camera: Any,
    bg_color: torch.Tensor,
    scaling_modifier: float = 1.0,
    debug: bool = False,
) -> GaussianRasterizationSettings:
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    return GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=debug,
    )


def compute_view_features(
    xyz: torch.Tensor,
    camera_center: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute viewing direction and distance following Smol-GS v3 Sec. 3.3 Eq. (2).

    Direction points from each splat center x toward the camera center x_c:
        d = (x_c - x) / sqrt(||x_c - x||^2 + eps^2)
    Using smooth sqrt(norm^2 + eps^2) prevents division-by-zero and preserves
    finite gradients even when x approaches x_c.
    """
    cam_pos = camera_center.to(device=xyz.device, dtype=xyz.dtype).unsqueeze(0)
    delta = cam_pos - xyz
    dist = torch.sqrt(torch.sum(delta * delta, dim=-1, keepdim=True) + eps * eps)
    view_dir = delta / dist
    return view_dir, dist


@torch.no_grad()
def prefilter_abstract_gaussians(
    viewpoint_camera: Any,
    pc: SmolGaussianModel,
    pipe: Any,
    bg_color: torch.Tensor,
    scaling_modifier: float = 1.0,
) -> torch.Tensor:
    """Optional conservative bounding-sphere frustum prefilter for Abstract Gaussians.

    Because rotation is view-dependent (predicted by mlp_rotation), using an
    anisotropic scaling_controller with a fixed unit quaternion is NOT rotation-
    invariant and could falsely cull visible rotated splats. We therefore bound
    each splat by an isotropic sphere of radius max_d(scaling_controller_d), which
    is strictly conservative for all R in SO(3) and all s* <= scaling_controller.
    """
    num_pts = pc.num_gaussians
    if num_pts == 0:
        return torch.zeros(0, dtype=torch.bool, device=pc.get_xyz.device)

    raster_settings = _make_raster_settings(
        viewpoint_camera=viewpoint_camera,
        bg_color=bg_color,
        scaling_modifier=scaling_modifier,
        debug=bool(getattr(pipe, "debug", False)),
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3d = pc.get_xyz.detach()
    s_max = pc.get_scaling_controller.detach().max(dim=-1, keepdim=True).values.expand(-1, 3).contiguous()
    unit_rot = torch.zeros((num_pts, 4), dtype=means3d.dtype, device=means3d.device)
    unit_rot[:, 0] = 1.0

    radii_pure = rasterizer.visible_filter(
        means3D=means3d,
        scales=s_max,
        rotations=unit_rot,
        cov3D_precomp=None,
    )
    return radii_pure > 0


def _validate_rasterizer_inputs(
    means3d: torch.Tensor,
    colors: torch.Tensor,
    opacity: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    scaling_controller_active: torch.Tensor,
) -> None:
    num_active = means3d.shape[0]
    expected_shapes = {
        "means3D": (means3d, (num_active, 3)),
        "colors": (colors, (num_active, 3)),
        "opacity": (opacity, (num_active, 1)),
        "scales": (scales, (num_active, 3)),
        "rotations": (rotations, (num_active, 4)),
    }
    for name, (tensor, shape) in expected_shapes.items():
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} shape mismatch: expected {shape}, got {tuple(tensor.shape)}.")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be on CUDA for GaussianRasterizer, got {tensor.device}.")
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {tensor.dtype}.")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains NaN or Inf values.")

    if num_active > 0:
        if not torch.all(scales > 0):
            raise ValueError("scales must be strictly positive.")
        if not torch.all(scales <= scaling_controller_active):
            raise ValueError("scales must not exceed scaling_controller.")
        if not torch.all((opacity >= 0.0) & (opacity <= 1.0)):
            raise ValueError("opacity must lie in [0, 1].")
        if not torch.all((colors >= 0.0) & (colors <= 1.0)):
            raise ValueError("colors must lie in [0, 1].")
        rot_norms = torch.linalg.norm(rotations, dim=-1)
        if not torch.allclose(rot_norms, torch.ones_like(rot_norms), atol=1e-4, rtol=1e-4):
            raise ValueError("rotations quaternions must be unit-normalized.")


def decode_abstract_gaussians(
    viewpoint_camera: Any,
    pc: SmolGaussianModel,
    visible_mask: Optional[torch.Tensor] = None,
    pos_encoding: Optional[torch.Tensor] = None,
    opacity_threshold: float = 0.0,
    validate_inputs: bool = True,
) -> Dict[str, Any]:
    """Decode each Abstract Gaussian into at most one renderable 3D Gaussian (Sec. 3.3)."""
    xyz_all = pc.get_xyz
    feat_all = pc.get_feature
    s_ctrl_all = pc.get_scaling_controller
    num_total = xyz_all.shape[0]

    all_indices = torch.arange(num_total, dtype=torch.long, device=xyz_all.device)
    if visible_mask is None:
        visible_mask_bool = torch.ones(num_total, dtype=torch.bool, device=xyz_all.device)
    else:
        visible_mask_bool = visible_mask.to(dtype=torch.bool, device=xyz_all.device)
        if tuple(visible_mask_bool.shape) != (num_total,):
            raise ValueError(
                f"visible_mask shape mismatch: expected ({num_total},), got {tuple(visible_mask_bool.shape)}."
            )

    visible_indices = all_indices[visible_mask_bool]
    xyz_vis = xyz_all[visible_mask_bool]
    feat_vis = feat_all[visible_mask_bool]
    s_ctrl_vis = s_ctrl_all[visible_mask_bool]
    num_vis = xyz_vis.shape[0]

    if num_vis == 0:
        empty_idx = torch.empty(0, dtype=torch.long, device=xyz_all.device)
        return {
            "means3D": xyz_vis,
            "colors": torch.empty((0, 3), dtype=xyz_all.dtype, device=xyz_all.device),
            "opacity": torch.empty((0, 1), dtype=xyz_all.dtype, device=xyz_all.device),
            "scales": torch.empty((0, 3), dtype=xyz_all.dtype, device=xyz_all.device),
            "rotations": torch.empty((0, 4), dtype=xyz_all.dtype, device=xyz_all.device),
            "raw_opacity": torch.empty((0, 1), dtype=xyz_all.dtype, device=xyz_all.device),
            "rendered_to_abstract_idx": empty_idx,
            "active_mask": torch.zeros(num_total, dtype=torch.bool, device=xyz_all.device),
            "visible_mask": visible_mask_bool,
            "num_abstract": num_total,
            "num_visible_prefilter": 0,
            "num_rendered": 0,
        }

    view_dir, view_dist = compute_view_features(xyz_vis, viewpoint_camera.camera_center)
    if pc.pos_enc_dim == 0:
        if pos_encoding is not None:
            raise ValueError("pos_encoding provided while pc.pos_enc_dim == 0 (Octree PE disabled).")
        f_aug = torch.cat([feat_vis, view_dir, view_dist], dim=-1)
    else:
        if pos_encoding is None or tuple(pos_encoding.shape) != (num_vis, pc.pos_enc_dim):
            raise ValueError(
                f"Expected pos_encoding of shape ({num_vis}, {pc.pos_enc_dim}), "
                f"got {None if pos_encoding is None else tuple(pos_encoding.shape)}."
            )
        f_aug = torch.cat([feat_vis, view_dir, view_dist, pos_encoding], dim=-1)

    # Eq. (3): o = |MLP_o(f*)|
    raw_opacity = pc.get_opacity_mlp(f_aug)
    opacity_all = torch.abs(raw_opacity)
    opacity_mask = opacity_all[:, 0] > opacity_threshold

    rendered_to_abstract_idx = visible_indices[opacity_mask]
    active_mask = torch.zeros(num_total, dtype=torch.bool, device=xyz_all.device)
    active_mask[rendered_to_abstract_idx] = True

    means3d = xyz_vis[opacity_mask]
    opacity = opacity_all[opacity_mask]
    f_active = f_aug[opacity_mask]
    s_ctrl_active = s_ctrl_vis[opacity_mask]

    if means3d.shape[0] == 0:
        colors = torch.empty((0, 3), dtype=xyz_all.dtype, device=xyz_all.device)
        rotations = torch.empty((0, 4), dtype=xyz_all.dtype, device=xyz_all.device)
        scales = torch.empty((0, 3), dtype=xyz_all.dtype, device=xyz_all.device)
    else:
        # Eq. (3): c = MLP_c(f*), r = normalize(MLP_r(f*)), s* = s * sigmoid(MLP_s(f*))
        colors = pc.get_color_mlp(f_active)
        raw_rot = pc.get_rotation_mlp(f_active)
        rotations = pc.rotation_activation(raw_rot, dim=-1, eps=1e-8)
        raw_scale_mod = pc.get_scaling_mlp(f_active)
        scales = s_ctrl_active * torch.sigmoid(raw_scale_mod)

    if validate_inputs:
        _validate_rasterizer_inputs(
            means3d=means3d,
            colors=colors,
            opacity=opacity,
            scales=scales,
            rotations=rotations,
            scaling_controller_active=s_ctrl_active,
        )

    return {
        "means3D": means3d,
        "colors": colors,
        "opacity": opacity,
        "scales": scales,
        "rotations": rotations,
        "raw_opacity": raw_opacity,
        "rendered_to_abstract_idx": rendered_to_abstract_idx,
        "active_mask": active_mask,
        "visible_mask": visible_mask_bool,
        "num_abstract": num_total,
        "num_visible_prefilter": num_vis,
        "num_rendered": int(means3d.shape[0]),
    }


def render_smol(
    viewpoint_camera: Any,
    pc: SmolGaussianModel,
    pipe: Any,
    bg_color: torch.Tensor,
    scaling_modifier: float = 1.0,
    visible_mask: Optional[torch.Tensor] = None,
    use_prefilter: bool = False,
    pos_encoding: Optional[torch.Tensor] = None,
    opacity_threshold: float = 0.0,
    retain_grad: bool = False,
    validate_inputs: bool = True,
) -> Dict[str, Any]:
    """Render an independent Abstract Gaussian scene using the unmodified CUDA GaussianRasterizer."""
    if visible_mask is None and use_prefilter:
        visible_mask = prefilter_abstract_gaussians(
            viewpoint_camera=viewpoint_camera,
            pc=pc,
            pipe=pipe,
            bg_color=bg_color,
            scaling_modifier=scaling_modifier,
        )

    decoded = decode_abstract_gaussians(
        viewpoint_camera=viewpoint_camera,
        pc=pc,
        visible_mask=visible_mask,
        pos_encoding=pos_encoding,
        opacity_threshold=opacity_threshold,
        validate_inputs=validate_inputs,
    )

    means3d = decoded["means3D"]
    colors = decoded["colors"]
    opacity = decoded["opacity"]
    scales = decoded["scales"]
    rotations = decoded["rotations"]
    rendered_to_abstract_idx = decoded["rendered_to_abstract_idx"]

    img_h = int(viewpoint_camera.image_height)
    img_w = int(viewpoint_camera.image_width)

    if decoded["num_rendered"] == 0:
        rendered_image = bg_color.to(device=means3d.device, dtype=means3d.dtype)[:, None, None].expand(
            3, img_h, img_w
        ).contiguous()
        empty_pts = torch.empty((0, 3), dtype=means3d.dtype, device=means3d.device)
        empty_radii = torch.empty((0,), dtype=torch.int32, device=means3d.device)
        empty_bool = torch.empty((0,), dtype=torch.bool, device=means3d.device)
        empty_idx = torch.empty((0,), dtype=torch.long, device=means3d.device)
        return {
            "render": rendered_image,
            "viewspace_points": empty_pts,
            "visibility_filter": empty_bool,
            "radii": empty_radii,
            "means3D": means3d,
            "colors": colors,
            "opacity": opacity,
            "scales": scales,
            "rotations": rotations,
            "rendered_to_abstract_idx": rendered_to_abstract_idx,
            "visible_abstract_idx": empty_idx,
            "active_mask": decoded["active_mask"],
            "num_abstract": decoded["num_abstract"],
            "num_visible_prefilter": decoded["num_visible_prefilter"],
            "num_rendered": 0,
            "time_sub": 0.0,
        }

    screenspace_points = torch.zeros_like(
        means3d, dtype=means3d.dtype, requires_grad=True, device=means3d.device
    ) + 0
    if retain_grad:
        screenspace_points.retain_grad()

    raster_settings = _make_raster_settings(
        viewpoint_camera=viewpoint_camera,
        bg_color=bg_color,
        scaling_modifier=scaling_modifier,
        debug=bool(getattr(pipe, "debug", False)),
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    rendered_image, radii = rasterizer(
        means3D=means3d,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=colors,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
    )

    visibility_filter = radii > 0
    visible_abstract_idx = rendered_to_abstract_idx[visibility_filter]

    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": visibility_filter,
        "radii": radii,
        "means3D": means3d,
        "colors": colors,
        "opacity": opacity,
        "scales": scales,
        "rotations": rotations,
        "rendered_to_abstract_idx": rendered_to_abstract_idx,
        "visible_abstract_idx": visible_abstract_idx,
        "active_mask": decoded["active_mask"],
        "num_abstract": decoded["num_abstract"],
        "num_visible_prefilter": decoded["num_visible_prefilter"],
        "num_rendered": decoded["num_rendered"],
        "time_sub": 0.0,
    }
