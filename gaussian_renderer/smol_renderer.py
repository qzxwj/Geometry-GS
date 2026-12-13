#
# Smol-GS Formal 1-to-1 Renderer & Attribute Decoder Integration (Step 3.4)
#
# Connects SmolAttributeDecoder (Step 3.3) to CUDA GaussianRasterizer directly
# from independent Abstract Gaussians (Smol-GS v3 Sec. 3.3):
#   Independent Abstract Gaussian -> Visibility Selection -> Viewing Information
#   -> Augmented Feature -> Attribute MLPs -> Post-processing -> CUDA Rasterizer.
#
# Key design choices enforced in Step 3.4:
#   1. No duplicate MLP definitions or duplicate attribute equations in renderer.
#   2. No HAC++ negative-opacity or Offset-level culling; all M visible Gaussians
#      are decoded 1-to-1 and rasterized (alpha < 1/255 handled inside CUDA).
#   3. Conservative bounding-sphere prefilter is opt-in (default False) so the
#      exact full-scene reference path is always available without risking false culls.
#

import math
from typing import Any, Dict, Optional, Tuple

import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

from scene.smol_attribute_decoder import (
    compute_viewing_information,
    normalize_quaternions_safe,
)
from scene.smol_gaussian_model import (
    SmolGaussianModel,
    normalize_pos_encoding_mode,
    public_pos_encoding_name,
)

# Compatibility alias for existing callers/tests importing compute_view_features
compute_view_features = compute_viewing_information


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


def _resolve_override_tensor(
    override: Optional[torch.Tensor],
    default: torch.Tensor,
    name: str,
    expected_shape: tuple,
) -> torch.Tensor:
    if override is None:
        return default
    if tuple(override.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}, got {tuple(override.shape)}."
        )
    if override.device != default.device:
        raise ValueError(
            f"{name} device ({override.device}) must match model device ({default.device})."
        )
    return override


@torch.no_grad()
def prefilter_abstract_gaussians(
    viewpoint_camera: Any,
    pc: SmolGaussianModel,
    pipe: Any,
    bg_color: torch.Tensor,
    scaling_modifier: float = 1.0,
    override_xyz: Optional[torch.Tensor] = None,
    override_scaling_controller: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Optional conservative bounding-sphere frustum prefilter for Abstract Gaussians.

    Because rotation and scaling modulation are view-dependent (predicted by
    mlp_rotation and mlp_scaling), using an anisotropic scaling_controller with a
    fixed unit quaternion is NOT rotation-invariant and could falsely cull visible
    rotated splats. We therefore bound each splat by an isotropic sphere of radius
    max_d(scaling_controller_d), which is strictly conservative for all R in SO(3)
    and all s* <= scaling_controller.
    """
    num_pts = pc.num_gaussians
    base_xyz = pc.get_xyz
    xyz_src = _resolve_override_tensor(override_xyz, base_xyz, "override_xyz", (num_pts, 3))
    s_ctrl_src = _resolve_override_tensor(
        override_scaling_controller,
        pc.get_scaling_controller,
        "override_scaling_controller",
        (num_pts, 3),
    )
    if num_pts == 0:
        return torch.zeros(0, dtype=torch.bool, device=xyz_src.device)

    raster_settings = _make_raster_settings(
        viewpoint_camera=viewpoint_camera,
        bg_color=bg_color,
        scaling_modifier=scaling_modifier,
        debug=bool(getattr(pipe, "debug", False)),
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3d = xyz_src.detach()
    s_max = s_ctrl_src.detach().max(dim=-1, keepdim=True).values.expand(-1, 3).contiguous()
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
        if not torch.all(scales >= 0.0):
            raise ValueError("scales must be non-negative.")
        if not torch.all(scales <= scaling_controller_active):
            raise ValueError("scales must not exceed scaling_controller.")
        if not torch.all((opacity >= 0.0) & (opacity <= 1.0)):
            raise ValueError("opacity must lie in [0, 1].")
        if not torch.all((colors >= 0.0) & (colors <= 1.0)):
            raise ValueError("colors must lie in [0, 1].")
        rot_norms = torch.linalg.norm(rotations, dim=-1)
        if not torch.allclose(rot_norms, torch.ones_like(rot_norms), atol=1e-4, rtol=1e-4):
            raise ValueError("rotations quaternions must be unit-normalized.")


def _slice_optional_per_gaussian_tensor(
    tensor: Optional[torch.Tensor],
    name: str,
    expected_cols: int,
    num_total: int,
    num_vis: int,
    visible_mask_bool: torch.Tensor,
) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    if tensor.ndim != 2 or tensor.shape[1] != expected_cols:
        raise ValueError(
            f"{name} must have shape [N, {expected_cols}] or [M, {expected_cols}], "
            f"got {tuple(tensor.shape)}."
        )
    if tensor.shape[0] == num_total:
        return tensor[visible_mask_bool]
    if tensor.shape[0] == num_vis:
        return tensor
    raise ValueError(
        f"{name} batch size ({tensor.shape[0]}) must match either total Gaussians "
        f"({num_total}) or visible Gaussians ({num_vis})."
    )


def decode_abstract_gaussians(
    viewpoint_camera: Any,
    pc: SmolGaussianModel,
    visible_mask: Optional[torch.Tensor] = None,
    pos_encoding_mode: Optional[str] = None,
    positional_encoding: Optional[str] = None,
    octree_code: Optional[torch.Tensor] = None,
    octree_embedding: Optional[torch.Tensor] = None,
    override_xyz: Optional[torch.Tensor] = None,
    override_feature: Optional[torch.Tensor] = None,
    override_scaling_controller: Optional[torch.Tensor] = None,
    override_rotation: Optional[torch.Tensor] = None,
    validate_inputs: bool = False,
    validate_binary_code: bool = False,
    return_debug: bool = False,
    return_octree_code: bool = False,
) -> Dict[str, Any]:
    """Decode each visible Abstract Gaussian 1-to-1 via SmolAttributeDecoder."""
    base_xyz = pc.get_xyz
    num_total = base_xyz.shape[0]
    xyz_all = _resolve_override_tensor(override_xyz, base_xyz, "override_xyz", (num_total, 3))
    feat_all = _resolve_override_tensor(
        override_feature, pc.get_feature, "override_feature", (num_total, pc.feat_dim)
    )
    s_ctrl_all = _resolve_override_tensor(
        override_scaling_controller,
        pc.get_scaling_controller,
        "override_scaling_controller",
        (num_total, 3),
    )
    rot_all: Optional[torch.Tensor] = None
    if pc.use_explicit_rotation:
        base_rot = pc.get_rotation_raw
        if base_rot is None:
            raise RuntimeError("pc._explicit_rotation is None while pc.use_explicit_rotation=True.")
        rot_all = _resolve_override_tensor(
            override_rotation,
            base_rot,
            "override_rotation",
            (num_total, pc.explicit_rotation_dim),
        )
    elif override_rotation is not None:
        rot_all = _resolve_override_tensor(
            override_rotation,
            xyz_all.new_empty((num_total, 4)),
            "override_rotation",
            (num_total, 4),
        )
    raw_mode = pc.pos_encoding_mode if positional_encoding is None and pos_encoding_mode is None else (
        positional_encoding if positional_encoding is not None else pos_encoding_mode
    )
    mode = normalize_pos_encoding_mode(raw_mode)

    all_indices = torch.arange(num_total, dtype=torch.long, device=xyz_all.device)
    if visible_mask is None:
        visible_mask_bool = torch.ones(num_total, dtype=torch.bool, device=xyz_all.device)
    else:
        visible_mask_bool = visible_mask.to(dtype=torch.bool, device=xyz_all.device)
        if tuple(visible_mask_bool.shape) != (num_total,):
            raise ValueError(
                f"visible_mask shape mismatch: expected ({num_total},), got {tuple(visible_mask_bool.shape)}."
            )

    if mode == "octree_code" and octree_code is None:
        # Compute fresh global [N, 3R] Morton codes over ALL N Gaussians before visible_mask slicing
        # so every camera sees the exact same global AABB & positional encoding per Gaussian.
        octree_code = pc.compute_octree_positional_code(validate_inputs=validate_inputs)

    visible_indices = all_indices[visible_mask_bool]
    xyz_vis = xyz_all[visible_mask_bool]
    feat_vis = feat_all[visible_mask_bool]
    s_ctrl_vis = s_ctrl_all[visible_mask_bool]
    rot_vis = rot_all[visible_mask_bool] if rot_all is not None else None
    num_vis = int(xyz_vis.shape[0])

    octree_code_vis = _slice_optional_per_gaussian_tensor(
        octree_code,
        name="octree_code",
        expected_cols=pc.octree_code_dim,
        num_total=num_total,
        num_vis=num_vis,
        visible_mask_bool=visible_mask_bool,
    )
    octree_emb_vis = _slice_optional_per_gaussian_tensor(
        octree_embedding,
        name="octree_embedding",
        expected_cols=pc.octree_embedding_dim,
        num_total=num_total,
        num_vis=num_vis,
        visible_mask_bool=visible_mask_bool,
    )

    decoded = pc.attribute_decoder.decode_attributes(
        xyz=xyz_vis,
        abstract_feature=feat_vis,
        scaling_controller=s_ctrl_vis,
        camera_center=viewpoint_camera.camera_center,
        pos_encoding_mode=mode,
        octree_code=octree_code_vis,
        octree_embedding=octree_emb_vis,
        scaling_controller_is_log=False,
        validate_scaling_controller=validate_inputs,
        validate_binary_code=validate_binary_code,
        return_debug=return_debug,
        explicit_rotation=rot_vis,
    )

    colors = decoded["color"]
    opacity = decoded["opacity"]
    scales = decoded["scaling"]
    rotations = decoded["rotation"]

    if validate_inputs:
        _validate_rasterizer_inputs(
            means3d=xyz_vis,
            colors=colors,
            opacity=opacity,
            scales=scales,
            rotations=rotations,
            scaling_controller_active=s_ctrl_vis,
        )

    used_mlp_oct = (mode == "octree_code")
    result: Dict[str, Any] = {
        "means3D": xyz_vis,
        "colors": colors,
        "opacity": opacity,
        "scales": scales,
        "rotations": rotations,
        "rendered_to_abstract_idx": visible_indices,
        "active_mask": visible_mask_bool,
        "visible_mask": visible_mask_bool,
        "num_abstract": num_total,
        "num_visible_prefilter": num_vis,
        "num_rendered": num_vis,
        "pos_encoding_mode": mode,
        "positional_encoding": public_pos_encoding_name(mode),
        "used_mlp_oct": used_mlp_oct,
    }
    if return_debug:
        result["debug"] = decoded["debug"]
    if return_octree_code:
        result["octree_code"] = octree_code.detach() if octree_code is not None else None
    return result


def render_smol(
    viewpoint_camera: Any,
    pc: SmolGaussianModel,
    pipe: Any,
    bg_color: torch.Tensor,
    scaling_modifier: float = 1.0,
    visible_mask: Optional[torch.Tensor] = None,
    use_prefilter: bool = False,
    pos_encoding_mode: Optional[str] = None,
    positional_encoding: Optional[str] = None,
    octree_code: Optional[torch.Tensor] = None,
    octree_embedding: Optional[torch.Tensor] = None,
    override_xyz: Optional[torch.Tensor] = None,
    override_feature: Optional[torch.Tensor] = None,
    override_scaling_controller: Optional[torch.Tensor] = None,
    override_rotation: Optional[torch.Tensor] = None,
    retain_grad: bool = False,
    validate_inputs: bool = False,
    validate_binary_code: bool = False,
    return_debug: bool = False,
    return_octree_code: bool = False,
) -> Dict[str, Any]:
    """Render an independent Abstract Gaussian scene using the unmodified CUDA GaussianRasterizer."""
    if visible_mask is None and use_prefilter:
        visible_mask = prefilter_abstract_gaussians(
            viewpoint_camera=viewpoint_camera,
            pc=pc,
            pipe=pipe,
            bg_color=bg_color,
            scaling_modifier=scaling_modifier,
            override_xyz=override_xyz,
            override_scaling_controller=override_scaling_controller,
        )

    decoded = decode_abstract_gaussians(
        viewpoint_camera=viewpoint_camera,
        pc=pc,
        visible_mask=visible_mask,
        pos_encoding_mode=pos_encoding_mode,
        positional_encoding=positional_encoding,
        octree_code=octree_code,
        octree_embedding=octree_embedding,
        override_xyz=override_xyz,
        override_feature=override_feature,
        override_scaling_controller=override_scaling_controller,
        override_rotation=override_rotation,
        validate_inputs=validate_inputs,
        validate_binary_code=validate_binary_code,
        return_debug=return_debug,
        return_octree_code=return_octree_code,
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
        result: Dict[str, Any] = {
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
            "visible_mask": decoded["visible_mask"],
            "num_abstract": decoded["num_abstract"],
            "num_visible_prefilter": decoded["num_visible_prefilter"],
            "num_rendered": 0,
            "pos_encoding_mode": decoded["pos_encoding_mode"],
            "positional_encoding": decoded["positional_encoding"],
            "used_mlp_oct": decoded["used_mlp_oct"],
            "time_sub": 0.0,
        }
        if return_debug:
            result["debug"] = decoded["debug"]
        if return_octree_code:
            result["octree_code"] = decoded.get("octree_code", None)
        return result

    need_screenspace_grad = bool(torch.is_grad_enabled() or retain_grad)
    screenspace_points = torch.zeros_like(
        means3d, dtype=means3d.dtype, requires_grad=need_screenspace_grad, device=means3d.device
    )
    if retain_grad and screenspace_points.requires_grad:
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

    result = {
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
        "visible_mask": decoded["visible_mask"],
        "num_abstract": decoded["num_abstract"],
        "num_visible_prefilter": decoded["num_visible_prefilter"],
        "num_rendered": decoded["num_rendered"],
        "pos_encoding_mode": decoded["pos_encoding_mode"],
        "positional_encoding": decoded["positional_encoding"],
        "used_mlp_oct": decoded["used_mlp_oct"],
        "time_sub": 0.0,
    }
    if return_debug:
        result["debug"] = decoded["debug"]
    if return_octree_code:
        result["octree_code"] = decoded.get("octree_code", None)
    return result


@torch.no_grad()
def render_smol_explicit(
    viewpoint_camera: Any,
    xyz: torch.Tensor,
    abstract_feature: torch.Tensor,
    scaling_controller: torch.Tensor,
    attribute_decoder: Any,
    pipe: Any,
    bg_color: torch.Tensor,
    positional_encoding: str = "octree",
    octree_code: Optional[torch.Tensor] = None,
    scaling_modifier: float = 1.0,
    validate_inputs: bool = False,
    explicit_rotation: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Read-only evaluation helper rendering explicit per-Gaussian tensors without mutating a model."""
    mode = normalize_pos_encoding_mode(positional_encoding)
    num_pts = int(xyz.shape[0])
    img_h = int(viewpoint_camera.image_height)
    img_w = int(viewpoint_camera.image_width)

    if num_pts == 0:
        rendered_image = bg_color.to(device=xyz.device, dtype=xyz.dtype)[:, None, None].expand(
            3, img_h, img_w
        ).contiguous()
        return {
            "render": rendered_image,
            "radii": torch.empty((0,), dtype=torch.int32, device=xyz.device),
            "num_rendered": 0,
            "positional_encoding": public_pos_encoding_name(mode),
        }

    decoded = attribute_decoder.decode_attributes(
        xyz=xyz,
        abstract_feature=abstract_feature,
        scaling_controller=scaling_controller,
        camera_center=viewpoint_camera.camera_center,
        pos_encoding_mode=mode,
        octree_code=octree_code if mode == "octree_code" else None,
        scaling_controller_is_log=False,
        validate_scaling_controller=validate_inputs,
        validate_binary_code=validate_inputs,
        explicit_rotation=explicit_rotation,
    )
    if validate_inputs:
        _validate_rasterizer_inputs(
            means3d=xyz,
            colors=decoded["color"],
            opacity=decoded["opacity"],
            scales=decoded["scaling"],
            rotations=decoded["rotation"],
            scaling_controller_active=scaling_controller,
        )

    screenspace_points = torch.zeros_like(xyz, dtype=xyz.dtype, device=xyz.device)
    raster_settings = _make_raster_settings(
        viewpoint_camera=viewpoint_camera,
        bg_color=bg_color,
        scaling_modifier=scaling_modifier,
        debug=bool(getattr(pipe, "debug", False)),
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    rendered_image, radii = rasterizer(
        means3D=xyz,
        means2D=screenspace_points,
        shs=None,
        colors_precomp=decoded["color"],
        opacities=decoded["opacity"],
        scales=decoded["scaling"],
        rotations=decoded["rotation"],
        cov3D_precomp=None,
    )
    return {
        "render": rendered_image,
        "radii": radii,
        "visibility_filter": radii > 0,
        "num_rendered": num_pts,
        "positional_encoding": public_pos_encoding_name(mode),
    }


@torch.no_grad()
def render_geometry_snapshot(
    viewpoint_camera: Any,
    snapshot: Any,
    attribute_decoder: Any,
    pipe: Any,
    bg_color: torch.Tensor,
    positional_encoding: str = "octree",
    scaling_modifier: float = 1.0,
    validate_inputs: bool = False,
) -> Dict[str, Any]:
    """Render a non-destructive SmolGeometrySnapshot using a shared attribute decoder."""
    return render_smol_explicit(
        viewpoint_camera=viewpoint_camera,
        xyz=snapshot.quantized_xyz,
        abstract_feature=snapshot.abstract_feature,
        scaling_controller=snapshot.scaling_controller,
        attribute_decoder=attribute_decoder,
        pipe=pipe,
        bg_color=bg_color,
        positional_encoding=positional_encoding,
        octree_code=snapshot.octree_code,
        scaling_modifier=scaling_modifier,
        validate_inputs=validate_inputs,
    )
