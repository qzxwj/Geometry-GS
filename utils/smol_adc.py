"""Smol-GS Adaptive Density Control (Step 5.5: Gradient-based Densification)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.utils.checkpoint as cp

from scene.smol_attribute_decoder import (
    build_augmented_feature,
    compute_viewing_information,
    normalize_quaternions_safe,
)
from scene.smol_gaussian_model import SmolGaussianModel, normalize_pos_encoding_mode
from utils.loss_utils import l1_loss, ssim


@dataclass
class SmolDensificationConfig:
    """Configuration for 3DGS-style clone+split gradient-based densification."""

    gradient_threshold: float = 2e-4
    min_grad_observations: int = 1
    max_new_gaussians_per_step: Optional[int] = None
    max_sampling_scale: Optional[float] = None
    percent_dense: float = 0.01
    scene_extent: Optional[float] = None
    split_num_children: int = 2
    split_scale_factor: float = 1.6

    def __post_init__(self) -> None:
        if self.gradient_threshold < 0.0:
            raise ValueError(
                f"gradient_threshold must be non-negative, got {self.gradient_threshold}"
            )
        if self.min_grad_observations < 1:
            raise ValueError(
                f"min_grad_observations must be >= 1, got {self.min_grad_observations}"
            )
        if self.max_new_gaussians_per_step is not None and self.max_new_gaussians_per_step < 1:
            raise ValueError(
                "max_new_gaussians_per_step must be >= 1 when set, "
                f"got {self.max_new_gaussians_per_step}"
            )
        if self.max_sampling_scale is not None and (
            not math.isfinite(float(self.max_sampling_scale)) or float(self.max_sampling_scale) <= 0.0
        ):
            raise ValueError(
                f"max_sampling_scale must be finite and > 0 when set, got {self.max_sampling_scale}"
            )
        if not math.isfinite(float(self.percent_dense)) or float(self.percent_dense) <= 0.0:
            raise ValueError(f"percent_dense must be finite and > 0, got {self.percent_dense}")
        if self.scene_extent is not None and (
            not math.isfinite(float(self.scene_extent)) or float(self.scene_extent) <= 0.0
        ):
            raise ValueError(f"scene_extent must be finite and > 0, got {self.scene_extent}")
        if int(self.split_num_children) < 2:
            raise ValueError(f"split_num_children must be >= 2, got {self.split_num_children}")
        if not math.isfinite(float(self.split_scale_factor)) or float(self.split_scale_factor) <= 1.0:
            raise ValueError(
                f"split_scale_factor must be finite and > 1.0, got {self.split_scale_factor}"
            )


def quaternion_to_rotation_matrix(
    rotations: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Convert `[..., 4]` quaternions `(w, x, y, z)` to `[..., 3, 3]` rotation matrices.

    Matches `utils.general_utils.build_rotation` and `diff-gaussian-rasterization`
    `computeCov3D` convention while remaining device-agnostic (CPU and CUDA).
    """
    if rotations.shape[-1] != 4:
        raise ValueError(
            f"Expected rotations with last dim 4, got shape {tuple(rotations.shape)}"
        )
    if rotations.numel() == 0:
        return torch.empty(
            (*rotations.shape[:-1], 3, 3),
            device=rotations.device,
            dtype=rotations.dtype,
        )

    q = normalize_quaternions_safe(rotations, eps=eps)
    r = q[..., 0]
    x = q[..., 1]
    y = q[..., 2]
    z = q[..., 3]

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    rx = r * x
    ry = r * y
    rz = r * z

    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - rz), 2.0 * (xz + ry)), dim=-1)
    row1 = torch.stack((2.0 * (xy + rz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - rx)), dim=-1)
    row2 = torch.stack((2.0 * (xz - ry), 2.0 * (yz + rx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


@torch.no_grad()
def sample_new_centers_from_covariance(
    xyz_parent: torch.Tensor,
    predicted_scale: torch.Tensor,
    predicted_rotation: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample new Gaussian centers from parent covariance `N(mu, R diag(s^2) R^T)`.

    Implements Eq. (4) of Smol-GS v3:
        epsilon ~ N(0, I)
        offset_local = predicted_scale * epsilon
        offset_world = R @ offset_local
        xyz_new = xyz_parent + offset_world
    """
    if xyz_parent.ndim != 2 or xyz_parent.shape[1] != 3:
        raise ValueError(f"Expected xyz_parent [K, 3], got {tuple(xyz_parent.shape)}")
    if predicted_scale.shape != xyz_parent.shape:
        raise ValueError(
            "predicted_scale must match xyz_parent shape "
            f"{tuple(xyz_parent.shape)}, got {tuple(predicted_scale.shape)}"
        )
    if predicted_rotation.shape != (xyz_parent.shape[0], 4):
        raise ValueError(
            "predicted_rotation must have shape "
            f"{(xyz_parent.shape[0], 4)}, got {tuple(predicted_rotation.shape)}"
        )

    k = xyz_parent.shape[0]
    if k == 0:
        empty = torch.empty((0, 3), device=xyz_parent.device, dtype=xyz_parent.dtype)
        return empty, empty.clone()

    if not torch.isfinite(xyz_parent).all():
        raise ValueError("xyz_parent contains non-finite values.")
    if not torch.isfinite(predicted_scale).all() or (predicted_scale <= 0.0).any():
        finite = torch.isfinite(predicted_scale)
        finite_vals = predicted_scale[finite]
        scale_min = float(finite_vals.min().item()) if finite_vals.numel() else float("nan")
        scale_max = float(finite_vals.max().item()) if finite_vals.numel() else float("nan")
        raise ValueError(
            "predicted_scale must be finite and strictly positive. "
            f"min={scale_min} max={scale_max} "
            f"nonfinite={int((~finite).sum().item())} "
            f"nonpositive={int((finite & (predicted_scale <= 0)).sum().item())} K={k}."
        )
    if not torch.isfinite(predicted_rotation).all():
        raise ValueError("predicted_rotation contains non-finite values.")

    rot_mats = quaternion_to_rotation_matrix(predicted_rotation)
    epsilon = torch.randn(
        xyz_parent.shape,
        device=xyz_parent.device,
        dtype=xyz_parent.dtype,
        generator=generator,
    )
    offset_local = predicted_scale * epsilon
    offset_world = torch.bmm(rot_mats, offset_local.unsqueeze(-1)).squeeze(-1)
    xyz_new = (xyz_parent + offset_world).detach()

    if not torch.isfinite(xyz_new).all():
        raise RuntimeError("Sampled xyz_new contains non-finite values.")

    return xyz_new, offset_world.detach()


def _require_finite_gaussian_params(model: SmolGaussianModel) -> None:
    for attr_name in model.active_param_attr_map.values():
        tensor = getattr(model, attr_name)
        if tensor is not None and tensor.numel() > 0 and not bool(torch.isfinite(tensor).all().item()):
            raise RuntimeError(f"{attr_name} contains non-finite values before densification.")


def _drop_unsampleable_parents(
    parent_attrs: Dict[str, Any],
    parent_gaussian_ids: torch.Tensor,
    selected_indices: torch.Tensor,
) -> Tuple[Optional[Dict[str, Any]], torch.Tensor, torch.Tensor, int]:
    """Drop parents whose decoded scale cannot be sampled, without aborting the run.

    `sample_new_centers_from_covariance` still rejects invalid tensors. This filter
    removes only the bad rows so one underflowed or overflowed parent does not stop
    a long Stage 1-3 run. The parent parameters themselves are left unchanged.
    """
    scale = parent_attrs["predicted_scale"]
    rotation = parent_attrs["predicted_rotation"]
    xyz = parent_attrs["xyz_parent"]
    valid = (
        torch.isfinite(xyz).all(dim=-1)
        & torch.isfinite(scale).all(dim=-1)
        & (scale > 0).all(dim=-1)
        & torch.isfinite(rotation).all(dim=-1)
    )
    n_drop = int((~valid).sum().item())
    if n_drop == 0:
        return parent_attrs, parent_gaussian_ids, selected_indices, 0
    warnings.warn(
        f"Skipping {n_drop} densification parents with non-finite or non-positive decoded scale.",
        RuntimeWarning,
        stacklevel=3,
    )
    if int(valid.sum().item()) == 0:
        empty_ids = parent_gaussian_ids[:0]
        empty_idx = selected_indices[:0]
        return None, empty_ids, empty_idx, n_drop
    n_rows = valid.shape[0]
    sliced: Dict[str, Any] = {}
    for key, value in parent_attrs.items():
        if torch.is_tensor(value) and value.ndim >= 1 and value.shape[0] == n_rows:
            sliced[key] = value[valid]
        else:
            sliced[key] = value
    return sliced, parent_gaussian_ids[valid], selected_indices[valid], n_drop


@torch.no_grad()
def select_densification_parents(
    model: SmolGaussianModel,
    gradient_threshold: float = 2e-4,
    min_grad_observations: int = 1,
    exclude_mask: Optional[torch.Tensor] = None,
    max_new_gaussians: Optional[int] = None,
) -> Dict[str, Any]:
    """Select parent Gaussians satisfying gradient score > threshold and min observations."""
    if gradient_threshold < 0.0:
        raise ValueError(f"gradient_threshold must be >= 0, got {gradient_threshold}")
    if min_grad_observations < 1:
        raise ValueError(f"min_grad_observations must be >= 1, got {min_grad_observations}")
    if max_new_gaussians is not None and max_new_gaussians < 1:
        raise ValueError(f"max_new_gaussians must be >= 1, got {max_new_gaussians}")

    grad_info = model.compute_gradient_scores(min_grad_observations=min_grad_observations)
    gradient_score = grad_info["gradient_score"]
    valid_mask = grad_info["valid_mask"]
    unobserved_mask = grad_info["unobserved_mask"]
    grad_count = grad_info["grad_count"]

    candidate_mask = valid_mask & (gradient_score > float(gradient_threshold))
    if exclude_mask is not None:
        if exclude_mask.dtype != torch.bool or exclude_mask.shape != (model.num_gaussians,):
            raise ValueError(
                "exclude_mask must be a bool tensor of shape "
                f"{(model.num_gaussians,)}, got {tuple(exclude_mask.shape)} ({exclude_mask.dtype})"
            )
        candidate_mask = candidate_mask & (~exclude_mask.to(device=model.device))

    raw_indices = torch.nonzero(candidate_mask, as_tuple=False).squeeze(-1)
    raw_count = int(raw_indices.numel())

    safety_cap_triggered = False
    if max_new_gaussians is not None and raw_count > max_new_gaussians:
        safety_cap_triggered = True
        warnings.warn(
            f"Densification safety cap triggered: {raw_count} candidates exceeded "
            f"max_new_gaussians_per_step={max_new_gaussians}. Selecting top-{max_new_gaussians} "
            "by gradient_score.",
            RuntimeWarning,
            stacklevel=2,
        )
        candidate_scores = gradient_score[raw_indices]
        _, topk_pos = torch.topk(candidate_scores, k=max_new_gaussians, largest=True, sorted=False)
        selected_indices, _ = torch.sort(raw_indices[topk_pos])
    else:
        selected_indices = raw_indices

    return {
        "selected_indices": selected_indices,
        "candidate_mask": candidate_mask,
        "gradient_score": gradient_score,
        "valid_mask": valid_mask,
        "unobserved_mask": unobserved_mask,
        "grad_count": grad_count,
        "raw_candidate_count": raw_count,
        "selected_count": int(selected_indices.numel()),
        "safety_cap_triggered": safety_cap_triggered,
    }


@torch.no_grad()
def decode_parent_render_attributes(
    model: SmolGaussianModel,
    parent_indices: torch.Tensor,
    viewpoint_camera: Any,
    pos_encoding_mode: Optional[str] = None,
    validate_inputs: bool = False,
) -> Dict[str, Any]:
    """Decode actual view-dependent attributes for parent Gaussians under `viewpoint_camera`.

    In `octree_code` mode, computes octree positional codes on all `N` Gaussians under the
    global AABB first and slices `parent_indices`, ensuring off-frustum parents still receive
    accurate positional codes without computing a local AABB over the parent subset.
    """
    if parent_indices.ndim != 1:
        raise ValueError(
            f"parent_indices must be 1D, got shape {tuple(parent_indices.shape)}"
        )

    device = model.device
    parent_indices = parent_indices.to(device=device, dtype=torch.long)
    mode = normalize_pos_encoding_mode(
        pos_encoding_mode if pos_encoding_mode is not None else model.pos_encoding_mode
    )

    k = int(parent_indices.numel())
    if k == 0:
        dtype = model._xyz.dtype
        return {
            "xyz_parent": torch.empty((0, 3), device=device, dtype=dtype),
            "feature_parent": torch.empty((0, model.feat_dim), device=device, dtype=dtype),
            "scaling_controller_log_parent": torch.empty((0, 3), device=device, dtype=dtype),
            "scaling_controller_parent": torch.empty((0, 3), device=device, dtype=dtype),
            "predicted_scale": torch.empty((0, 3), device=device, dtype=dtype),
            "predicted_rotation": torch.empty((0, 4), device=device, dtype=dtype),
            "predicted_opacity": torch.empty((0, 1), device=device, dtype=dtype),
            "predicted_color": torch.empty((0, 3), device=device, dtype=dtype),
            "rotation_parent": (
                torch.empty((0, 4), device=device, dtype=dtype)
                if model.use_explicit_rotation
                else None
            ),
            "octree_code": None,
            "pos_encoding_mode": mode,
        }

    xyz_parent = model._xyz[parent_indices].detach()
    feature_parent = model._feature[parent_indices].detach()
    scaling_controller_log_parent = model._scaling_controller[parent_indices].detach()
    scaling_controller_parent = model.activate_scaling_raw(
        scaling_controller_log_parent,
        clamp_deltas_nonneg=True,
        check_finite=False,
    )
    rotation_parent: Optional[torch.Tensor] = (
        model._explicit_rotation[parent_indices].detach()
        if model.use_explicit_rotation and model._explicit_rotation is not None
        else None
    )

    octree_code: Optional[torch.Tensor] = None
    if mode == "octree_code":
        all_octree_code = model.compute_octree_positional_code(
            validate_inputs=validate_inputs,
            return_details=False,
        )
        octree_code = all_octree_code[parent_indices].detach()

    camera_center = viewpoint_camera.camera_center.to(device=device, dtype=xyz_parent.dtype)
    decoded = model.attribute_decoder.decode_attributes(
        xyz=xyz_parent,
        abstract_feature=feature_parent,
        scaling_controller=scaling_controller_parent,
        camera_center=camera_center,
        pos_encoding_mode=mode,
        octree_code=octree_code,
        scaling_controller_is_log=False,
        validate_scaling_controller=validate_inputs,
        validate_binary_code=validate_inputs,
        return_debug=False,
        explicit_rotation=rotation_parent,
    )

    return {
        "xyz_parent": xyz_parent,
        "feature_parent": feature_parent,
        "scaling_controller_log_parent": scaling_controller_log_parent,
        "scaling_controller_parent": scaling_controller_parent,
        "rotation_parent": rotation_parent,
        "predicted_scale": decoded["scaling"].detach(),
        "predicted_rotation": decoded["rotation"].detach(),
        "predicted_opacity": decoded["opacity"].detach(),
        "predicted_color": decoded["color"].detach(),
        "octree_code": octree_code,
        "pos_encoding_mode": mode,
    }


def _snapshot_aabb(model: SmolGaussianModel) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if model.aabb is None:
        return None
    return model.aabb.xyz_min.detach().clone(), model.aabb.xyz_max.detach().clone()


def _compute_aabb_delta(
    aabb_before: Optional[Tuple[torch.Tensor, torch.Tensor]],
    aabb_after: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[bool, float, float]:
    if aabb_before is not None and aabb_after is not None:
        min_delta = float(torch.linalg.norm(aabb_after[0] - aabb_before[0]).item())
        max_delta = float(torch.linalg.norm(aabb_after[1] - aabb_before[1]).item())
        changed = (min_delta > 0.0) or (max_delta > 0.0)
        return changed, min_delta, max_delta
    if (aabb_before is None) != (aabb_after is None):
        return True, 0.0, 0.0
    return False, 0.0, 0.0


def _build_3dgs_clone_split_children(
    model: SmolGaussianModel,
    parent_attrs: Dict[str, Any],
    selected_indices: torch.Tensor,
    cfg: SmolDensificationConfig,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, Any]:
    """Build 3DGS-style clone + split child tensors and split-parent removal indices.

    Requires explicit physical scaling (`use_mlp_scaling=False`) and explicit rotation
    (`use_explicit_rotation=True`). Large parents (`max(scale) > percent_dense * scene_extent`)
    are split into `split_num_children` smaller children (`log_s -= log(split_scale_factor)`)
    and removed; small parents are cloned in place.
    """
    if model.use_mlp_scaling or not model.use_explicit_rotation:
        raise RuntimeError(
            "densify_mode='3dgs_clone_split' requires explicit physical geometry "
            "(use_mlp_scaling=False and use_explicit_rotation=True)."
        )
    if cfg.scene_extent is None or float(cfg.scene_extent) <= 0.0:
        if model.aabb is not None:
            extent = float(torch.linalg.norm(model.aabb.xyz_max - model.aabb.xyz_min).item()) * 0.5
            resolved_extent = max(extent, 1e-3)
        else:
            resolved_extent = 1.0
    else:
        resolved_extent = float(cfg.scene_extent)
    if model.scale_param_mode != "unordered_log":
        raise RuntimeError(
            f"3DGS clone+split currently supports unordered_log scales, got {model.scale_param_mode!r}."
        )

    pred_scale = parent_attrs["predicted_scale"]
    split_thresh = float(cfg.percent_dense) * resolved_extent
    split_mask_local = pred_scale.max(dim=-1).values > split_thresh
    clone_mask_local = ~split_mask_local

    xyz_parts = []
    feat_parts = []
    scale_parts = []
    rot_parts = []
    offset_norm_parts = []

    n_clone = int(clone_mask_local.sum().item())
    n_split_parents = int(split_mask_local.sum().item())
    n_split_children = 0

    if n_clone > 0:
        xyz_parts.append(parent_attrs["xyz_parent"][clone_mask_local].detach().clone())
        feat_parts.append(parent_attrs["feature_parent"][clone_mask_local].detach().clone())
        scale_parts.append(parent_attrs["scaling_controller_log_parent"][clone_mask_local].detach().clone())
        rot_parts.append(parent_attrs["rotation_parent"][clone_mask_local].detach().clone())
        offset_norm_parts.append(torch.zeros((n_clone,), device=model.device, dtype=torch.float32))

    split_parent_indices = selected_indices[split_mask_local]
    if n_split_parents > 0:
        n_rep = int(cfg.split_num_children)
        n_split_children = n_split_parents * n_rep
        s_xyz = parent_attrs["xyz_parent"][split_mask_local].repeat(n_rep, 1)
        s_scale_phys = pred_scale[split_mask_local]
        if cfg.max_sampling_scale is not None:
            s_scale_phys = s_scale_phys.clamp(max=float(cfg.max_sampling_scale))
        s_scale_phys = s_scale_phys.repeat(n_rep, 1)
        s_rot_pred = parent_attrs["predicted_rotation"][split_mask_local].repeat(n_rep, 1)
        split_xyz, split_offset = sample_new_centers_from_covariance(
            xyz_parent=s_xyz,
            predicted_scale=s_scale_phys,
            predicted_rotation=s_rot_pred,
            generator=generator,
        )
        log_shrink = math.log(float(cfg.split_scale_factor))
        split_log_s = (
            parent_attrs["scaling_controller_log_parent"][split_mask_local]
            .detach()
            .repeat(n_rep, 1)
            - log_shrink
        )
        xyz_parts.append(split_xyz)
        feat_parts.append(parent_attrs["feature_parent"][split_mask_local].detach().repeat(n_rep, 1))
        scale_parts.append(split_log_s)
        rot_parts.append(parent_attrs["rotation_parent"][split_mask_local].detach().repeat(n_rep, 1))
        offset_norm_parts.append(torch.linalg.norm(split_offset, dim=-1).float())

    return {
        "xyz_new": torch.cat(xyz_parts, dim=0) if xyz_parts else None,
        "new_feature": torch.cat(feat_parts, dim=0) if feat_parts else None,
        "new_scaling_controller": torch.cat(scale_parts, dim=0) if scale_parts else None,
        "new_rotation": torch.cat(rot_parts, dim=0) if rot_parts else None,
        "offset_norms": (
            torch.cat(offset_norm_parts, dim=0)
            if offset_norm_parts
            else torch.empty((0,), device=model.device, dtype=torch.float32)
        ),
        "split_parent_indices": split_parent_indices,
        "n_clone": n_clone,
        "n_split_parents": n_split_parents,
        "n_split_children": n_split_children,
    }


@torch.no_grad()
def densify_gaussians(
    model: SmolGaussianModel,
    viewpoint_camera: Any,
    config: Optional[SmolDensificationConfig] = None,
    exclude_mask: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    reset_grad_stats: bool = True,
    refresh_aabb: Optional[bool] = None,
) -> Dict[str, Any]:
    """Execute Smol-GS or 3DGS-style gradient-based densification without general pruning."""
    cfg = config if config is not None else SmolDensificationConfig()
    num_before = model.num_gaussians
    aabb_before = _snapshot_aabb(model)
    _require_finite_gaussian_params(model)

    selection = select_densification_parents(
        model=model,
        gradient_threshold=cfg.gradient_threshold,
        min_grad_observations=cfg.min_grad_observations,
        exclude_mask=exclude_mask,
        max_new_gaussians=cfg.max_new_gaussians_per_step,
    )
    selected_indices = selection["selected_indices"]
    selected_count = selection["selected_count"]

    if selected_count == 0:
        if reset_grad_stats:
            model.reset_adc_window_statistics(
                reset_grad=True,
                reset_opacity=False,
                reset_visibility_window=False,
            )
        return {
            "num_before": num_before,
            "num_after": num_before,
            "num_added": 0,
            "num_split_parents_removed": 0,
            "num_cloned": 0,
            "num_split_children": 0,
            "raw_candidate_count": selection["raw_candidate_count"],
            "selected_count": 0,
            "safety_cap_triggered": selection["safety_cap_triggered"],
            "parent_indices": selected_indices,
            "parent_gaussian_ids": torch.empty((0,), device=model.device, dtype=torch.long),
            "new_gaussian_ids": torch.empty((0,), device=model.device, dtype=torch.long),
            "offset_norm_mean": 0.0,
            "offset_norm_max": 0.0,
            "predicted_scale_mean": 0.0,
            "predicted_scale_max": 0.0,
            "aabb_changed": False,
            "aabb_min_delta": 0.0,
            "aabb_max_delta": 0.0,
            "is_noop": True,
        }

    parent_gaussian_ids = model.gaussian_id[selected_indices].detach().clone()
    parent_attrs = decode_parent_render_attributes(
        model=model,
        parent_indices=selected_indices,
        viewpoint_camera=viewpoint_camera,
    )
    parent_attrs, parent_gaussian_ids, selected_indices, _n_drop = _drop_unsampleable_parents(
        parent_attrs, parent_gaussian_ids, selected_indices
    )
    if parent_attrs is None:
        if reset_grad_stats:
            model.reset_adc_window_statistics(
                reset_grad=True,
                reset_opacity=False,
                reset_visibility_window=False,
            )
        return {
            "num_before": num_before,
            "num_after": num_before,
            "num_added": 0,
            "num_split_parents_removed": 0,
            "num_cloned": 0,
            "num_split_children": 0,
            "raw_candidate_count": selection["raw_candidate_count"],
            "selected_count": 0,
            "safety_cap_triggered": selection["safety_cap_triggered"],
            "parent_indices": selected_indices,
            "parent_gaussian_ids": parent_gaussian_ids,
            "new_gaussian_ids": torch.empty((0,), device=model.device, dtype=torch.long),
            "offset_norm_mean": 0.0,
            "offset_norm_max": 0.0,
            "predicted_scale_mean": 0.0,
            "predicted_scale_max": 0.0,
            "aabb_changed": False,
            "aabb_min_delta": 0.0,
            "aabb_max_delta": 0.0,
            "dropped_unsampleable_parents": int(_n_drop),
            "is_noop": True,
        }

    n_split_parents_removed = 0
    predicted_scales = parent_attrs["predicted_scale"]

    cs = _build_3dgs_clone_split_children(
        model=model,
        parent_attrs=parent_attrs,
        selected_indices=selected_indices,
        cfg=cfg,
        generator=generator,
    )
    n_cloned = int(cs["n_clone"])
    n_split_children = int(cs["n_split_children"])
    offset_norms = cs["offset_norms"]
    append_out = model.append_gaussians(
        new_xyz=cs["xyz_new"],
        new_feature=cs["new_feature"],
        new_scaling_controller=cs["new_scaling_controller"],
        metadata=None,
        refresh_aabb=refresh_aabb,
        new_rotation=cs["new_rotation"],
    )
    split_idx = cs["split_parent_indices"]
    if split_idx.numel() > 0:
        keep_mask = torch.ones((model.num_gaussians,), dtype=torch.bool, device=model.device)
        keep_mask[split_idx] = False
        prune_split_out = model.prune_gaussians(
            keep_mask=keep_mask,
            min_num_gaussians=1,
            allow_empty_fallback=True,
            refresh_aabb=refresh_aabb,
        )
        n_split_parents_removed = int(prune_split_out["num_pruned"])

    if reset_grad_stats:
        model.reset_adc_window_statistics(
            reset_grad=True,
            reset_opacity=False,
            reset_visibility_window=False,
        )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    aabb_after = _snapshot_aabb(model)
    aabb_changed, aabb_min_delta, aabb_max_delta = _compute_aabb_delta(aabb_before, aabb_after)

    return {
        "num_before": num_before,
        "num_after": int(model.num_gaussians),
        "num_added": int(append_out["num_added"]),
        "num_split_parents_removed": n_split_parents_removed,
        "num_cloned": n_cloned,
        "num_split_children": n_split_children,
        "raw_candidate_count": selection["raw_candidate_count"],
        "selected_count": int(selected_indices.numel()),
        "dropped_unsampleable_parents": int(_n_drop),
        "safety_cap_triggered": selection["safety_cap_triggered"],
        "parent_indices": selected_indices,
        "parent_gaussian_ids": parent_gaussian_ids,
        "new_gaussian_ids": append_out["new_gaussian_ids"],
        "offset_norm_mean": float(offset_norms.mean().item()) if offset_norms.numel() > 0 else 0.0,
        "offset_norm_max": float(offset_norms.max().item()) if offset_norms.numel() > 0 else 0.0,
        "predicted_scale_mean": float(predicted_scales.mean().item()),
        "predicted_scale_max": float(predicted_scales.max().item()),
        "aabb_changed": aabb_changed,
        "aabb_min_delta": aabb_min_delta,
        "aabb_max_delta": aabb_max_delta,
        "is_noop": bool(append_out["is_noop"]) and (n_split_parents_removed == 0),
    }


def resolve_invisible_steps_threshold(
    num_train_cameras: int,
    epoch_factor: int = 2,
    min_steps: int = 500,
) -> int:
    """Resolve persistent invisibility step window as max(epoch_factor * N_cam, min_steps)."""
    if num_train_cameras < 1:
        raise ValueError(f"num_train_cameras must be >= 1, got {num_train_cameras}")
    if epoch_factor < 1:
        raise ValueError(f"epoch_factor must be >= 1, got {epoch_factor}")
    if min_steps < 1:
        raise ValueError(f"min_steps must be >= 1, got {min_steps}")
    return max(int(epoch_factor) * int(num_train_cameras), int(min_steps))


@dataclass
class SmolPruningConfig:
    """Configuration for Smol-GS opacity and persistent invisibility pruning."""

    opacity_threshold: float = 0.005
    min_opacity_observations: int = 5
    min_age_for_opacity_pruning: int = 0
    invisible_steps_threshold: int = 500
    min_num_gaussians: int = 1
    allow_empty_fallback: bool = True
    max_distance_from_center: Optional[float] = None
    scene_center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    opacity_avg_mode: str = "visible"

    def __post_init__(self) -> None:
        if self.opacity_threshold < 0.0:
            raise ValueError(
                f"opacity_threshold must be non-negative, got {self.opacity_threshold}"
            )
        if self.min_opacity_observations < 1:
            raise ValueError(
                f"min_opacity_observations must be >= 1, got {self.min_opacity_observations}"
            )
        if self.min_age_for_opacity_pruning < 0:
            raise ValueError(
                "min_age_for_opacity_pruning must be >= 0, "
                f"got {self.min_age_for_opacity_pruning}"
            )
        if self.invisible_steps_threshold < 1:
            raise ValueError(
                f"invisible_steps_threshold must be >= 1, got {self.invisible_steps_threshold}"
            )
        if self.min_num_gaussians < 1:
            raise ValueError(
                f"min_num_gaussians must be >= 1, got {self.min_num_gaussians}"
            )
        if self.max_distance_from_center is not None and (
            not math.isfinite(float(self.max_distance_from_center))
            or float(self.max_distance_from_center) <= 0.0
        ):
            raise ValueError(
                "max_distance_from_center must be finite and > 0 when set, "
                f"got {self.max_distance_from_center}"
            )
        if len(self.scene_center) != 3 or not all(
            math.isfinite(float(v)) for v in self.scene_center
        ):
            raise ValueError(
                f"scene_center must be a 3-tuple of finite floats, got {self.scene_center!r}"
            )
        if self.opacity_avg_mode not in ("visible", "window_steps"):
            raise ValueError(
                f"opacity_avg_mode must be 'visible' or 'window_steps', got {self.opacity_avg_mode!r}"
            )


@torch.no_grad()
def select_pruning_candidates(
    model: SmolGaussianModel,
    config: Optional[SmolPruningConfig] = None,
    window_steps: Optional[int] = None,
    completed_step: Optional[int] = None,
) -> Dict[str, Any]:
    """Select Gaussians to prune via low average predicted opacity OR persistent invisibility."""
    cfg = config if config is not None else SmolPruningConfig()
    vis_info = model.get_visibility_statistics()
    observation_steps = vis_info["observation_steps"]
    consecutive_invisible_steps = vis_info["consecutive_invisible_steps"]

    if cfg.opacity_avg_mode == "visible":
        opa_info = model.compute_average_opacity(
            min_opacity_observations=cfg.min_opacity_observations
        )
        average_opacity = opa_info["average_opacity"]
        opa_valid_mask = opa_info["valid_mask"]
        opacity_count = opa_info["opacity_count"]
        unobserved_opacity_count = int(opa_info["unobserved_mask"].sum().item())
    else:
        if window_steps is None or isinstance(window_steps, bool) or int(window_steps) < 1:
            raise ValueError(
                f"window_steps must be an int >= 1 when opacity_avg_mode='window_steps', got {window_steps!r}."
            )
        w = int(window_steps)
        counts = model.opacity_count[:, 0].detach().clone()
        unobserved_opacity_count = int((counts == 0).sum().item())
        denom = (
            torch.minimum(observation_steps, torch.full_like(observation_steps, w))
            .clamp(min=1)
            .to(torch.float32)
        )
        average_opacity = model.opacity_accum[:, 0].detach().to(torch.float32) / denom
        opa_valid_mask = observation_steps >= 1
        opacity_count = counts

    low_opacity_mask = (
        opa_valid_mask
        & (observation_steps >= int(cfg.min_age_for_opacity_pruning))
        & (average_opacity < float(cfg.opacity_threshold))
    )
    consistently_invisible_mask = (
        (observation_steps >= int(cfg.invisible_steps_threshold))
        & (consecutive_invisible_steps >= int(cfg.invisible_steps_threshold))
    )
    if cfg.max_distance_from_center is not None:
        center = torch.tensor(cfg.scene_center, device=model.device, dtype=model._xyz.dtype)
        xyz = model._xyz.detach()
        dists = torch.linalg.norm(xyz - center, dim=-1)
        out_of_bounds_mask = (~torch.isfinite(xyz).all(dim=-1)) | (
            dists > float(cfg.max_distance_from_center)
        )
    else:
        out_of_bounds_mask = torch.zeros((model.num_gaussians,), dtype=torch.bool, device=model.device)
    _ = completed_step

    prune_mask = low_opacity_mask | consistently_invisible_mask | out_of_bounds_mask
    keep_mask = ~prune_mask

    low_opacity_only_mask = low_opacity_mask & (~consistently_invisible_mask)
    invisible_only_mask = consistently_invisible_mask & (~low_opacity_mask)
    both_conditions_mask = low_opacity_mask & consistently_invisible_mask

    return {
        "prune_mask": prune_mask,
        "keep_mask": keep_mask,
        "low_opacity_mask": low_opacity_mask,
        "consistently_invisible_mask": consistently_invisible_mask,
        "out_of_bounds_mask": out_of_bounds_mask,
        "out_of_bounds_count": int(out_of_bounds_mask.sum().item()),
        "low_opacity_only_mask": low_opacity_only_mask,
        "invisible_only_mask": invisible_only_mask,
        "both_conditions_mask": both_conditions_mask,
        "low_opacity_only_count": int(low_opacity_only_mask.sum().item()),
        "invisible_only_count": int(invisible_only_mask.sum().item()),
        "both_conditions_count": int(both_conditions_mask.sum().item()),
        "low_opacity_total_count": int(low_opacity_mask.sum().item()),
        "consistently_invisible_total_count": int(consistently_invisible_mask.sum().item()),
        "unique_prune_count": int(prune_mask.sum().item()),
        "keep_count": int(keep_mask.sum().item()),
        "unobserved_opacity_count": unobserved_opacity_count,
        "average_opacity": average_opacity,
        "opacity_valid_mask": opa_valid_mask,
        "opacity_count": opacity_count,
        "observation_steps": observation_steps,
        "consecutive_invisible_steps": consecutive_invisible_steps,
    }


@torch.no_grad()
def prune_gaussians_by_criteria(
    model: SmolGaussianModel,
    config: Optional[SmolPruningConfig] = None,
    reset_opacity_stats: bool = True,
    reset_visibility_window: bool = True,
    refresh_aabb: Optional[bool] = None,
    window_steps: Optional[int] = None,
    completed_step: Optional[int] = None,
) -> Dict[str, Any]:
    """Prune Gaussians meeting Smol-GS low-opacity, invisibility, OOB, or world-scale rules."""
    cfg = config if config is not None else SmolPruningConfig()
    num_before = model.num_gaussians
    aabb_before = _snapshot_aabb(model)

    selection = select_pruning_candidates(
        model=model,
        config=cfg,
        window_steps=window_steps,
        completed_step=completed_step,
    )
    prune_out = model.prune_gaussians(
        keep_mask=selection["keep_mask"],
        min_num_gaussians=cfg.min_num_gaussians,
        allow_empty_fallback=cfg.allow_empty_fallback,
        refresh_aabb=refresh_aabb,
    )

    if reset_opacity_stats or reset_visibility_window:
        model.reset_adc_window_statistics(
            reset_grad=False,
            reset_opacity=reset_opacity_stats,
            reset_visibility_window=reset_visibility_window,
        )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    aabb_after = _snapshot_aabb(model)
    aabb_changed, aabb_min_delta, aabb_max_delta = _compute_aabb_delta(aabb_before, aabb_after)

    return {
        "num_before": num_before,
        "num_after": int(prune_out["num_gaussians"]),
        "num_pruned": int(prune_out["num_pruned"]),
        "low_opacity_only_count": selection["low_opacity_only_count"],
        "invisible_only_count": selection["invisible_only_count"],
        "both_conditions_count": selection["both_conditions_count"],
        "low_opacity_total_count": selection["low_opacity_total_count"],
        "consistently_invisible_total_count": selection["consistently_invisible_total_count"],
        "out_of_bounds_count": selection["out_of_bounds_count"],
        "unique_prune_count": selection["unique_prune_count"],
        "fallback_triggered": bool(prune_out["fallback_triggered"]),
        "kept_gaussian_ids": prune_out["kept_gaussian_ids"],
        "removed_gaussian_ids": prune_out["removed_gaussian_ids"],
        "aabb_changed": aabb_changed,
        "aabb_min_delta": aabb_min_delta,
        "aabb_max_delta": aabb_max_delta,
        "is_noop": bool(prune_out["is_noop"]),
    }


@torch.no_grad()
def densify_and_prune_gaussians(
    model: SmolGaussianModel,
    viewpoint_camera: Any,
    densify_config: Optional[SmolDensificationConfig] = None,
    prune_config: Optional[SmolPruningConfig] = None,
    generator: Optional[torch.Generator] = None,
    reset_grad_stats: bool = True,
    reset_opacity_stats: bool = True,
    reset_visibility_window: bool = True,
    refresh_aabb: Optional[bool] = None,
    window_steps: Optional[int] = None,
    completed_step: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute combined Smol-GS / 3DGS pruning and densification in a deterministic order."""
    d_cfg = densify_config if densify_config is not None else SmolDensificationConfig()
    p_cfg = prune_config if prune_config is not None else SmolPruningConfig()

    num_before = model.num_gaussians
    aabb_before = _snapshot_aabb(model)
    _require_finite_gaussian_params(model)

    prune_sel = select_pruning_candidates(
        model=model,
        config=p_cfg,
        window_steps=window_steps,
        completed_step=completed_step,
    )
    raw_grad_sel = select_densification_parents(
        model=model,
        gradient_threshold=d_cfg.gradient_threshold,
        min_grad_observations=d_cfg.min_grad_observations,
        exclude_mask=None,
        max_new_gaussians=None,
    )
    overlap_excluded_count = int(
        (raw_grad_sel["candidate_mask"] & prune_sel["prune_mask"]).sum().item()
    )

    densify_sel = select_densification_parents(
        model=model,
        gradient_threshold=d_cfg.gradient_threshold,
        min_grad_observations=d_cfg.min_grad_observations,
        exclude_mask=prune_sel["prune_mask"],
        max_new_gaussians=d_cfg.max_new_gaussians_per_step,
    )
    selected_indices = densify_sel["selected_indices"]

    xyz_new: Optional[torch.Tensor] = None
    new_feature: Optional[torch.Tensor] = None
    new_scaling_controller: Optional[torch.Tensor] = None
    new_rotation: Optional[torch.Tensor] = None
    parent_gaussian_ids = torch.empty((0,), device=model.device, dtype=torch.long)
    offset_norms = torch.empty((0,), device=model.device, dtype=torch.float32)
    predicted_scales = torch.empty((0, 3), device=model.device, dtype=torch.float32)
    split_parent_indices = torch.empty((0,), device=model.device, dtype=torch.long)
    n_cloned = 0
    n_split_parents = 0
    n_split_children = 0
    _n_drop = 0

    if densify_sel["selected_count"] > 0:
        parent_gaussian_ids = model.gaussian_id[selected_indices].detach().clone()
        parent_attrs = decode_parent_render_attributes(
            model=model,
            parent_indices=selected_indices,
            viewpoint_camera=viewpoint_camera,
        )
        parent_attrs, parent_gaussian_ids, selected_indices, _n_drop = _drop_unsampleable_parents(
            parent_attrs, parent_gaussian_ids, selected_indices
        )
        if parent_attrs is not None:
            predicted_scales = parent_attrs["predicted_scale"]
            cs = _build_3dgs_clone_split_children(
                model=model,
                parent_attrs=parent_attrs,
                selected_indices=selected_indices,
                cfg=d_cfg,
                generator=generator,
            )
            xyz_new = cs["xyz_new"]
            new_feature = cs["new_feature"]
            new_scaling_controller = cs["new_scaling_controller"]
            new_rotation = cs["new_rotation"]
            offset_norms = cs["offset_norms"]
            split_parent_indices = cs["split_parent_indices"]
            n_cloned = int(cs["n_clone"])
            n_split_parents = int(cs["n_split_parents"])
            n_split_children = int(cs["n_split_children"])

    if split_parent_indices.numel() > 0:
        # Append children first, then prune both general pruned points and split parents in one pass
        # so newly spawned children are strictly protected and empty-model fallback cannot fire.
        if xyz_new is not None and new_feature is not None and new_scaling_controller is not None:
            append_out = model.append_gaussians(
                new_xyz=xyz_new,
                new_feature=new_feature,
                new_scaling_controller=new_scaling_controller,
                metadata=None,
                refresh_aabb=refresh_aabb,
                new_rotation=new_rotation,
            )
        else:
            append_out = {
                "num_gaussians": int(model.num_gaussians),
                "num_added": 0,
                "new_gaussian_ids": torch.empty((0,), device=model.device, dtype=torch.long),
                "is_noop": True,
            }
        n_added = int(append_out["num_added"])
        old_keep = prune_sel["keep_mask"].clone()
        old_keep[split_parent_indices] = False
        if n_added > 0:
            full_keep = torch.cat(
                (old_keep, torch.ones((n_added,), dtype=torch.bool, device=model.device)),
                dim=0,
            )
        else:
            full_keep = old_keep
        prune_out = model.prune_gaussians(
            keep_mask=full_keep,
            min_num_gaussians=p_cfg.min_num_gaussians,
            allow_empty_fallback=p_cfg.allow_empty_fallback,
            refresh_aabb=refresh_aabb,
        )
    else:
        prune_out = model.prune_gaussians(
            keep_mask=prune_sel["keep_mask"],
            min_num_gaussians=p_cfg.min_num_gaussians,
            allow_empty_fallback=p_cfg.allow_empty_fallback,
            refresh_aabb=refresh_aabb,
        )

        if xyz_new is not None and new_feature is not None and new_scaling_controller is not None:
            append_out = model.append_gaussians(
                new_xyz=xyz_new,
                new_feature=new_feature,
                new_scaling_controller=new_scaling_controller,
                metadata=None,
                refresh_aabb=refresh_aabb,
                new_rotation=new_rotation,
            )
        else:
            append_out = {
                "num_gaussians": int(prune_out["num_gaussians"]),
                "num_added": 0,
                "new_gaussian_ids": torch.empty((0,), device=model.device, dtype=torch.long),
                "is_noop": True,
            }

    model.reset_adc_window_statistics(
        reset_grad=reset_grad_stats,
        reset_opacity=reset_opacity_stats,
        reset_visibility_window=reset_visibility_window,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    aabb_after = _snapshot_aabb(model)
    aabb_changed, aabb_min_delta, aabb_max_delta = _compute_aabb_delta(aabb_before, aabb_after)

    return {
        "num_before": num_before,
        "num_after": int(model.num_gaussians),
        "num_pruned": int(prune_out["num_pruned"]),
        "num_added": int(append_out["num_added"]),
        "num_cloned": n_cloned,
        "num_split_parents": n_split_parents,
        "num_split_children": n_split_children,
        "overlap_excluded_count": overlap_excluded_count,
        "prune_stats": {
            "low_opacity_only_count": prune_sel["low_opacity_only_count"],
            "invisible_only_count": prune_sel["invisible_only_count"],
            "both_conditions_count": prune_sel["both_conditions_count"],
            "out_of_bounds_count": prune_sel["out_of_bounds_count"],
            "unique_prune_count": prune_sel["unique_prune_count"],
            "fallback_triggered": bool(prune_out["fallback_triggered"]),
            "removed_gaussian_ids": prune_out["removed_gaussian_ids"],
        },
        "densify_stats": {
            "raw_candidate_count": densify_sel["raw_candidate_count"],
            "selected_count": int(selected_indices.numel()),
            "dropped_unsampleable_parents": int(_n_drop),
            "safety_cap_triggered": densify_sel["safety_cap_triggered"],
            "parent_indices": selected_indices,
            "parent_gaussian_ids": parent_gaussian_ids,
            "new_gaussian_ids": append_out["new_gaussian_ids"],
            "offset_norm_mean": float(offset_norms.mean().item()) if offset_norms.numel() > 0 else 0.0,
            "offset_norm_max": float(offset_norms.max().item()) if offset_norms.numel() > 0 else 0.0,
            "predicted_scale_mean": float(predicted_scales.mean().item()) if predicted_scales.numel() > 0 else 0.0,
            "predicted_scale_max": float(predicted_scales.max().item()) if predicted_scales.numel() > 0 else 0.0,
        },
        "aabb_changed": aabb_changed,
        "aabb_min_delta": aabb_min_delta,
        "aabb_max_delta": aabb_max_delta,
    }


SUPPORTED_OPACITY_REG_PENALTIES: Tuple[str, ...] = ("l1", "exp_cap", "bimodal")


def apply_opacity_penalty(
    opacity: torch.Tensor,
    penalty: str = "l1",
    cap_tau: float = 0.20,
) -> torch.Tensor:
    """Apply element-wise opacity regularization penalty to predicted opacities.

    - 'l1'      : |o|  (Smol-GS original Eq. 8, constant downward gradient +1)
    - 'exp_cap' : tau * (1 - exp(-|o| / tau))  (gradient exp(-|o|/tau): preserves pruning
                  near 0 while releasing solid surface splats as o -> 1)
    - 'bimodal' : |o| * (1 - |o|)  (gradient 1 - 2|o|: pushes <0.5 to 0 and >0.5 to 1)
    """
    o = torch.abs(opacity)
    if penalty == "l1":
        return o
    if penalty == "exp_cap":
        tau = float(cap_tau)
        return tau * (1.0 - torch.exp(-o / tau))
    if penalty == "bimodal":
        return o * (1.0 - o)
    raise ValueError(
        f"Unsupported opacity penalty {penalty!r}; expected one of {SUPPORTED_OPACITY_REG_PENALTIES}."
    )


@dataclass
class SmolOpacityRegularizationConfig:
    """Configuration for Smol-GS Opacity Regularization (Sec. 3.5 & Eq. 8)."""

    lambda_opacity: float = 3e-7
    chunk_size: Optional[int] = 262144
    use_checkpoint: bool = False
    mode: str = "full"
    detach_shared_mlps: bool = False
    penalty: str = "l1"
    cap_tau: float = 0.20

    def __post_init__(self) -> None:
        if self.lambda_opacity < 0.0:
            raise ValueError(
                f"lambda_opacity must be non-negative, got {self.lambda_opacity}"
            )
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError(
                f"chunk_size must be >= 1 or None, got {self.chunk_size}"
            )
        if self.mode not in {"full", "visible_only"}:
            raise ValueError(
                f"Unsupported opacity regularization mode {self.mode!r}; "
                "expected 'full' or 'visible_only'."
            )
        if self.penalty not in SUPPORTED_OPACITY_REG_PENALTIES:
            raise ValueError(
                f"Unsupported opacity regularization penalty {self.penalty!r}; "
                f"expected one of {SUPPORTED_OPACITY_REG_PENALTIES}."
            )
        if not math.isfinite(float(self.cap_tau)) or float(self.cap_tau) <= 0.0:
            raise ValueError(f"cap_tau must be finite and > 0.0, got {self.cap_tau}.")


def compute_opacity_regularization_from_tensor(
    opacity: torch.Tensor,
    lambda_opacity: float = 3e-7,
    penalty: str = "l1",
    cap_tau: float = 0.20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute opacity sum regularization and weighted scalar from predicted opacities."""
    if lambda_opacity < 0.0:
        raise ValueError(f"lambda_opacity must be non-negative, got {lambda_opacity}")
    opacity_loss = apply_opacity_penalty(opacity, penalty=penalty, cap_tau=cap_tau).sum()
    weighted_opacity_loss = float(lambda_opacity) * opacity_loss
    return opacity_loss, weighted_opacity_loss


def _eval_opacity_sum_chunked(
    model: SmolGaussianModel,
    xyz: torch.Tensor,
    abstract_feature: torch.Tensor,
    camera_center: torch.Tensor,
    pos_encoding_mode: str,
    octree_code: Optional[torch.Tensor] = None,
    chunk_size: Optional[int] = 262144,
    use_checkpoint: bool = False,
    validate_binary_code: bool = False,
    penalty: str = "l1",
    cap_tau: float = 0.20,
) -> torch.Tensor:
    """Differentiably evaluate sum(phi(|MLP_o(f*)|)) over Gaussians with chunking/checkpointing."""
    num_pts = int(xyz.shape[0])
    if num_pts == 0:
        return torch.zeros((), dtype=abstract_feature.dtype, device=abstract_feature.device)

    decoder = model.attribute_decoder
    step = num_pts if chunk_size is None else min(num_pts, int(chunk_size))
    cam_center = camera_center.to(device=xyz.device, dtype=xyz.dtype)

    total_sum = torch.zeros((), dtype=abstract_feature.dtype, device=abstract_feature.device)
    for start in range(0, num_pts, step):
        end = min(start + step, num_pts)
        xyz_chunk = xyz[start:end]
        feat_chunk = abstract_feature[start:end]
        code_chunk = octree_code[start:end] if octree_code is not None else None

        def _chunk_fn(
            c_xyz: torch.Tensor,
            c_feat: torch.Tensor,
            c_code: Optional[torch.Tensor] = code_chunk,
        ) -> torch.Tensor:
            view_dir, view_dist = compute_viewing_information(
                xyz=c_xyz,
                camera_center=cam_center,
                eps=decoder.view_eps,
            )
            oct_emb, _ = decoder.resolve_octree_embedding(
                num_gaussians=c_xyz.shape[0],
                dtype=c_feat.dtype,
                device=c_feat.device,
                pos_encoding_mode=pos_encoding_mode,
                octree_code=c_code,
                validate_binary_code=validate_binary_code,
            )
            aug = build_augmented_feature(
                abstract_feature=c_feat,
                view_direction=view_dir,
                view_distance=view_dist,
                octree_embedding=oct_emb,
            )
            return apply_opacity_penalty(
                decoder.mlp_opacity(aug), penalty=penalty, cap_tau=cap_tau
            ).sum()

        if use_checkpoint and torch.is_grad_enabled() and (xyz_chunk.requires_grad or feat_chunk.requires_grad):
            chunk_sum = cp.checkpoint(_chunk_fn, xyz_chunk, feat_chunk, use_reentrant=False)
        else:
            chunk_sum = _chunk_fn(xyz_chunk, feat_chunk)

        total_sum = total_sum + chunk_sum

    return total_sum


def compute_opacity_regularization(
    model: SmolGaussianModel,
    viewpoint_camera: Any,
    render_pkg: Optional[Dict[str, Any]] = None,
    config: Optional[SmolOpacityRegularizationConfig] = None,
    octree_code: Optional[torch.Tensor] = None,
    pos_encoding_mode: Optional[str] = None,
    validate_binary_code: bool = False,
) -> Dict[str, Any]:
    """Compute Smol-GS Eq. (8) opacity sum regularization over ALL N Gaussians.

    When `render_pkg` is provided (e.g. from `render_smol(..., use_prefilter=True)`),
    reuses `render_pkg["opacity"]` with full autograd graph for active Gaussians and evaluates
    only `MLP_o` (plus `MLP_oct` in `octree_code` mode) on the unseen subset, skipping
    `mlp_color`, `mlp_rotation`, `mlp_scaling`, and rasterizer kernels.
    """
    cfg = config if config is not None else SmolOpacityRegularizationConfig()
    num_total = model.num_gaussians

    raw_mode = pos_encoding_mode
    if raw_mode is None and render_pkg is not None:
        raw_mode = render_pkg.get("pos_encoding_mode", None)
    if raw_mode is None:
        raw_mode = model.pos_encoding_mode
    mode = normalize_pos_encoding_mode(raw_mode)

    if num_total == 0:
        zero = torch.zeros((), dtype=model._xyz.dtype, device=model.device)
        return {
            "opacity_loss": zero,
            "weighted_opacity_loss": float(cfg.lambda_opacity) * zero,
            "lambda_opacity": float(cfg.lambda_opacity),
            "num_total": 0,
            "num_reused_from_render": 0,
            "num_computed_unseen": 0,
            "mode": cfg.mode,
            "pos_encoding_mode": mode,
            "chunk_size": cfg.chunk_size,
            "use_checkpoint": cfg.use_checkpoint,
        }

    def _resolve_global_octree_code() -> Optional[torch.Tensor]:
        if mode != "octree_code":
            return None
        if octree_code is not None:
            return octree_code
        if render_pkg is not None and render_pkg.get("octree_code", None) is not None:
            return render_pkg["octree_code"]
        return model.compute_octree_positional_code(validate_inputs=validate_binary_code)

    if render_pkg is None:
        global_code = _resolve_global_octree_code()
        opacity_loss = _eval_opacity_sum_chunked(
            model=model,
            xyz=model._xyz,
            abstract_feature=model._feature,
            camera_center=viewpoint_camera.camera_center,
            pos_encoding_mode=mode,
            octree_code=global_code,
            chunk_size=cfg.chunk_size,
            use_checkpoint=cfg.use_checkpoint,
            validate_binary_code=validate_binary_code,
            penalty=cfg.penalty,
            cap_tau=cfg.cap_tau,
        )
        num_reused = 0
        num_unseen = num_total
    else:
        render_opacity = render_pkg["opacity"]
        active_mask = render_pkg.get("active_mask", None)
        if active_mask is None:
            if int(render_opacity.shape[0]) != num_total:
                raise ValueError(
                    "render_pkg missing 'active_mask' while opacity batch size "
                    f"({render_opacity.shape[0]}) != model.num_gaussians ({num_total})."
                )
            active_mask = torch.ones((num_total,), dtype=torch.bool, device=model.device)
        else:
            active_mask = active_mask.to(device=model.device, dtype=torch.bool)
            if tuple(active_mask.shape) != (num_total,):
                raise ValueError(
                    f"render_pkg['active_mask'] shape {tuple(active_mask.shape)} != ({num_total},)."
                )

        num_reused = int(active_mask.sum().item())
        if int(render_opacity.shape[0]) != num_reused:
            raise ValueError(
                f"render_pkg['opacity'] rows ({render_opacity.shape[0]}) != "
                f"active_mask true count ({num_reused})."
            )

        visible_sum = apply_opacity_penalty(
            render_opacity, penalty=cfg.penalty, cap_tau=cfg.cap_tau
        ).sum()
        unseen_mask = ~active_mask
        num_unseen = int(unseen_mask.sum().item())

        if num_unseen == 0:
            opacity_loss = visible_sum
        elif cfg.mode == "visible_only":
            warnings.warn(
                "[NON_PAPER_APPROXIMATION] Opacity regularization evaluated only on "
                f"{num_reused}/{num_total} prefiltered Gaussians (missing {num_unseen} unseen). "
                "Do not report this mode as exact Smol-GS Eq. (8).",
                RuntimeWarning,
                stacklevel=2,
            )
            opacity_loss = visible_sum
            num_unseen = 0
        else:
            global_code = _resolve_global_octree_code()
            code_unseen = global_code[unseen_mask] if global_code is not None else None
            unseen_sum = _eval_opacity_sum_chunked(
                model=model,
                xyz=model._xyz[unseen_mask],
                abstract_feature=model._feature[unseen_mask],
                camera_center=viewpoint_camera.camera_center,
                pos_encoding_mode=mode,
                octree_code=code_unseen,
                chunk_size=cfg.chunk_size,
                use_checkpoint=cfg.use_checkpoint,
                validate_binary_code=validate_binary_code,
                penalty=cfg.penalty,
                cap_tau=cfg.cap_tau,
            )
            opacity_loss = visible_sum + unseen_sum

    weighted_opacity_loss = float(cfg.lambda_opacity) * opacity_loss
    return {
        "opacity_loss": opacity_loss,
        "weighted_opacity_loss": weighted_opacity_loss,
        "lambda_opacity": float(cfg.lambda_opacity),
        "penalty": cfg.penalty,
        "cap_tau": float(cfg.cap_tau),
        "num_total": num_total,
        "num_reused_from_render": num_reused,
        "num_computed_unseen": num_unseen,
        "mode": cfg.mode,
        "pos_encoding_mode": mode,
        "chunk_size": cfg.chunk_size,
        "use_checkpoint": cfg.use_checkpoint,
    }


@dataclass
class SmolLossConfig:
    """Loss combination configuration for Step 5.6 (no NLL enabled)."""

    lambda_ssim: float = 0.2
    enable_opacity_reg: bool = False
    opacity_reg: SmolOpacityRegularizationConfig = field(
        default_factory=SmolOpacityRegularizationConfig
    )

    def __post_init__(self) -> None:
        if not (0.0 <= self.lambda_ssim <= 1.0):
            raise ValueError(f"lambda_ssim must be in [0, 1], got {self.lambda_ssim}")


def compute_smol_training_loss(
    rendered_image: torch.Tensor,
    gt_image: torch.Tensor,
    model: Optional[SmolGaussianModel] = None,
    viewpoint_camera: Optional[Any] = None,
    render_pkg: Optional[Dict[str, Any]] = None,
    config: Optional[SmolLossConfig] = None,
    octree_code: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute Smol-GS photometric loss and optional Eq. (8) opacity regularization."""
    cfg = config if config is not None else SmolLossConfig()
    l1_val = l1_loss(rendered_image, gt_image)
    ssim_similarity = ssim(rendered_image, gt_image)
    ssim_loss = 1.0 - ssim_similarity
    recon_loss = (1.0 - float(cfg.lambda_ssim)) * l1_val + float(cfg.lambda_ssim) * ssim_loss

    if not cfg.enable_opacity_reg:
        return {
            "total_loss": recon_loss,
            "recon_loss": recon_loss,
            "l1_loss": l1_val,
            "ssim": ssim_similarity,
            "ssim_loss": ssim_loss,
            "opacity_loss": None,
            "weighted_opacity_loss": None,
            "opacity_reg_info": None,
        }

    if model is None or viewpoint_camera is None:
        raise ValueError(
            "model and viewpoint_camera are required when enable_opacity_reg=True."
        )

    opa_reg_info = compute_opacity_regularization(
        model=model,
        viewpoint_camera=viewpoint_camera,
        render_pkg=render_pkg,
        config=cfg.opacity_reg,
        octree_code=octree_code,
    )
    total_loss = recon_loss + opa_reg_info["weighted_opacity_loss"]

    return {
        "total_loss": total_loss,
        "recon_loss": recon_loss,
        "l1_loss": l1_val,
        "ssim": ssim_similarity,
        "ssim_loss": ssim_loss,
        "opacity_loss": opa_reg_info["opacity_loss"],
        "weighted_opacity_loss": opa_reg_info["weighted_opacity_loss"],
        "opacity_reg_info": opa_reg_info,
    }
