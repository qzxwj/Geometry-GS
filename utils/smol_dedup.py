#
# Smol-GS Voxel Conflict Analysis, Deterministic Deduplication, Morton Sorting,
# and Non-Destructive Geometry Compression Snapshot (Step 4.5)
#
# Operates strictly in read-only / snapshot mode without mutating the live
# training model's parameters or optimizer state.
#

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from utils.smol_geometry import (
    DEFAULT_OCTREE_DEPTH,
    SmolAABB,
    _validate_depth,
    _validate_xyz_tensor,
    compute_aabb,
    dequantize_xyz,
    morton_decode,
    morton_encode,
    morton_to_binary,
    quantize_xyz,
    validate_geometry_metadata,
)

SUPPORTED_DEDUP_POLICIES = ("first", "nearest_center")


@dataclass(frozen=True)
class VoxelConflictStats:
    """Summary statistics of voxel occupancy and collisions at octree depth R."""

    num_original: int
    num_unique_voxels: int
    num_duplicate_gaussians: int
    collision_ratio: float
    num_colliding_voxels: int
    max_collision_count: int
    voxel_occupancy_histogram: Dict[int, int]
    depth: int


@dataclass
class VoxelDeduplicationResult:
    """Unified index mappings and statistics for voxel conflict deduplication."""

    keep_indices: torch.Tensor
    removed_indices: torch.Tensor
    unique_morton_codes: torch.Tensor
    sorted_keep_indices: torch.Tensor
    original_to_voxel_mapping: torch.Tensor
    inverse_mapping: torch.Tensor
    keep_to_sorted_perm: torch.Tensor
    morton_sort_order: torch.Tensor
    keep_mask: torch.Tensor
    unique_voxel_indices: torch.Tensor
    voxel_counts: torch.Tensor
    policy: str
    stats: VoxelConflictStats


@dataclass
class SmolGeometrySnapshot:
    """Non-destructive geometry compression snapshot aligned in canonical Morton order."""

    aabb: SmolAABB
    depth: int
    voxel_indices: torch.Tensor
    quantized_xyz: torch.Tensor
    morton_codes: torch.Tensor
    octree_code: torch.Tensor
    abstract_feature: torch.Tensor
    scaling_controller_raw: torch.Tensor
    scaling_controller: torch.Tensor
    dedup_result: VoxelDeduplicationResult
    metadata: Dict[str, Any]


def _compute_conflict_stats_from_counts(
    voxel_counts: torch.Tensor,
    num_original: int,
    depth: int,
) -> VoxelConflictStats:
    num_unique = int(voxel_counts.shape[0])
    num_duplicates = int(num_original - num_unique)
    collision_ratio = float(num_duplicates / num_original) if num_original > 0 else 0.0
    if num_unique == 0:
        return VoxelConflictStats(
            num_original=0,
            num_unique_voxels=0,
            num_duplicate_gaussians=0,
            collision_ratio=0.0,
            num_colliding_voxels=0,
            max_collision_count=0,
            voxel_occupancy_histogram={},
            depth=int(depth),
        )

    max_count = int(voxel_counts.max().item())
    num_colliding = int((voxel_counts > 1).sum().item())
    uniq_occ, occ_freq = torch.unique(voxel_counts, sorted=True, return_counts=True)
    hist = {int(k): int(v) for k, v in zip(uniq_occ.tolist(), occ_freq.tolist())}
    return VoxelConflictStats(
        num_original=int(num_original),
        num_unique_voxels=num_unique,
        num_duplicate_gaussians=num_duplicates,
        collision_ratio=collision_ratio,
        num_colliding_voxels=num_colliding,
        max_collision_count=max_count,
        voxel_occupancy_histogram=hist,
        depth=int(depth),
    )


@torch.no_grad()
def analyze_voxel_conflicts(
    xyz: torch.Tensor,
    aabb: Optional[SmolAABB] = None,
    depth: Optional[int] = None,
    out_of_bounds: str = "raise",
    validate_inputs: bool = True,
) -> Dict[str, Any]:
    """Analyze voxel occupancy and collisions over [N, 3] continuous coordinates."""
    _validate_xyz_tensor(xyz, name="xyz")
    if xyz.shape[0] == 0:
        raise ValueError("Cannot analyze voxel conflicts on empty coordinates (N=0).")

    resolved_depth = (
        aabb.depth if depth is None and aabb is not None else (DEFAULT_OCTREE_DEPTH if depth is None else int(depth))
    )
    _validate_depth(resolved_depth)
    if aabb is None:
        active_aabb = compute_aabb(xyz.detach(), depth=resolved_depth, is_frozen=True)
    else:
        validate_geometry_metadata(aabb, depth=resolved_depth)
        active_aabb = aabb.to(device=xyz.device, dtype=torch.float32)

    voxel_indices = quantize_xyz(
        xyz=xyz.detach(),
        aabb=active_aabb,
        depth=resolved_depth,
        out_of_bounds=out_of_bounds,
        index_dtype=torch.int64,
        validate_inputs=validate_inputs,
    )
    morton_codes = morton_encode(voxel_indices, depth=resolved_depth, validate_inputs=False)
    sorted_morton = torch.sort(morton_codes, stable=True).values
    is_start = torch.ones(sorted_morton.shape[0], dtype=torch.bool, device=xyz.device)
    if sorted_morton.shape[0] > 1:
        is_start[1:] = sorted_morton[1:] != sorted_morton[:-1]
    group_ids = torch.cumsum(is_start.to(torch.int64), dim=0) - 1
    num_unique = int(group_ids[-1].item()) + 1
    voxel_counts = torch.zeros(num_unique, dtype=torch.int64, device=xyz.device)
    voxel_counts.scatter_add_(0, group_ids, torch.ones_like(group_ids))
    stats = _compute_conflict_stats_from_counts(voxel_counts, xyz.shape[0], resolved_depth)
    return {
        "aabb": active_aabb,
        "voxel_indices": voxel_indices,
        "morton_codes": morton_codes,
        "stats": stats,
    }


@torch.no_grad()
def deduplicate_voxels(
    xyz: torch.Tensor,
    aabb: Optional[SmolAABB] = None,
    depth: Optional[int] = None,
    policy: str = "first",
    out_of_bounds: str = "raise",
    validate_inputs: bool = True,
) -> VoxelDeduplicationResult:
    """Deterministically deduplicate Gaussians falling into the same finest-level voxel.

    Policies (engineering baselines; Smol-GS v3 does not specify a tie-breaking rule):
      - 'first': keep the Gaussian with the smallest original index per voxel.
      - 'nearest_center': keep the Gaussian closest to the voxel center xyz_hat
        (in float64 squared Euclidean distance), breaking exact ties by smallest
        original index.
    """
    if policy not in SUPPORTED_DEDUP_POLICIES:
        raise ValueError(
            f"Unsupported dedup policy {policy!r}; expected one of {SUPPORTED_DEDUP_POLICIES}."
        )
    _validate_xyz_tensor(xyz, name="xyz")
    if xyz.shape[0] == 0:
        raise ValueError("Cannot deduplicate empty coordinates (N=0).")

    resolved_depth = (
        aabb.depth if depth is None and aabb is not None else (DEFAULT_OCTREE_DEPTH if depth is None else int(depth))
    )
    _validate_depth(resolved_depth)
    if aabb is None:
        active_aabb = compute_aabb(xyz.detach(), depth=resolved_depth, is_frozen=True)
    else:
        validate_geometry_metadata(aabb, depth=resolved_depth)
        active_aabb = aabb.to(device=xyz.device, dtype=torch.float32)

    xyz_det = xyz.detach()
    voxel_indices = quantize_xyz(
        xyz=xyz_det,
        aabb=active_aabb,
        depth=resolved_depth,
        out_of_bounds=out_of_bounds,
        index_dtype=torch.int64,
        validate_inputs=validate_inputs,
    )
    morton_codes = morton_encode(voxel_indices, depth=resolved_depth, validate_inputs=False)
    num_total = int(xyz_det.shape[0])
    dev = xyz_det.device

    if policy == "first":
        morton_sort_order = torch.argsort(morton_codes, stable=True)
    else:
        # 'nearest_center': two-pass stable radix sort by (morton_code, dist2, orig_idx)
        centers_f64 = dequantize_xyz(
            voxel_indices,
            active_aabb,
            depth=resolved_depth,
            compute_dtype=torch.float64,
            output_dtype=torch.float64,
            validate_inputs=False,
        )
        diff_f64 = xyz_det.to(torch.float64) - centers_f64
        dist2 = torch.sum(diff_f64 * diff_f64, dim=1)
        order_by_dist = torch.argsort(dist2, stable=True)
        morton_reordered = morton_codes[order_by_dist]
        sub_order = torch.argsort(morton_reordered, stable=True)
        morton_sort_order = order_by_dist[sub_order]

    sorted_morton = morton_codes[morton_sort_order]
    is_group_start = torch.ones(num_total, dtype=torch.bool, device=dev)
    if num_total > 1:
        is_group_start[1:] = sorted_morton[1:] != sorted_morton[:-1]

    unique_morton_codes = sorted_morton[is_group_start]
    sorted_keep_indices = morton_sort_order[is_group_start]

    sorted_group_ids = torch.cumsum(is_group_start.to(torch.int64), dim=0) - 1
    num_unique = int(unique_morton_codes.shape[0])
    voxel_counts = torch.zeros(num_unique, dtype=torch.int64, device=dev)
    voxel_counts.scatter_add_(0, sorted_group_ids, torch.ones_like(sorted_group_ids))

    original_to_voxel_mapping = torch.empty(num_total, dtype=torch.int64, device=dev)
    original_to_voxel_mapping[morton_sort_order] = sorted_group_ids

    keep_indices, sort_of_kept = torch.sort(sorted_keep_indices)
    keep_to_sorted_perm = torch.argsort(sort_of_kept)

    keep_mask = torch.zeros(num_total, dtype=torch.bool, device=dev)
    keep_mask[keep_indices] = True
    removed_indices = torch.nonzero(~keep_mask, as_tuple=False).squeeze(1)

    unique_voxel_indices = morton_decode(
        unique_morton_codes, depth=resolved_depth, index_dtype=torch.int64, validate_inputs=False
    )
    stats = _compute_conflict_stats_from_counts(voxel_counts, num_total, resolved_depth)

    return VoxelDeduplicationResult(
        keep_indices=keep_indices,
        removed_indices=removed_indices,
        unique_morton_codes=unique_morton_codes,
        sorted_keep_indices=sorted_keep_indices,
        original_to_voxel_mapping=original_to_voxel_mapping,
        inverse_mapping=original_to_voxel_mapping,
        keep_to_sorted_perm=keep_to_sorted_perm,
        morton_sort_order=morton_sort_order,
        keep_mask=keep_mask,
        unique_voxel_indices=unique_voxel_indices,
        voxel_counts=voxel_counts,
        policy=policy,
        stats=stats,
    )


@torch.no_grad()
def build_geometry_compression_snapshot(
    model: Any,
    depth: Optional[int] = None,
    policy: str = "first",
    aabb: Optional[SmolAABB] = None,
    out_of_bounds: str = "raise",
    validate_inputs: bool = True,
) -> SmolGeometrySnapshot:
    """Build a non-destructive geometry compression snapshot from a SmolGaussianModel.

    All per-Gaussian tensors (_xyz, _feature, _scaling_controller) are sliced and
    ordered using the single unified sorted_keep_indices (canonical Morton ascending).
    The source model's parameters, Gaussian count, and optimizer state remain untouched.
    """
    if model.num_gaussians == 0:
        raise ValueError("Cannot build geometry compression snapshot from an empty model (N=0).")

    resolved_depth = int(model.octree_depth if depth is None else depth)
    _validate_depth(resolved_depth)

    xyz_src = model._xyz.detach()
    feat_src = model._feature.detach()
    s_ctrl_raw_src = model._scaling_controller.detach()

    if aabb is None:
        frozen_aabb = compute_aabb(xyz_src, depth=resolved_depth, is_frozen=True)
    else:
        validate_geometry_metadata(aabb, depth=resolved_depth)
        frozen_aabb = aabb.to(device=xyz_src.device, dtype=torch.float32).freeze()

    dedup = deduplicate_voxels(
        xyz=xyz_src,
        aabb=frozen_aabb,
        depth=resolved_depth,
        policy=policy,
        out_of_bounds=out_of_bounds,
        validate_inputs=validate_inputs,
    )

    idx = dedup.sorted_keep_indices
    quantized_xyz = dequantize_xyz(
        dedup.unique_voxel_indices,
        frozen_aabb,
        depth=resolved_depth,
        output_dtype=torch.float32,
        validate_inputs=False,
    )
    octree_code = morton_to_binary(
        dedup.unique_morton_codes,
        depth=resolved_depth,
        dtype=feat_src.dtype,
        validate_inputs=False,
    )

    feat_kept = feat_src[idx].clone()
    scale_raw_kept = s_ctrl_raw_src[idx].clone()
    if hasattr(model, "activate_scaling_raw"):
        scale_kept = model.activate_scaling_raw(
            scale_raw_kept, clamp_deltas_nonneg=True, check_finite=False
        )
    else:
        scale_kept = model.scaling_activation(scale_raw_kept)

    scale_param_mode = str(getattr(model, "scale_param_mode", "unordered_log"))
    metadata = {
        "feat_dim": int(model.feat_dim),
        "octree_depth": resolved_depth,
        "octree_code_dim": 3 * resolved_depth,
        "octree_embedding_dim": int(model.octree_embedding_dim),
        "dedup_policy": str(policy),
        "canonical_order": "morton_ascending",
        "num_original": int(dedup.stats.num_original),
        "num_unique": int(dedup.stats.num_unique_voxels),
        "num_removed": int(dedup.stats.num_duplicate_gaussians),
        "collision_ratio": float(dedup.stats.collision_ratio),
        "scaling_controller_parameterization": (
            "canonical_ordered_l1_d12_d23"
            if scale_param_mode == "canonical_ordered"
            else "log_space_exp"
        ),
        "scale_param_mode": scale_param_mode,
        "source_positional_encoding": str(getattr(model, "positional_encoding", "none")),
    }

    return SmolGeometrySnapshot(
        aabb=frozen_aabb,
        depth=resolved_depth,
        voxel_indices=dedup.unique_voxel_indices.clone(),
        quantized_xyz=quantized_xyz,
        morton_codes=dedup.unique_morton_codes.clone(),
        octree_code=octree_code,
        abstract_feature=feat_kept,
        scaling_controller_raw=scale_raw_kept,
        scaling_controller=scale_kept,
        dedup_result=dedup,
        metadata=metadata,
    )
