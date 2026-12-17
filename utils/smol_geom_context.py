"""Deterministic Zero-Side-Info Octree Partition, Dual-Shifted Morton 8-NN, and Local Position Context.

Implements the first stage of hash-free explicit geometric context modeling for Geometry-GS:
  1. Zero-side-info density-adaptive octree L0/L1 partition (`l_min=6, l_max=16, T0=12, t_min=2`,
     exact in-cell physical 3D medoid with smallest-Morton tie-breaking).
  2. Deterministic All->All 8-NN retrieval via dual-shifted Morton windows
     (raw 16-bit Morton + 0x5555 17-bit shifted Morton, W=32x2 -> dedup + exclude self ->
     float64 stable Euclidean distance sort Top-8).
  3. Deterministic point-level 13D local geometric descriptor from All->All 8-NN with bounded
     robust median-ratio weighting w_ik ~ 1 / (1 + d_ik / bar_d_i):
       - [0:6]  2nd-order symmetric directional scatter C_i = sum_k w_ik u_ik u_ik^T (upper tri)
       - [6:8]  closed-form rotation-invariant spectral invariants: tr(C_i^2) and 27 * det(C_i)
       - [8:11] 1st-order weighted mean direction u_bar_i = sum_k w_ik u_ik (boundary asymmetry)
       - [11]   scene-relative local density tanh(bar_ell_d_i - log_d_med)
       - [12]   robust trimmed spacing spread tanh(log(d_{i,7} / d_{i,2}))
  4. Lightweight shared 2-layer PositionEncoder (13 -> 2d -> d -> LayerNorm) +
     ContextGS/HAC-plus style 2-layer MLP_0 (d -> 2d -> 14) for per-Gaussian Scale & Rotation
     distribution and adaptive quantization step prediction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.smol_geometry import (
    SmolAABB,
    compute_aabb,
    morton_decode,
    morton_encode,
    quantize_xyz,
)

SHIFT_OFFSET_16: int = 0x5555  # 21845 = 0b0101_0101_0101_0101
DEFAULT_KNN_K: int = 8
DEFAULT_MORTON_WINDOW: int = 32
DEFAULT_OCTREE_DEPTH: int = 16
DEFAULT_OCTREE_L_MIN: int = 6
DEFAULT_OCTREE_L_MAX: int = 16
DEFAULT_OCTREE_T0: int = 12
DEFAULT_OCTREE_T_MIN: int = 2
DEFAULT_POS_HIDDEN_DIM: int = 16
DEFAULT_POS_FEAT_DIM: int = 13
DEFAULT_GEOM_CHUNK_SIZE: int = 16384


@dataclass
class PositionGeometryCache:
    """Deterministic precomputed All->All 8-NN 13D local geometric descriptors, anchors, and L0/L1 mask."""

    num_pts: int
    knn_idx: torch.Tensor  # [N, K] int64 indices into 0..N-1
    pos_feats: torch.Tensor  # [N, 13] float32 strictly bounded in [-1, 1]
    bar_ell_d: torch.Tensor  # [N, 1] float32 median log-spacing anchor
    log_d_med: float
    voxel_step: float
    l0_mask: torch.Tensor  # [N] bool (True = L0 representative, False = L1)
    l0_ratio: float
    is_frozen: bool = False
    built_step: int = -1


@torch.no_grad()
def partition_octree_adaptive(
    canon_morton: torch.Tensor,
    xyz_hat: torch.Tensor,
    t0: int = DEFAULT_OCTREE_T0,
    t_min: int = DEFAULT_OCTREE_T_MIN,
    l_min: int = DEFAULT_OCTREE_L_MIN,
    l_max: int = DEFAULT_OCTREE_L_MAX,
    depth: int = DEFAULT_OCTREE_DEPTH,
) -> Dict[str, Any]:
    """Deterministic zero-side-info density-adaptive octree L0/L1 partition (in-cell medoid).

    Accepts `canon_morton` [N] int64 in ascending order and corresponding `xyz_hat` [N, 3].
    Tie-breaks exact distance sums by smallest canonical Morton index.
    """
    n = int(canon_morton.shape[0])
    dev = canon_morton.device
    if n == 0:
        empty_bool = torch.empty((0,), dtype=torch.bool, device=dev)
        empty_i64 = torch.empty((0,), dtype=torch.int64, device=dev)
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
        return {
            "l0_mask": empty_bool,
            "l0_idx": empty_i64,
            "l1_idx": empty_i64,
            "point_cell_level": empty_i32,
            "point_cell_size": empty_i32,
            "point_cell_rep": empty_i64,
            "l0_ratio": 0.0,
        }

    point_is_l0 = torch.zeros((n,), dtype=torch.bool, device=dev)
    point_cell_level = torch.full((n,), -1, dtype=torch.int32, device=dev)
    point_cell_size = torch.zeros((n,), dtype=torch.int32, device=dev)
    point_cell_rep = torch.full((n,), -1, dtype=torch.int64, device=dev)

    active_idx = torch.arange(n, dtype=torch.int64, device=dev)
    xyz_f64 = xyz_hat.to(torch.float64)

    for lvl in range(int(l_min), int(l_max) + 1):
        if active_idx.numel() == 0:
            break
        shift = int(depth) - lvl
        keys = canon_morton[active_idx] >> (3 * shift)
        _, inv, counts = torch.unique_consecutive(keys, return_inverse=True, return_counts=True)
        stop_vox = (counts <= int(t0)) if lvl < int(l_max) else torch.ones_like(counts, dtype=torch.bool)
        stop_pt = stop_vox[inv]
        if bool(stop_pt.any().item()):
            fin_idx = active_idx[stop_pt]
            fin_vox_raw = inv[stop_pt]
            _, fin_cid, fin_counts = torch.unique_consecutive(
                fin_vox_raw, return_inverse=True, return_counts=True
            )
            num_cells = int(fin_counts.shape[0])
            point_cell_level[fin_idx] = int(lvl)
            point_cell_size[fin_idx] = fin_counts[fin_cid].to(torch.int32)

            cell_offsets = torch.zeros((num_cells + 1,), dtype=torch.int64, device=dev)
            cell_offsets[1:] = torch.cumsum(fin_counts, dim=0)

            valid_cell = fin_counts >= int(t_min)
            if bool(valid_cell.any().item()):
                max_c = int(fin_counts.max().item())
                if max_c == 1 or lvl == int(l_max):
                    best_col = torch.zeros((num_cells,), dtype=torch.int64, device=dev)
                else:
                    # Vectorized exact intra-cell pairwise Euclidean distance sum [C, M, M], M <= t0 (12)
                    rel_pos = torch.arange(fin_idx.shape[0], device=dev) - cell_offsets[fin_cid]
                    coords_pad = torch.zeros((num_cells, max_c, 3), dtype=torch.float64, device=dev)
                    valid_slot = torch.zeros((num_cells, max_c), dtype=torch.bool, device=dev)
                    coords_pad[fin_cid, rel_pos] = xyz_f64[fin_idx]
                    valid_slot[fin_cid, rel_pos] = True
                    diff = coords_pad.unsqueeze(2) - coords_pad.unsqueeze(1)
                    pdist = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(0.0))
                    pdist = torch.where(valid_slot.unsqueeze(1), pdist, torch.zeros_like(pdist))
                    dist_sum = pdist.sum(dim=2)
                    dist_sum = torch.where(valid_slot, dist_sum, torch.full_like(dist_sum, float("inf")))
                    best_col = torch.argmin(dist_sum, dim=1)

                rep_global_all = fin_idx[cell_offsets[:-1] + best_col]
                valid_rep_global = rep_global_all[valid_cell]
                point_is_l0[valid_rep_global] = True

                rep_or_neg1 = torch.where(
                    valid_cell, rep_global_all, torch.full_like(rep_global_all, -1)
                )
                point_cell_rep[fin_idx] = rep_or_neg1[fin_cid]

        active_idx = active_idx[~stop_pt]

    # Guard edge case: if tiny synthetic point cloud had zero L0 points, mark index 0 as L0
    if not bool(point_is_l0.any().item()):
        point_is_l0[0] = True

    l0_idx = torch.nonzero(point_is_l0, as_tuple=False).squeeze(-1)
    l1_idx = torch.nonzero(~point_is_l0, as_tuple=False).squeeze(-1)
    return {
        "l0_mask": point_is_l0,
        "l0_idx": l0_idx,
        "l1_idx": l1_idx,
        "point_cell_level": point_cell_level,
        "point_cell_size": point_cell_size,
        "point_cell_rep": point_cell_rep,
        "l0_ratio": float(l0_idx.numel()) / float(n),
    }


@torch.no_grad()
def _self_window_candidates(
    sorted_order: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """For every original point i in 0..N-1, return `window` original neighbor IDs around i in `sorted_order`."""
    n = int(sorted_order.shape[0])
    dev = sorted_order.device
    w = min(int(window), n)
    inv_pos = torch.empty((n,), dtype=torch.int64, device=dev)
    inv_pos[sorted_order] = torch.arange(n, dtype=torch.int64, device=dev)
    half = w // 2
    start = (inv_pos - half).clamp(min=0, max=max(0, n - w))
    offsets = torch.arange(w, dtype=torch.int64, device=dev).unsqueeze(0)
    win_pos = start.unsqueeze(1) + offsets  # [N, w]
    return sorted_order[win_pos]


@torch.no_grad()
def retrieve_all_neighbors_dual_morton(
    xyz: torch.Tensor,
    morton_codes: torch.Tensor,
    q_coords: torch.Tensor,
    window_each: int = DEFAULT_MORTON_WINDOW,
    k: int = DEFAULT_KNN_K,
    shift_offset: int = SHIFT_OFFSET_16,
    is_morton_sorted: bool = False,
    dist_chunk_size: int = 65536,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic All->All Top-K retrieval (excluding self) via dual-shifted Morton windows.

    Args:
        xyz: [N, 3] physical coordinates (float32 or float64).
        morton_codes: [N] int64 16-bit Morton codes aligned with `xyz`.
        q_coords: [N, 3] int64 quantized grid coordinates in [0, 2^16 - 1].
        window_each: window size per Morton stream (total candidates = 2 * window_each before dedup).
        k: number of nearest neighbors to return (default 8).
        shift_offset: 16-bit coordinate shift constant (default 0x5555).
        is_morton_sorted: True if `morton_codes` is already strictly ascending.
        dist_chunk_size: chunk size for float64 distance sorting to keep peak VRAM modest.

    Returns:
        top_idx: [N, k] int64 neighbor indices (into 0..N-1), ordered ascending by float64 distance.
        top_dist: [N, k] float64 exact physical 3D Euclidean distances.
    """
    n = int(xyz.shape[0])
    dev = xyz.device
    k_int = int(k)
    if n == 0:
        return (
            torch.empty((0, k_int), dtype=torch.int64, device=dev),
            torch.empty((0, k_int), dtype=torch.float64, device=dev),
        )
    if n == 1:
        return (
            torch.zeros((1, k_int), dtype=torch.int64, device=dev),
            torch.zeros((1, k_int), dtype=torch.float64, device=dev),
        )

    # Stream 1: original 16-bit Morton order
    if is_morton_sorted:
        order1 = torch.arange(n, dtype=torch.int64, device=dev)
    else:
        order1 = torch.argsort(morton_codes, stable=True)
    cand1 = _self_window_candidates(order1, window=int(window_each))  # [N, W]

    # Stream 2: 17-bit shifted Morton order (0x5555 shift; 17*3 = 51 bits fits cleanly in int64)
    q_shift = q_coords.to(torch.int64) + int(shift_offset)
    m_shift = morton_encode(q_shift, depth=17)
    order2 = torch.argsort(m_shift, stable=True)
    cand2 = _self_window_candidates(order2, window=int(window_each))  # [N, W]

    cand_all = torch.cat([cand1, cand2], dim=1)  # [N, 2*W]
    xyz_f64 = xyz.to(torch.float64)

    top_idx = torch.empty((n, k_int), dtype=torch.int64, device=dev)
    top_dist = torch.empty((n, k_int), dtype=torch.float64, device=dev)
    k_avail = min(k_int, n - 1)

    chunk = max(1, int(dist_chunk_size))
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        c_sub = cand_all[s:e]  # [B, M]
        c_sorted, _ = torch.sort(c_sub, dim=1)
        is_dup = torch.zeros_like(c_sorted, dtype=torch.bool)
        is_dup[:, 1:] = c_sorted[:, 1:] == c_sorted[:, :-1]
        self_ids = torch.arange(s, e, dtype=torch.int64, device=dev).unsqueeze(1)
        is_invalid = is_dup | (c_sorted == self_ids)

        diff = xyz_f64[c_sorted] - xyz_f64[s:e].unsqueeze(1)  # [B, M, 3]
        dist2 = (diff * diff).sum(dim=-1)
        dist2 = torch.where(is_invalid, torch.full_like(dist2, float("inf")), dist2)

        # Stable sort preserves ascending original index order on exact distance ties
        sort_dist2, sort_pos = torch.sort(dist2, dim=1, descending=False, stable=True)
        chosen_idx = torch.gather(c_sorted, dim=1, index=sort_pos[:, :k_avail])
        chosen_dist = torch.sqrt(sort_dist2[:, :k_avail].clamp_min(0.0))

        if k_avail == k_int:
            top_idx[s:e] = chosen_idx
            top_dist[s:e] = chosen_dist
        else:
            # Tiny synthetic cloud with N <= K: pad trailing slots with farthest valid neighbor
            pad_n = k_int - k_avail
            top_idx[s:e, :k_avail] = chosen_idx
            top_idx[s:e, k_avail:] = chosen_idx[:, -1:].expand(-1, pad_n)
            top_dist[s:e, :k_avail] = chosen_dist
            top_dist[s:e, k_avail:] = chosen_dist[:, -1:].expand(-1, pad_n)

    return top_idx, top_dist


@torch.no_grad()
def build_position_geometry_cache(
    xyz: torch.Tensor,
    aabb: Optional[SmolAABB] = None,
    morton_codes: Optional[torch.Tensor] = None,
    depth: int = DEFAULT_OCTREE_DEPTH,
    k: int = DEFAULT_KNN_K,
    window_each: int = DEFAULT_MORTON_WINDOW,
    is_frozen: bool = False,
    built_step: int = -1,
) -> PositionGeometryCache:
    """Build deterministic All->All 8-NN features, median log-spacing anchor, and L0/L1 mask."""
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must have shape [N, 3], got {tuple(xyz.shape)}.")
    n = int(xyz.shape[0])
    dev = xyz.device
    k_int = int(k)

    if n == 0:
        return PositionGeometryCache(
            num_pts=0,
            knn_idx=torch.empty((0, k_int), dtype=torch.int64, device=dev),
            pos_feats=torch.empty((0, DEFAULT_POS_FEAT_DIM), dtype=torch.float32, device=dev),
            bar_ell_d=torch.empty((0, 1), dtype=torch.float32, device=dev),
            log_d_med=0.0,
            voxel_step=1e-6,
            l0_mask=torch.empty((0,), dtype=torch.bool, device=dev),
            l0_ratio=0.0,
            is_frozen=bool(is_frozen),
            built_step=int(built_step),
        )

    xyz_det = xyz.detach().to(device=dev, dtype=torch.float32)
    resolved_aabb = aabb if aabb is not None else compute_aabb(xyz_det, depth=int(depth))
    extent_max = float((resolved_aabb.xyz_max - resolved_aabb.xyz_min).max().item())
    voxel_step = max(extent_max / float((1 << int(depth)) - 1), 1e-7)

    if morton_codes is not None:
        m_codes = morton_codes.detach().to(device=dev, dtype=torch.int64)
        if m_codes.shape != (n,):
            raise ValueError(f"morton_codes must have shape ({n},), got {tuple(m_codes.shape)}.")
        q_coords = morton_decode(m_codes, depth=int(depth)).to(torch.int64)
        is_sorted = bool((n <= 1) or bool(torch.all(m_codes[1:] >= m_codes[:-1]).item()))
    else:
        q_coords = quantize_xyz(
            xyz_det,
            aabb=resolved_aabb,
            depth=int(depth),
            out_of_bounds="clamp",
        ).to(torch.int64)
        m_codes = morton_encode(q_coords, depth=int(depth)).to(torch.int64)
        is_sorted = bool((n <= 1) or bool(torch.all(m_codes[1:] >= m_codes[:-1]).item()))

    # 1. Deterministic All->All 8-NN retrieval
    knn_idx, raw_dist = retrieve_all_neighbors_dual_morton(
        xyz=xyz_det,
        morton_codes=m_codes,
        q_coords=q_coords,
        window_each=int(window_each),
        k=k_int,
        is_morton_sorted=is_sorted,
    )

    # 2. Dimensionless bounded [-1, 1] 13D point-level local geometric descriptors & median anchor
    xyz_f64 = xyz_det.to(torch.float64)
    safe_dist = raw_dist.clamp_min(float(voxel_step))  # [N, K] float64 >= voxel_step
    log_d = torch.log(safe_dist)  # [N, K] float64

    # Exact median of sorted K distances (for K=8: average of indices 3 and 4)
    mid_lo = (k_int - 1) // 2
    mid_hi = k_int // 2
    bar_ell_d_1d = 0.5 * (log_d[:, mid_lo] + log_d[:, mid_hi])  # [N] float64
    bar_d_1d = torch.exp(bar_ell_d_1d)  # [N] float64 >= voxel_step
    sorted_ell = torch.sort(bar_ell_d_1d, stable=True).values
    log_d_med = float(sorted_ell[n // 2].item())

    feat_density = torch.tanh(bar_ell_d_1d - log_d_med).to(torch.float32)  # (-1, 1)
    idx_lo = 1 if k_int >= 4 else 0
    idx_hi = (k_int - 2) if k_int >= 4 else (k_int - 1)
    feat_spread = torch.tanh((log_d[:, idx_hi] - log_d[:, idx_lo]).clamp_min(0.0)).to(torch.float32)  # [0, 1)

    # Compute 1st/2nd-order directional moments and closed-form spectral invariants in float64 chunks
    pos_feats = torch.empty((n, DEFAULT_POS_FEAT_DIM), dtype=torch.float32, device=dev)
    chunk = 65536
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        diff = xyz_f64[knn_idx[s:e]] - xyz_f64[s:e].unsqueeze(1)  # [B, K, 3]
        rd = raw_dist[s:e]  # [B, K]
        valid = rd > 1e-12
        unit_dir = torch.where(
            valid.unsqueeze(-1),
            diff / rd.clamp_min(1e-12).unsqueeze(-1),
            torch.zeros_like(diff),
        )  # [B, K, 3] float64

        # Bounded robust weighting w_ik ~ I(d_ik > 1e-12) / (1 + d_ik / bar_d_i)
        w_raw = torch.where(
            valid,
            1.0 / (1.0 + rd / bar_d_1d[s:e].unsqueeze(1)),
            torch.zeros_like(rd),
        )
        w_sum = w_raw.sum(dim=1, keepdim=True)
        w = torch.where(
            w_sum > 0.0,
            w_raw / w_sum.clamp_min(1e-12),
            torch.zeros_like(w_raw),
        )  # [B, K] float64

        # 1st-order weighted mean direction (boundary / corner asymmetry) [B, 3]
        u_bar = (w.unsqueeze(-1) * unit_dir).sum(dim=1)

        # 2nd-order symmetric directional scatter matrix C_i = sum_k w_ik u_ik u_ik^T (trace in {0, 1})
        ux = unit_dir[..., 0]
        uy = unit_dir[..., 1]
        uz = unit_dir[..., 2]
        c_xx = (w * (ux * ux)).sum(dim=1)
        c_yy = (w * (uy * uy)).sum(dim=1)
        c_zz = (w * (uz * uz)).sum(dim=1)
        c_xy = (w * (ux * uy)).sum(dim=1)
        c_xz = (w * (ux * uz)).sum(dim=1)
        c_yz = (w * (uy * uz)).sum(dim=1)

        # Closed-form rotation-invariant spectral invariants: tr(C_i^2) and 27 * det(C_i) in [0, 1]
        tr_c2 = (
            c_xx * c_xx
            + c_yy * c_yy
            + c_zz * c_zz
            + 2.0 * (c_xy * c_xy + c_xz * c_xz + c_yz * c_yz)
        ).clamp(0.0, 1.0)
        det_c = (
            c_xx * (c_yy * c_zz - c_yz * c_yz)
            - c_xy * (c_xy * c_zz - c_yz * c_xz)
            + c_xz * (c_xy * c_yz - c_yy * c_xz)
        )
        sphericity = (27.0 * det_c).clamp(0.0, 1.0)

        pos_feats[s:e, 0] = c_xx.to(torch.float32)
        pos_feats[s:e, 1] = c_yy.to(torch.float32)
        pos_feats[s:e, 2] = c_zz.to(torch.float32)
        pos_feats[s:e, 3] = c_xy.to(torch.float32)
        pos_feats[s:e, 4] = c_xz.to(torch.float32)
        pos_feats[s:e, 5] = c_yz.to(torch.float32)
        pos_feats[s:e, 6] = tr_c2.to(torch.float32)
        pos_feats[s:e, 7] = sphericity.to(torch.float32)
        pos_feats[s:e, 8:11] = u_bar.to(torch.float32)
        pos_feats[s:e, 11] = feat_density[s:e]
        pos_feats[s:e, 12] = feat_spread[s:e]

    bar_ell_d = bar_ell_d_1d.to(torch.float32).unsqueeze(-1).contiguous()

    # 3. Deterministic zero-side-info adaptive octree L0/L1 partition
    if is_sorted:
        part = partition_octree_adaptive(
            canon_morton=m_codes,
            xyz_hat=xyz_f64,
            depth=int(depth),
        )
        l0_mask = part["l0_mask"]
        l0_ratio = float(part["l0_ratio"])
    else:
        order_m = torch.argsort(m_codes, stable=True)
        part = partition_octree_adaptive(
            canon_morton=m_codes[order_m],
            xyz_hat=xyz_f64[order_m],
            depth=int(depth),
        )
        l0_mask = torch.zeros((n,), dtype=torch.bool, device=dev)
        l0_mask[order_m] = part["l0_mask"]
        l0_ratio = float(part["l0_ratio"])

    return PositionGeometryCache(
        num_pts=n,
        knn_idx=knn_idx.contiguous(),
        pos_feats=pos_feats.contiguous(),
        bar_ell_d=bar_ell_d,
        log_d_med=log_d_med,
        voxel_step=voxel_step,
        l0_mask=l0_mask.contiguous(),
        l0_ratio=l0_ratio,
        is_frozen=bool(is_frozen),
        built_step=int(built_step),
    )


class SmolLocalPositionEncoder(nn.Module):
    """Shared local geometric position encoder: [B, 13] -> Linear(13->2d) -> ReLU -> Linear(2d->d) -> LayerNorm(d)."""

    def __init__(self, in_dim: int = DEFAULT_POS_FEAT_DIM, hidden_dim: int = DEFAULT_POS_HIDDEN_DIM) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.mid_dim = 2 * self.hidden_dim
        self.fc1 = nn.Linear(self.in_dim, self.mid_dim)
        self.fc2 = nn.Linear(self.mid_dim, self.hidden_dim)
        self.norm = nn.LayerNorm(self.hidden_dim)

    def forward(self, pos_feats: torch.Tensor) -> torch.Tensor:
        # pos_feats: [B, 13] -> [B, d]
        z = F.relu(self.fc1(pos_feats))
        return self.norm(self.fc2(z))


class SmolLocalGeomPredictorMLP0(nn.Module):
    """ContextGS / HAC-plus style 2-layer MLP_0 directly predicting Scale (7D) + Rotation (7D) params.

    Output channels (14D total when rotation_dim=3, or 7D when rotation_dim=0):
      - scaling: [out_mu_s(3), raw_std_s(3), raw_q_s(1)]  (with scaling_mean = bar_ell_d + out_mu_s)
      - rotation (when rotation_dim=3): [mu_r(3), raw_std_r(3), raw_q_r(1)]
    Final layer is zero-initialized so training starts cleanly from bar_ell_d / 0 mean and q_base steps.
    """

    def __init__(self, hidden_dim: int = DEFAULT_POS_HIDDEN_DIM, rotation_dim: int = 3) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rotation_dim = int(rotation_dim)
        if self.rotation_dim not in (0, 3):
            raise ValueError(f"rotation_dim must be 0 or 3, got {self.rotation_dim}.")
        # Scale: mu(3) + std(3) + q(1) = 7; Rotation: mu(3) + std(3) + q(1) = 7
        self.out_dim = 7 + (7 if self.rotation_dim == 3 else 0)
        self.fc1 = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)
        self.fc2 = nn.Linear(2 * self.hidden_dim, self.out_dim)
        self._init_zero_output()

    @torch.no_grad()
    def _init_zero_output(self) -> None:
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h_pos: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(h_pos)))
