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
import os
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
DEFAULT_HIER_L0_T0: int = 24
DEFAULT_HIER_L0_T_MIN: int = 3
DEFAULT_HIER_MID_T0: int = 8
DEFAULT_HIER_MID_T_MIN: int = 1
DEFAULT_CROSS_K: int = 8
DEFAULT_MAHA_METRIC_DIM: int = 4
DEFAULT_MAHA_EPS: float = 0.05
DEFAULT_MAHA_TAU_INIT: float = 0.7
SUPPORTED_CROSS_ATTN_MODES = ("maha_kernel", "fixed_dist")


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


@dataclass
class CrossLayerEdgeCache:
    """Deterministic static pure-position pairwise metrics for Bidirectional Mahalanobis Kernel context."""

    num_queries: int
    num_refs: int
    k: int
    nbr_ref_local_idx: torch.Tensor  # [M, k] int64 indices into 0..R-1 (ref pool)
    log_one_plus_d_ratio: torch.Tensor  # [M, k] float32 D_iso = log(1 + d_ij / bar_d_i) >= 0
    d_qry_maha: torch.Tensor  # [M, k] float32 D_qry = 0.5*log(1 + (d_ij/bar_d_i)^2 u_ij^T (C_i + eps I)^{-1} u_ij) >= 0


@dataclass
class HierPositionGeometryCache:
    """Deterministic 3-level adaptive octree partition + All->All 13D cache + L1->L0 / L2->L01 cross caches."""

    pos_cache: PositionGeometryCache
    xyz: torch.Tensor  # [N, 3] float32 detached canonical coordinates
    l0_idx: torch.Tensor  # [N0] int64 ascending canonical indices
    l1_idx: torch.Tensor  # [N1] int64 ascending canonical indices
    l2_idx: torch.Tensor  # [N2] int64 ascending canonical indices
    l01_idx: torch.Tensor  # [N0+N1] int64 = cat([l0_idx, l1_idx])
    l0_mask: torch.Tensor  # [N] bool
    l1_mask: torch.Tensor  # [N] bool
    l2_mask: torch.Tensor  # [N] bool
    l0_ratio: float
    l1_ratio: float
    l2_ratio: float
    l1_to_l0: CrossLayerEdgeCache
    l2_to_l01: CrossLayerEdgeCache
    cross_k: int
    is_frozen: bool = False
    built_step: int = -1
    _pca_q_loc: Optional[torch.Tensor] = None
    _pca_coh_n: Optional[torch.Tensor] = None
    _pca_coh_t: Optional[torch.Tensor] = None
    _perm_cache: Optional[Tuple[torch.Tensor, ...]] = None

    @property
    def num_pts(self) -> int:
        return int(self.pos_cache.num_pts)

    @property
    def pos_feats(self) -> torch.Tensor:
        return self.pos_cache.pos_feats

    @property
    def bar_ell_d(self) -> torch.Tensor:
        return self.pos_cache.bar_ell_d

    @property
    def log_d_med(self) -> float:
        return float(self.pos_cache.log_d_med)

    @property
    def voxel_step(self) -> float:
        return float(self.pos_cache.voxel_step)

    @torch.no_grad()
    def get_pca_local_frames(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lazily compute and cache static per-point PCA local frames (q_loc, coh_n, coh_t) for all N points."""
        if self._pca_q_loc is None or self._pca_coh_n is None or self._pca_coh_t is None:
            q_loc, _, coh_n, coh_t = compute_pca_local_frames(self.pos_feats[:, 0:6])
            self._pca_q_loc = q_loc
            self._pca_coh_n = coh_n
            self._pca_coh_t = coh_t
        return self._pca_q_loc, self._pca_coh_n, self._pca_coh_t

    @torch.no_grad()
    def get_perm_cache(self, include_pca: bool = True) -> Tuple[torch.Tensor, ...]:
        """Lazily build and cache level-ordered (L0|L1|L2) permutation, inverse permutation, and contiguous static views."""
        if self._perm_cache is None or (include_pca and len(self._perm_cache) < 10):
            n = int(self.num_pts)
            dev = self.l0_idx.device
            perm = torch.cat((self.l0_idx, self.l1_idx, self.l2_idx), dim=0).contiguous()
            inv_perm = torch.empty_like(perm)
            if n > 0:
                inv_perm[perm] = torch.arange(n, dtype=torch.int64, device=dev)
            pos_feats_p = self.pos_feats[perm].contiguous()
            bar_ell_p = self.bar_ell_d[perm].contiguous()
            xyz_p = self.xyz[perm].contiguous()
            if include_pca:
                pca_q, pca_cn, pca_ct = self.get_pca_local_frames()
                pca_q0 = pca_q[self.l0_idx].contiguous()
                pca_cn0 = pca_cn[self.l0_idx].contiguous()
                pca_ct0 = pca_ct[self.l0_idx].contiguous()
                pca_q1 = pca_q[self.l1_idx].contiguous()
                pca_q2 = pca_q[self.l2_idx].contiguous()
                self._perm_cache = (
                    perm,
                    inv_perm,
                    pos_feats_p,
                    bar_ell_p,
                    xyz_p,
                    pca_q0,
                    pca_cn0,
                    pca_ct0,
                    pca_q1,
                    pca_q2,
                )
            else:
                self._perm_cache = (perm, inv_perm, pos_feats_p, bar_ell_p, xyz_p)
        return self._perm_cache


@torch.no_grad()
def partition_octree_3level(
    canon_morton: torch.Tensor,
    xyz_hat: torch.Tensor,
    l0_t0: int = DEFAULT_HIER_L0_T0,
    l0_t_min: int = DEFAULT_HIER_L0_T_MIN,
    mid_t0: int = DEFAULT_HIER_MID_T0,
    mid_t_min: int = DEFAULT_HIER_MID_T_MIN,
    l_min: int = DEFAULT_OCTREE_L_MIN,
    l_max: int = DEFAULT_OCTREE_L_MAX,
    depth: int = DEFAULT_OCTREE_DEPTH,
) -> Dict[str, Any]:
    """Deterministic zero-side-info 3-level mutually-exclusive adaptive octree partition.

    - L0 (~10%): coarse representatives (T0=24, t_min=3)
    - L1 (~25%): mid representatives (T0=8, t_min=1) minus L0
    - L2 (~65%): remaining points
    """
    n = int(canon_morton.shape[0])
    dev = canon_morton.device
    if n == 0:
        empty_b = torch.zeros((0,), dtype=torch.bool, device=dev)
        empty_i = torch.empty((0,), dtype=torch.int64, device=dev)
        return {
            "l0_mask": empty_b,
            "l1_mask": empty_b,
            "l2_mask": empty_b,
            "l0_idx": empty_i,
            "l1_idx": empty_i,
            "l2_idx": empty_i,
            "l01_idx": empty_i,
            "l0_ratio": 0.0,
            "l1_ratio": 0.0,
            "l2_ratio": 0.0,
        }

    p_l0 = partition_octree_adaptive(
        canon_morton=canon_morton,
        xyz_hat=xyz_hat,
        t0=int(l0_t0),
        t_min=int(l0_t_min),
        l_min=int(l_min),
        l_max=int(l_max),
        depth=int(depth),
    )
    p_mid = partition_octree_adaptive(
        canon_morton=canon_morton,
        xyz_hat=xyz_hat,
        t0=int(mid_t0),
        t_min=int(mid_t_min),
        l_min=int(l_min),
        l_max=int(l_max),
        depth=int(depth),
    )
    l0_mask = p_l0["l0_mask"].clone()
    if not bool(l0_mask.any().item()):
        # Tiny synthetic point cloud safeguard: guarantee non-empty L0 pool
        l0_mask[0] = True
    mid_mask = p_mid["l0_mask"]
    l01_mask = l0_mask | mid_mask
    l1_mask = l01_mask & (~l0_mask)
    l2_mask = ~l01_mask

    l0_idx = torch.nonzero(l0_mask, as_tuple=False).squeeze(-1)
    l1_idx = torch.nonzero(l1_mask, as_tuple=False).squeeze(-1)
    l2_idx = torch.nonzero(l2_mask, as_tuple=False).squeeze(-1)
    l01_idx = torch.cat([l0_idx, l1_idx], dim=0)
    return {
        "l0_mask": l0_mask,
        "l1_mask": l1_mask,
        "l2_mask": l2_mask,
        "l0_idx": l0_idx,
        "l1_idx": l1_idx,
        "l2_idx": l2_idx,
        "l01_idx": l01_idx,
        "l0_ratio": float(l0_idx.numel()) / float(n),
        "l1_ratio": float(l1_idx.numel()) / float(n),
        "l2_ratio": float(l2_idx.numel()) / float(n),
    }


@torch.no_grad()
def _cross_window_candidates(
    ref_codes_sorted: torch.Tensor,
    ref_order: torch.Tensor,
    query_codes: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """For each query code, gather `window` local indices into ref pool (0..R-1) via searchsorted."""
    r = int(ref_codes_sorted.shape[0])
    dev = ref_codes_sorted.device
    w = min(int(window), r)
    pos = torch.searchsorted(ref_codes_sorted, query_codes, side="left")
    half = w // 2
    start = (pos - half).clamp(min=0, max=max(0, r - w))
    offsets = torch.arange(w, dtype=torch.int64, device=dev).unsqueeze(0)
    win_pos = start.unsqueeze(1) + offsets  # [M, w]
    return ref_order[win_pos]  # [M, w] in 0..R-1


@torch.no_grad()
def retrieve_cross_layer_neighbors_dual_morton(
    xyz: torch.Tensor,
    morton_codes: torch.Tensor,
    q_coords: torch.Tensor,
    q_idx: torch.Tensor,
    ref_idx: torch.Tensor,
    window_each: int = DEFAULT_MORTON_WINDOW,
    k: int = DEFAULT_CROSS_K,
    shift_offset: int = SHIFT_OFFSET_16,
    dist_chunk_size: int = 32768,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic cross-layer Top-K retrieval (q_idx -> ref_idx) via dual-shifted Morton windows.

    Returns:
        top_ref_local_idx: [M, k] int64 indices into 0..R-1 (indexing `ref_idx`).
        top_dist: [M, k] float64 exact physical 3D Euclidean distances.
    """
    m = int(q_idx.numel())
    r = int(ref_idx.numel())
    dev = xyz.device
    k_int = int(k)
    if m == 0 or r == 0:
        return (
            torch.empty((m, k_int), dtype=torch.int64, device=dev),
            torch.empty((m, k_int), dtype=torch.float64, device=dev),
        )

    eff_window = max(int(window_each), 2 * k_int)

    # Stream 1: original 16-bit Morton order on ref pool
    ref_m1 = morton_codes[ref_idx]
    order1 = torch.argsort(ref_m1, stable=True)
    ref_m1_sorted = ref_m1[order1]
    cand1 = _cross_window_candidates(ref_m1_sorted, order1, morton_codes[q_idx], window=eff_window)

    # Stream 2: 17-bit shifted Morton order on ref pool
    q_shift = q_coords.to(torch.int64) + int(shift_offset)
    m_shift = morton_encode(q_shift, depth=17)
    ref_m2 = m_shift[ref_idx]
    order2 = torch.argsort(ref_m2, stable=True)
    ref_m2_sorted = ref_m2[order2]
    cand2 = _cross_window_candidates(ref_m2_sorted, order2, m_shift[q_idx], window=eff_window)

    cand_all = torch.cat([cand1, cand2], dim=1)  # [M, 2*W] in 0..R-1
    xyz_f64 = xyz.to(torch.float64)
    ref_xyz_f64 = xyz_f64[ref_idx]  # [R, 3]
    q_xyz_f64 = xyz_f64[q_idx]  # [M, 3]

    top_idx = torch.empty((m, k_int), dtype=torch.int64, device=dev)
    top_dist = torch.empty((m, k_int), dtype=torch.float64, device=dev)
    k_avail = min(k_int, r)

    chunk = max(1, int(dist_chunk_size))
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        c_sub = cand_all[s:e]  # [B, C]
        c_sorted, _ = torch.sort(c_sub, dim=1)
        is_dup = torch.zeros_like(c_sorted, dtype=torch.bool)
        is_dup[:, 1:] = c_sorted[:, 1:] == c_sorted[:, :-1]

        diff = ref_xyz_f64[c_sorted] - q_xyz_f64[s:e].unsqueeze(1)  # [B, C, 3]
        dist2 = (diff * diff).sum(dim=-1)
        dist2 = torch.where(is_dup, torch.full_like(dist2, float("inf")), dist2)

        sort_dist2, sort_pos = torch.sort(dist2, dim=1, descending=False, stable=True)
        chosen_idx = torch.gather(c_sorted, dim=1, index=sort_pos[:, :k_avail])
        chosen_dist = torch.sqrt(sort_dist2[:, :k_avail].clamp_min(0.0))

        # Guard if deduped candidates < k_avail (only possible on tiny synthetic clouds)
        bad_slot = ~torch.isfinite(sort_dist2[:, :k_avail])
        if bool(bad_slot.any().item()):
            chosen_idx = torch.where(bad_slot, chosen_idx[:, 0:1].expand_as(chosen_idx), chosen_idx)
            chosen_dist = torch.where(bad_slot, chosen_dist[:, 0:1].expand_as(chosen_dist), chosen_dist)

        if k_avail == k_int:
            top_idx[s:e] = chosen_idx
            top_dist[s:e] = chosen_dist
        else:
            pad_n = k_int - k_avail
            top_idx[s:e, :k_avail] = chosen_idx
            top_idx[s:e, k_avail:] = chosen_idx[:, -1:].expand(-1, pad_n)
            top_dist[s:e, :k_avail] = chosen_dist
            top_dist[s:e, k_avail:] = chosen_dist[:, -1:].expand(-1, pad_n)

    return top_idx, top_dist


@torch.no_grad()
def _build_cross_layer_edge_cache(
    xyz_f64: torch.Tensor,
    pos_feats: torch.Tensor,
    bar_ell_d_1d: torch.Tensor,
    morton_codes: torch.Tensor,
    q_coords: torch.Tensor,
    q_idx: torch.Tensor,
    ref_idx: torch.Tensor,
    cross_k: int,
    window_each: int,
) -> CrossLayerEdgeCache:
    """Build deterministic static pairwise pure-position metrics (D_iso, D_qry) for GMKC."""
    m = int(q_idx.numel())
    r = int(ref_idx.numel())
    k_int = int(cross_k)
    dev = xyz_f64.device
    if m == 0 or r == 0:
        return CrossLayerEdgeCache(
            num_queries=m,
            num_refs=r,
            k=k_int,
            nbr_ref_local_idx=torch.empty((m, k_int), dtype=torch.int64, device=dev),
            log_one_plus_d_ratio=torch.empty((m, k_int), dtype=torch.float32, device=dev),
            d_qry_maha=torch.empty((m, k_int), dtype=torch.float32, device=dev),
        )

    nbr_local, raw_dist = retrieve_cross_layer_neighbors_dual_morton(
        xyz=xyz_f64,
        morton_codes=morton_codes,
        q_coords=q_coords,
        q_idx=q_idx,
        ref_idx=ref_idx,
        window_each=int(window_each),
        k=k_int,
    )

    ref_xyz_f64 = xyz_f64[ref_idx]
    q_xyz_f64 = xyz_f64[q_idx]
    q_bar_d = torch.exp(bar_ell_d_1d[q_idx].unsqueeze(1))  # [M, 1] float64 >= voxel_step
    q_c6 = pos_feats[q_idx, 0:6].to(torch.float64)  # [M, 6]

    log_one_plus_d = torch.empty((m, k_int), dtype=torch.float32, device=dev)
    d_qry_maha = torch.empty((m, k_int), dtype=torch.float32, device=dev)

    chunk = 32768
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        b_cnt = e - s
        rd = raw_dist[s:e]  # [B, k] float64
        bd = q_bar_d[s:e]  # [B, 1] float64

        diff = ref_xyz_f64[nbr_local[s:e]] - q_xyz_f64[s:e].unsqueeze(1)  # [B, k, 3]
        valid = rd > 1e-12
        u = torch.where(
            valid.unsqueeze(-1),
            diff / rd.clamp_min(1e-12).unsqueeze(-1),
            torch.zeros_like(diff),
        )  # [B, k, 3] float64

        c_sub = q_c6[s:e]  # [B, 6]
        c_mat = torch.empty((b_cnt, 3, 3), dtype=torch.float64, device=dev)
        c_mat[:, 0, 0] = c_sub[:, 0]
        c_mat[:, 1, 1] = c_sub[:, 1]
        c_mat[:, 2, 2] = c_sub[:, 2]
        c_mat[:, 0, 1] = c_mat[:, 1, 0] = c_sub[:, 3]
        c_mat[:, 0, 2] = c_mat[:, 2, 0] = c_sub[:, 4]
        c_mat[:, 1, 2] = c_mat[:, 2, 1] = c_sub[:, 5]

        evals, evecs = eigh_sym3x3_deterministic(c_mat)  # [B, 3], [B, 3, 3] f64
        # Explicit elementwise projection (100% deterministic & chunk-invariant)
        proj = (u.unsqueeze(-1) * evecs.unsqueeze(1)).sum(dim=2)  # [B, k, 3] f64
        quad = (proj * proj / (evals.clamp_min(0.0) + float(DEFAULT_MAHA_EPS)).unsqueeze(1)).sum(dim=-1)  # [B, k]

        d_ratio = (rd / bd).clamp_min(0.0)  # [B, k] f64
        log_one_plus_d[s:e] = torch.log1p(d_ratio).to(torch.float32)
        d_qry_maha[s:e] = (0.5 * torch.log1p((d_ratio * d_ratio * quad).clamp_min(0.0))).to(torch.float32)

    return CrossLayerEdgeCache(
        num_queries=m,
        num_refs=r,
        k=k_int,
        nbr_ref_local_idx=nbr_local.contiguous(),
        log_one_plus_d_ratio=log_one_plus_d.contiguous(),
        d_qry_maha=d_qry_maha.contiguous(),
    )


@torch.no_grad()
def build_hier_position_geometry_cache(
    xyz: torch.Tensor,
    aabb: Optional[SmolAABB] = None,
    morton_codes: Optional[torch.Tensor] = None,
    depth: int = DEFAULT_OCTREE_DEPTH,
    k: int = DEFAULT_KNN_K,
    cross_k: int = DEFAULT_CROSS_K,
    window_each: int = DEFAULT_MORTON_WINDOW,
    is_frozen: bool = False,
    built_step: int = -1,
) -> HierPositionGeometryCache:
    """Build deterministic 3-level adaptive octree + All->All 13D cache + L1->L0 & L2->L01 cross caches."""
    pos_cache = build_position_geometry_cache(
        xyz=xyz,
        aabb=aabb,
        morton_codes=morton_codes,
        depth=int(depth),
        k=int(k),
        window_each=int(window_each),
        is_frozen=bool(is_frozen),
        built_step=int(built_step),
    )
    n = int(pos_cache.num_pts)
    dev = xyz.device
    ck = int(cross_k)
    if n == 0:
        empty_b = torch.zeros((0,), dtype=torch.bool, device=dev)
        empty_i = torch.empty((0,), dtype=torch.int64, device=dev)
        empty_edge = CrossLayerEdgeCache(
            num_queries=0,
            num_refs=0,
            k=ck,
            nbr_ref_local_idx=torch.empty((0, ck), dtype=torch.int64, device=dev),
            log_one_plus_d_ratio=torch.empty((0, ck), dtype=torch.float32, device=dev),
            d_qry_maha=torch.empty((0, ck), dtype=torch.float32, device=dev),
        )
        return HierPositionGeometryCache(
            pos_cache=pos_cache,
            xyz=torch.empty((0, 3), dtype=torch.float32, device=dev),
            l0_idx=empty_i,
            l1_idx=empty_i,
            l2_idx=empty_i,
            l01_idx=empty_i,
            l0_mask=empty_b,
            l1_mask=empty_b,
            l2_mask=empty_b,
            l0_ratio=0.0,
            l1_ratio=0.0,
            l2_ratio=0.0,
            l1_to_l0=empty_edge,
            l2_to_l01=empty_edge,
            cross_k=ck,
            is_frozen=bool(is_frozen),
            built_step=int(built_step),
        )

    xyz_det = xyz.detach().to(device=dev, dtype=torch.float32)
    xyz_f64 = xyz_det.to(torch.float64)
    resolved_aabb = aabb if aabb is not None else compute_aabb(xyz_det, depth=int(depth))
    if morton_codes is not None:
        m_codes = morton_codes.detach().to(device=dev, dtype=torch.int64)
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

    if is_sorted:
        p3 = partition_octree_3level(canon_morton=m_codes, xyz_hat=xyz_f64, depth=int(depth))
        l0_mask = p3["l0_mask"]
        l1_mask = p3["l1_mask"]
        l2_mask = p3["l2_mask"]
    else:
        order_m = torch.argsort(m_codes, stable=True)
        p3 = partition_octree_3level(
            canon_morton=m_codes[order_m],
            xyz_hat=xyz_f64[order_m],
            depth=int(depth),
        )
        l0_mask = torch.zeros((n,), dtype=torch.bool, device=dev)
        l1_mask = torch.zeros((n,), dtype=torch.bool, device=dev)
        l2_mask = torch.zeros((n,), dtype=torch.bool, device=dev)
        l0_mask[order_m] = p3["l0_mask"]
        l1_mask[order_m] = p3["l1_mask"]
        l2_mask[order_m] = p3["l2_mask"]

    l0_idx = torch.nonzero(l0_mask, as_tuple=False).squeeze(-1)
    l1_idx = torch.nonzero(l1_mask, as_tuple=False).squeeze(-1)
    l2_idx = torch.nonzero(l2_mask, as_tuple=False).squeeze(-1)
    l01_idx = torch.cat([l0_idx, l1_idx], dim=0)

    bar_ell_d_1d = pos_cache.bar_ell_d.squeeze(-1).to(torch.float64)
    l1_to_l0 = _build_cross_layer_edge_cache(
        xyz_f64=xyz_f64,
        pos_feats=pos_cache.pos_feats,
        bar_ell_d_1d=bar_ell_d_1d,
        morton_codes=m_codes,
        q_coords=q_coords,
        q_idx=l1_idx,
        ref_idx=l0_idx,
        cross_k=ck,
        window_each=int(window_each),
    )
    l2_to_l01 = _build_cross_layer_edge_cache(
        xyz_f64=xyz_f64,
        pos_feats=pos_cache.pos_feats,
        bar_ell_d_1d=bar_ell_d_1d,
        morton_codes=m_codes,
        q_coords=q_coords,
        q_idx=l2_idx,
        ref_idx=l01_idx,
        cross_k=ck,
        window_each=int(window_each),
    )

    return HierPositionGeometryCache(
        pos_cache=pos_cache,
        xyz=xyz_det.contiguous(),
        l0_idx=l0_idx.contiguous(),
        l1_idx=l1_idx.contiguous(),
        l2_idx=l2_idx.contiguous(),
        l01_idx=l01_idx.contiguous(),
        l0_mask=l0_mask.contiguous(),
        l1_mask=l1_mask.contiguous(),
        l2_mask=l2_mask.contiguous(),
        l0_ratio=float(l0_idx.numel()) / float(n),
        l1_ratio=float(l1_idx.numel()) / float(n),
        l2_ratio=float(l2_idx.numel()) / float(n),
        l1_to_l0=l1_to_l0,
        l2_to_l01=l2_to_l01,
        cross_k=ck,
        is_frozen=bool(is_frozen),
        built_step=int(built_step),
    )


def v_rp_to_rotation_matrix(v_rp: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert Classical Rodrigues Parameters [M, 3] to [M, 3, 3] rotation matrix (columns = axes).

    Matches utils.smol_quantization.v_rp_to_quaternion + utils.smol_adc.quaternion_to_rotation_matrix.
    """
    if v_rp.shape[0] == 0:
        return torch.empty((0, 3, 3), dtype=v_rp.dtype, device=v_rp.device)
    ones = torch.ones((v_rp.shape[0], 1), dtype=v_rp.dtype, device=v_rp.device)
    raw = torch.cat([ones, v_rp], dim=-1)
    q = raw / torch.linalg.norm(raw, dim=-1, keepdim=True).clamp_min(float(eps))
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    rx, ry, rz = r * x, r * y, r * z
    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - rz), 2.0 * (xz + ry)), dim=-1)
    row1 = torch.stack((2.0 * (xy + rz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - rx)), dim=-1)
    row2 = torch.stack((2.0 * (xz - ry), 2.0 * (yz + rx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


# ==============================================================================
# Phase 4: Deterministic 3x3 Eigensolver, Local Reference Frames R_loc, and D2 RP
# ==============================================================================


def _canonicalize_unit_vec_sign_f64(v: torch.Tensor) -> torch.Tensor:
    """Deterministically orient unit vectors [..., 3] so the dominant component is >= 0."""
    ax = v[..., 0].abs()
    ay = v[..., 1].abs()
    az = v[..., 2].abs()
    use_x = (ax >= ay) & (ax >= az)
    use_y = (~use_x) & (ay >= az)
    dom = torch.where(use_x, v[..., 0], torch.where(use_y, v[..., 1], v[..., 2]))
    sgn = torch.where(dom < 0.0, -1.0, 1.0).unsqueeze(-1)
    return v * sgn


def _deterministic_orth_vec_f64(u: torch.Tensor) -> torch.Tensor:
    """Return a deterministic unit vector orthogonal to unit vector u [..., 3] (float64)."""
    ax = u[..., 0].abs()
    ay = u[..., 1].abs()
    az = u[..., 2].abs()
    # Pick coordinate basis axis least aligned with u
    use_x = (ax <= ay) & (ax <= az)
    use_y = (~use_x) & (ay <= az)
    bx = torch.where(use_x, torch.ones_like(ax), torch.zeros_like(ax))
    by = torch.where(use_y, torch.ones_like(ay), torch.zeros_like(ay))
    bz = torch.where((~use_x) & (~use_y), torch.ones_like(az), torch.zeros_like(az))
    b = torch.stack((bx, by, bz), dim=-1)
    w = torch.cross(u, b, dim=-1)
    w = w / torch.linalg.norm(w, dim=-1, keepdim=True).clamp_min(1e-15)
    return _canonicalize_unit_vec_sign_f64(w)


def _nullvec_sym3x3_f64(
    a00: torch.Tensor,
    a11: torch.Tensor,
    a22: torch.Tensor,
    a01: torch.Tensor,
    a02: torch.Tensor,
    a12: torch.Tensor,
    lam: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute unit eigenvector for eigenvalue `lam` via largest-norm row cross product of (M - lam*I)."""
    k00 = a00 - lam
    k11 = a11 - lam
    k22 = a22 - lam
    r0 = torch.stack((k00, a01, a02), dim=-1)
    r1 = torch.stack((a01, k11, a12), dim=-1)
    r2 = torch.stack((a02, a12, k22), dim=-1)
    c0 = torch.cross(r1, r2, dim=-1)
    c1 = torch.cross(r2, r0, dim=-1)
    c2 = torch.cross(r0, r1, dim=-1)
    n0 = (c0 * c0).sum(dim=-1)
    n1 = (c1 * c1).sum(dim=-1)
    n2 = (c2 * c2).sum(dim=-1)
    pick0 = (n0 >= n1) & (n0 >= n2)
    pick1 = (~pick0) & (n1 >= n2)
    best_c = torch.where(pick0.unsqueeze(-1), c0, torch.where(pick1.unsqueeze(-1), c1, c2))
    best_n = torch.where(pick0, n0, torch.where(pick1, n1, n2))
    v = best_c / torch.sqrt(best_n.clamp_min(1e-30)).unsqueeze(-1)
    return _canonicalize_unit_vec_sign_f64(v), best_n


@torch.no_grad()
def eigh_sym3x3_deterministic(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-float64 closed-form Cardano/cofactor 3x3 symmetric eigensolver (100% deterministic).

    Avoids cuSOLVER/LAPACK batch-size nondeterminism completely.
    Args:
        mat: [M, 3, 3] symmetric matrices (float32 or float64).
    Returns:
        evals: [M, 3] float64 eigenvalues in descending order (lam0 >= lam1 >= lam2).
        evecs: [M, 3, 3] float64 right-handed orthonormal eigenvectors (columns [v0, v1, v2], det=+1).
    """
    m_cnt = int(mat.shape[0])
    dev = mat.device
    if m_cnt == 0:
        return (
            torch.empty((0, 3), dtype=torch.float64, device=dev),
            torch.empty((0, 3, 3), dtype=torch.float64, device=dev),
        )
    m64 = mat.detach().to(dtype=torch.float64)
    a00 = m64[:, 0, 0]
    a11 = m64[:, 1, 1]
    a22 = m64[:, 2, 2]
    a01 = 0.5 * (m64[:, 0, 1] + m64[:, 1, 0])
    a02 = 0.5 * (m64[:, 0, 2] + m64[:, 2, 0])
    a12 = 0.5 * (m64[:, 1, 2] + m64[:, 2, 1])

    q = (a00 + a11 + a22) / 3.0
    b00 = a00 - q
    b11 = a11 - q
    b22 = a22 - q
    p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)
    p = torch.sqrt((p2 / 6.0).clamp_min(0.0))
    iso_mask = p < 1e-12
    inv_p = 1.0 / torch.where(iso_mask, torch.ones_like(p), p)

    c00 = b00 * inv_p
    c11 = b11 * inv_p
    c22 = b22 * inv_p
    c01 = a01 * inv_p
    c02 = a02 * inv_p
    c12 = a12 * inv_p
    det_b = (
        c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02)
    )
    r = (0.5 * det_b).clamp(-1.0, 1.0)
    phi = torch.acos(r) / 3.0

    lam0 = torch.where(iso_mask, q, q + 2.0 * p * torch.cos(phi))
    lam2 = torch.where(iso_mask, q, q + 2.0 * p * torch.cos(phi + (2.0 * math.pi / 3.0)))
    lam1 = 3.0 * q - lam0 - lam2
    evals = torch.stack((lam0, lam1, lam2), dim=-1)

    # Branch 1: lam0 better separated from lam1 -> compute v0 first, then v2
    v0_a, n0_a = _nullvec_sym3x3_f64(a00, a11, a22, a01, a02, a12, lam0)
    v0_a = torch.where((n0_a < 1e-24).unsqueeze(-1), torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=dev), v0_a)
    v2_a_raw, n2_a = _nullvec_sym3x3_f64(a00, a11, a22, a01, a02, a12, lam2)
    v2_a_proj = v2_a_raw - (v2_a_raw * v0_a).sum(dim=-1, keepdim=True) * v0_a
    v2_a_n2 = (v2_a_proj * v2_a_proj).sum(dim=-1)
    v2_a_orth = _deterministic_orth_vec_f64(v0_a)
    deg2_a = (lam1 - lam2 < 1e-9 * p.clamp_min(1.0)) | (n2_a < 1e-24) | (v2_a_n2 < 1e-18)
    v2_a = torch.where(
        deg2_a.unsqueeze(-1),
        v2_a_orth,
        _canonicalize_unit_vec_sign_f64(v2_a_proj / torch.sqrt(v2_a_n2.clamp_min(1e-30)).unsqueeze(-1)),
    )

    # Branch 2: lam2 better separated from lam1 (e.g. flat disk) -> compute v2 first, then v0
    v2_b, n2_b = _nullvec_sym3x3_f64(a00, a11, a22, a01, a02, a12, lam2)
    v2_b = torch.where((n2_b < 1e-24).unsqueeze(-1), torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev), v2_b)
    v0_b_raw, n0_b = _nullvec_sym3x3_f64(a00, a11, a22, a01, a02, a12, lam0)
    v0_b_proj = v0_b_raw - (v0_b_raw * v2_b).sum(dim=-1, keepdim=True) * v2_b
    v0_b_n2 = (v0_b_proj * v0_b_proj).sum(dim=-1)
    v0_b_orth = _deterministic_orth_vec_f64(v2_b)
    deg0_b = (lam0 - lam1 < 1e-9 * p.clamp_min(1.0)) | (n0_b < 1e-24) | (v0_b_n2 < 1e-18)
    v0_b = torch.where(
        deg0_b.unsqueeze(-1),
        v0_b_orth,
        _canonicalize_unit_vec_sign_f64(v0_b_proj / torch.sqrt(v0_b_n2.clamp_min(1e-30)).unsqueeze(-1)),
    )

    prefer_a = (lam0 - lam1) >= (lam1 - lam2)
    v0 = torch.where(prefer_a.unsqueeze(-1), v0_a, v0_b)
    v2 = torch.where(prefer_a.unsqueeze(-1), v2_a, v2_b)
    # Right-handed frame [v0, v1, v2] => v0 x v1 = v2 <=> v1 = v2 x v0
    v1 = torch.cross(v2, v0, dim=-1)
    v1 = v1 / torch.linalg.norm(v1, dim=-1, keepdim=True).clamp_min(1e-15)
    evecs = torch.stack((v0, v1, v2), dim=-1)

    # Branchless isotropic fallback (zero GPU-CPU synchronization)
    eye = torch.eye(3, dtype=torch.float64, device=dev).unsqueeze(0).expand(m_cnt, -1, -1)
    evecs = torch.where(iso_mask.view(-1, 1, 1), eye, evecs)
    return evals, evecs


@torch.no_grad()
def rotmat_to_quat_deterministic(rot: torch.Tensor) -> torch.Tensor:
    """Convert right-handed rotation matrices [M, 3, 3] to unit quaternions [M, 4] (w, x, y, z) in float64->float32."""
    m_cnt = int(rot.shape[0])
    dev = rot.device
    if m_cnt == 0:
        return torch.empty((0, 4), dtype=torch.float32, device=dev)
    r = rot.detach().to(dtype=torch.float64)
    tr = r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2]
    # Branch 0: trace > 0
    s0 = 2.0 * torch.sqrt((tr + 1.0).clamp_min(1e-15))
    q0 = torch.stack(
        (0.25 * s0, (r[:, 2, 1] - r[:, 1, 2]) / s0, (r[:, 0, 2] - r[:, 2, 0]) / s0, (r[:, 1, 0] - r[:, 0, 1]) / s0),
        dim=-1,
    )
    # Branch 1: r00 largest
    s1 = 2.0 * torch.sqrt((1.0 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]).clamp_min(1e-15))
    q1 = torch.stack(
        ((r[:, 2, 1] - r[:, 1, 2]) / s1, 0.25 * s1, (r[:, 0, 1] + r[:, 1, 0]) / s1, (r[:, 0, 2] + r[:, 2, 0]) / s1),
        dim=-1,
    )
    # Branch 2: r11 largest
    s2 = 2.0 * torch.sqrt((1.0 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2]).clamp_min(1e-15))
    q2 = torch.stack(
        ((r[:, 0, 2] - r[:, 2, 0]) / s2, (r[:, 0, 1] + r[:, 1, 0]) / s2, 0.25 * s2, (r[:, 1, 2] + r[:, 2, 1]) / s2),
        dim=-1,
    )
    # Branch 3: r22 largest
    s3 = 2.0 * torch.sqrt((1.0 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1]).clamp_min(1e-15))
    q3 = torch.stack(
        ((r[:, 1, 0] - r[:, 0, 1]) / s3, (r[:, 0, 2] + r[:, 2, 0]) / s3, (r[:, 1, 2] + r[:, 2, 1]) / s3, 0.25 * s3),
        dim=-1,
    )
    m0 = tr > 0.0
    m1 = (~m0) & (r[:, 0, 0] >= r[:, 1, 1]) & (r[:, 0, 0] >= r[:, 2, 2])
    m2 = (~m0) & (~m1) & (r[:, 1, 1] >= r[:, 2, 2])
    q = torch.where(
        m0.unsqueeze(-1),
        q0,
        torch.where(m1.unsqueeze(-1), q1, torch.where(m2.unsqueeze(-1), q2, q3)),
    )
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-15)
    sgn = torch.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    return (q * sgn).to(dtype=torch.float32)


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Differentiable Hamilton product (w, x, y, z) of unit quaternions [..., 4]."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Conjugate (inverse for unit quaternion) (w, -x, -y, -z)."""
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)


def canonicalize_quat_d2_to_v_rp(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable D2 4-fold ellipsoid sign-flip canonicalization: q [M, 4] -> v_rp [M, 3] in [-1, 1]^3.

    Right-multiplying by D2 = {I, i, j, k} preserves Sigma = R diag(s^2) R^T without permuting scales,
    and guarantees |w_best| >= 0.5 so v_rp = q_best[1:4] / q_best[0] is smooth and bounded in [-1, 1]^3.
    """
    m_cnt = int(q.shape[0])
    if m_cnt == 0:
        return torch.empty((0, 3), dtype=q.dtype, device=q.device)
    w, x, y, z = q.unbind(dim=-1)
    cands = torch.stack(
        (
            torch.stack((w, x, y, z), dim=-1),
            torch.stack((-x, w, z, -y), dim=-1),
            torch.stack((-y, -z, w, x), dim=-1),
            torch.stack((-z, y, -x, w), dim=-1),
        ),
        dim=1,
    )  # [M, 4, 4]
    with torch.no_grad():
        abs_w = cands[..., 0].abs()
        best_idx = torch.argmax(abs_w, dim=-1)
        ar = torch.arange(m_cnt, device=q.device)
        best_w = cands[ar, best_idx, 0]
        sgn = torch.where(best_w < 0.0, -1.0, 1.0).unsqueeze(-1)
    ar = torch.arange(m_cnt, device=q.device)
    q_best = cands[ar, best_idx] * sgn
    return q_best[:, 1:4] / q_best[:, 0:1].clamp_min(float(eps))


def global_v_rp_to_local_d2_v_rp(global_v_rp: torch.Tensor, q_loc: torch.Tensor) -> torch.Tensor:
    """Differentiably transform global Classical RP v_rp [M, 3] into D2-canonical local residual delta_v_rp in [-1, 1]^3."""
    if global_v_rp.shape[0] == 0:
        return torch.empty((0, 3), dtype=global_v_rp.dtype, device=global_v_rp.device)
    ones = torch.ones((global_v_rp.shape[0], 1), dtype=global_v_rp.dtype, device=global_v_rp.device)
    raw_q = torch.cat((ones, global_v_rp), dim=-1)
    q_glob = raw_q / torch.linalg.norm(raw_q, dim=-1, keepdim=True).clamp_min(1e-8)
    q_rel = _quat_mul(_quat_conj(q_loc.detach().to(dtype=q_glob.dtype)), q_glob)
    return canonicalize_quat_d2_to_v_rp(q_rel)


def local_v_rp_to_global_d2_v_rp(local_delta_v_rp: torch.Tensor, q_loc: torch.Tensor) -> torch.Tensor:
    """Differentiably reconstruct D2-canonical global Classical RP v_rp [M, 3] from local residual delta_v_rp."""
    if local_delta_v_rp.shape[0] == 0:
        return torch.empty((0, 3), dtype=local_delta_v_rp.dtype, device=local_delta_v_rp.device)
    ones = torch.ones((local_delta_v_rp.shape[0], 1), dtype=local_delta_v_rp.dtype, device=local_delta_v_rp.device)
    raw_q = torch.cat((ones, local_delta_v_rp), dim=-1)
    q_rel = raw_q / torch.linalg.norm(raw_q, dim=-1, keepdim=True).clamp_min(1e-8)
    q_glob = _quat_mul(q_loc.detach().to(dtype=q_rel.dtype), q_rel)
    return canonicalize_quat_d2_to_v_rp(q_glob)


@torch.no_grad()
def compute_pca_local_frames(
    pos_c6: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic PCA local frames R_loc = [v_max, v_mid, v_min] from 6D scatter C_i.

    Returns:
        q_loc: [M, 4] float32 unit quaternion
        r_loc: [M, 3, 3] float64 right-handed rotation matrix
        coh_n: [M, 1] float32 planarity / normal coherence in [0, 1]
        coh_t: [M, 1] float32 linearity / tangent coherence in [0, 1]
    """
    m_cnt = int(pos_c6.shape[0])
    dev = pos_c6.device
    if m_cnt == 0:
        return (
            torch.empty((0, 4), dtype=torch.float32, device=dev),
            torch.empty((0, 3, 3), dtype=torch.float64, device=dev),
            torch.empty((0, 1), dtype=torch.float32, device=dev),
            torch.empty((0, 1), dtype=torch.float32, device=dev),
        )
    c6 = pos_c6.detach().to(dtype=torch.float64)
    c_mat = torch.empty((m_cnt, 3, 3), dtype=torch.float64, device=dev)
    c_mat[:, 0, 0] = c6[:, 0]
    c_mat[:, 1, 1] = c6[:, 1]
    c_mat[:, 2, 2] = c6[:, 2]
    c_mat[:, 0, 1] = c_mat[:, 1, 0] = c6[:, 3]
    c_mat[:, 0, 2] = c_mat[:, 2, 0] = c6[:, 4]
    c_mat[:, 1, 2] = c_mat[:, 2, 1] = c6[:, 5]
    evals, r_loc = eigh_sym3x3_deterministic(c_mat)
    q_loc = rotmat_to_quat_deterministic(r_loc)
    tr = (evals[:, 0] + evals[:, 1] + evals[:, 2]).clamp_min(1e-12)
    coh_n = (1.0 - 3.0 * evals[:, 2] / tr).clamp(0.0, 1.0).to(dtype=torch.float32).unsqueeze(-1)
    coh_t = ((evals[:, 0] - evals[:, 1]) / tr).clamp(0.0, 1.0).to(dtype=torch.float32).unsqueeze(-1)
    return q_loc, r_loc, coh_n, coh_t


def _canonicalize_unit_vec_sign_f32(v: torch.Tensor) -> torch.Tensor:
    """Flip sign of unit vectors [..., 3] (float32) so largest-magnitude component is positive."""
    ax = v[..., 0].abs()
    ay = v[..., 1].abs()
    az = v[..., 2].abs()
    dom = torch.where(
        (ax >= ay) & (ax >= az),
        v[..., 0],
        torch.where(ay >= az, v[..., 1], v[..., 2]),
    )
    sgn = torch.where(dom < 0.0, -1.0, 1.0).unsqueeze(-1)
    return v * sgn


def _deterministic_orth_vec_f32(u: torch.Tensor) -> torch.Tensor:
    """Return a deterministic unit vector orthogonal to unit vector u [..., 3] (float32)."""
    ax = u[..., 0].abs()
    ay = u[..., 1].abs()
    az = u[..., 2].abs()
    use_x = (ax <= ay) & (ax <= az)
    use_y = (~use_x) & (ay <= az)
    bx = torch.where(use_x, torch.ones_like(ax), torch.zeros_like(ax))
    by = torch.where(use_y, torch.ones_like(ay), torch.zeros_like(ay))
    bz = torch.where((~use_x) & (~use_y), torch.ones_like(az), torch.zeros_like(az))
    b = torch.stack((bx, by, bz), dim=-1)
    w = torch.cross(u, b, dim=-1)
    w = w / torch.linalg.norm(w, dim=-1, keepdim=True).clamp_min(1e-8)
    return _canonicalize_unit_vec_sign_f32(w)


@torch.no_grad()
def rotmat_cols_to_quat_deterministic_f32(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
) -> torch.Tensor:
    """Pure-float32 branchless Shepperd conversion from rotation matrix columns [c0, c1, c2] to unit quat [B, 4]."""
    m00, m01, m02 = c0[:, 0], c1[:, 0], c2[:, 0]
    m10, m11, m12 = c0[:, 1], c1[:, 1], c2[:, 1]
    m20, m21, m22 = c0[:, 2], c1[:, 2], c2[:, 2]
    tr = m00 + m11 + m22
    s0 = 2.0 * torch.sqrt((1.0 + tr).clamp_min(1e-12))
    q0 = torch.stack((0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0), dim=-1)
    s1 = 2.0 * torch.sqrt((1.0 + m00 - m11 - m22).clamp_min(1e-12))
    q1 = torch.stack(((m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1), dim=-1)
    s2 = 2.0 * torch.sqrt((1.0 + m11 - m00 - m22).clamp_min(1e-12))
    q2 = torch.stack(((m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2), dim=-1)
    s3 = 2.0 * torch.sqrt((1.0 + m22 - m00 - m11).clamp_min(1e-12))
    q3 = torch.stack(((m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3), dim=-1)
    cond0 = tr > 0.0
    cond1 = (~cond0) & (m00 >= m11) & (m00 >= m22)
    cond2 = (~cond0) & (~cond1) & (m11 >= m22)
    q = torch.where(
        cond0.unsqueeze(-1),
        q0,
        torch.where(cond1.unsqueeze(-1), q1, torch.where(cond2.unsqueeze(-1), q2, q3)),
    )
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.where(q[:, 0:1] < 0.0, -q, q)


@torch.no_grad()
def precompute_ref_ellipsoid_metric(
    ref_log_s: torch.Tensor,
    ref_v_rp: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass detached parser for lower-layer reference ellipsoids.

    Returns:
        rot_ref:        [R, 3, 3] float32 rotation matrices (columns = principal axes; identity if ref_v_rp is None)
        scale2_ref:     [R, 3]    float32 exp(2 * log_s).clamp(1e-10, 1e4)
        mean_log_s_ref: [R]       float32 mean(log_s, dim=-1)
        e_min:          [R, 3]    float32 unit shortest principal axis (for sign-aligned local rot frame)
        e_max:          [R, 3]    float32 unit longest principal axis (for sign-aligned local rot frame)
    """
    r_cnt = int(ref_log_s.shape[0])
    dev = ref_log_s.device
    if r_cnt == 0:
        return (
            torch.empty((0, 3, 3), dtype=torch.float32, device=dev),
            torch.empty((0, 3), dtype=torch.float32, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
            torch.empty((0, 3), dtype=torch.float32, device=dev),
            torch.empty((0, 3), dtype=torch.float32, device=dev),
        )
    ls = ref_log_s.detach().float()
    scale2_ref = torch.exp((2.0 * ls).clamp(-24.0, 10.0)).clamp(1e-10, 1e4).contiguous()
    mean_log_s_ref = ls.mean(dim=-1).contiguous()
    if ref_v_rp is not None:
        rot_ref = v_rp_to_rotation_matrix(ref_v_rp.detach().float()).contiguous()
    else:
        rot_ref = torch.eye(3, dtype=torch.float32, device=dev).unsqueeze(0).expand(r_cnt, -1, -1).contiguous()
    s_idx = torch.argsort(ls, dim=-1, descending=True, stable=True)
    ar = torch.arange(r_cnt, device=dev)
    e_max = rot_ref[ar, :, s_idx[:, 0]].contiguous()
    e_min = rot_ref[ar, :, s_idx[:, 2]].contiguous()
    return rot_ref, scale2_ref, mean_log_s_ref, e_min, e_max


@torch.no_grad()
def compute_nbr_local_frames(
    e_min_ref: torch.Tensor,  # [R, 3] float32
    e_max_ref: torch.Tensor,  # [R, 3] float32
    nbr_idx: torch.Tensor,    # [B, K] int64
    alpha_det: torch.Tensor,  # [B, K] float32
    fallback_pca_q_loc: Optional[torch.Tensor] = None,
    fallback_pos_c6: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic zero-eigensolver neighbor local frame: pure-float32 top-1 anchor polarity-aligned average.

    Zero eigensolvers, zero trig ops, zero GPU-CPU sync, 100% deterministic & chunk-invariant.
    Returns (q_loc [B, 4] f32, coh_n [B, 1] f32, coh_t [B, 1] f32).
    """
    b_cnt = int(nbr_idx.shape[0])
    dev = nbr_idx.device
    if b_cnt == 0:
        return (
            torch.empty((0, 4), dtype=torch.float32, device=dev),
            torch.empty((0, 1), dtype=torch.float32, device=dev),
            torch.empty((0, 1), dtype=torch.float32, device=dev),
        )
    a = alpha_det.detach().float()
    top_pos = torch.argmax(a, dim=1, keepdim=True)  # [B, 1]
    idx_exp = top_pos.unsqueeze(-1).expand(-1, 1, 3)

    n_nb = e_min_ref[nbr_idx]  # [B, K, 3]
    t_nb = e_max_ref[nbr_idx]  # [B, K, 3]
    n_anc = torch.gather(n_nb, 1, idx_exp)  # [B, 1, 3]
    t_anc = torch.gather(t_nb, 1, idx_exp)  # [B, 1, 3]

    sgn_n = torch.where((n_nb * n_anc).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
    sgn_t = torch.where((t_nb * t_anc).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
    aw = a.unsqueeze(-1)  # [B, K, 1]
    n_sum = (aw * sgn_n * n_nb).sum(dim=1)  # [B, 3]
    t_sum = (aw * sgn_t * t_nb).sum(dim=1)  # [B, 3]

    coh_n_raw = torch.linalg.norm(n_sum, dim=-1, keepdim=True)
    deg_n = coh_n_raw < 1e-5
    fallback_e0 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=dev)
    n_vec = torch.where(
        deg_n,
        fallback_e0,
        _canonicalize_unit_vec_sign_f32(n_sum / coh_n_raw.clamp_min(1e-8)),
    )

    t_proj = t_sum - (t_sum * n_vec).sum(dim=-1, keepdim=True) * n_vec
    coh_t_raw = torch.linalg.norm(t_proj, dim=-1, keepdim=True)
    t_orth = _deterministic_orth_vec_f32(n_vec)
    t0 = torch.where(
        coh_t_raw < 1e-5,
        t_orth,
        _canonicalize_unit_vec_sign_f32(t_proj / coh_t_raw.clamp_min(1e-8)),
    )
    t1 = torch.cross(n_vec, t0, dim=-1)
    t1 = t1 / torch.linalg.norm(t1, dim=-1, keepdim=True).clamp_min(1e-8)

    q_loc = rotmat_cols_to_quat_deterministic_f32(t0, t1, n_vec)
    if fallback_pca_q_loc is not None:
        q_loc = torch.where(deg_n, fallback_pca_q_loc, q_loc)
    elif fallback_pos_c6 is not None:
        q_pca, _, _, _ = compute_pca_local_frames(fallback_pos_c6)
        q_loc = torch.where(deg_n, q_pca, q_loc)
    return q_loc, coh_n_raw.clamp(0.0, 1.0), coh_t_raw.clamp(0.0, 1.0)


@torch.no_grad()
def compute_scale_anisotropy_features(log_s: torch.Tensor) -> torch.Tensor:
    """Compute bounded 2D scale anisotropy [tanh(s0 - s1), tanh(s1 - s2)] in [0, 1)^2 from detached log_s [M, 3]."""
    if log_s.shape[0] == 0:
        return torch.empty((0, 2), dtype=torch.float32, device=log_s.device)
    s_sorted = torch.sort(log_s.detach().float(), dim=-1, descending=True).values
    d01 = torch.tanh((s_sorted[:, 0:1] - s_sorted[:, 1:2]).clamp_min(0.0))
    d12 = torch.tanh((s_sorted[:, 1:2] - s_sorted[:, 2:3]).clamp_min(0.0))
    return torch.cat((d01, d12), dim=-1)


class SmolLocalRotPredictor(nn.Module):
    """Lightweight scale- & coherence-conditioned local rotation predictor: (d+4) -> LN -> 24 -> ReLU -> 9.

    Zero-initialized output head predicts:
      - delta_mu_r [M, 3]: residual mean around 0 in local D2 RP space
      - raw_std_r  [M, 3]: per-axis standard deviation logits
      - raw_q_r    [M, 3]: per-axis anisotropic quantization step logits (Q_x, Q_y, Q_z)
    """

    def __init__(self, hidden_dim: int = DEFAULT_POS_HIDDEN_DIM, mid_dim: int = 24) -> None:
        super().__init__()
        self.in_dim = int(hidden_dim) + 4
        self.mid_dim = int(mid_dim)
        self.out_dim = 9
        self.norm = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, self.mid_dim)
        self.fc2 = nn.Linear(self.mid_dim, self.out_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def ordered_tensors(self, prefix: str) -> list:
        return [
            (f"{prefix}.norm.weight", self.norm.weight),
            (f"{prefix}.norm.bias", self.norm.bias),
            (f"{prefix}.fc1.weight", self.fc1.weight),
            (f"{prefix}.fc1.bias", self.fc1.bias),
            (f"{prefix}.fc2.weight", self.fc2.weight),
            (f"{prefix}.fc2.bias", self.fc2.bias),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(self.norm(x))))


class SmolMahalanobisKernelBlock(nn.Module):
    """Bidirectional Gaussian Mahalanobis Kernel Cross-Layer Context Block (GMKC, Option D1 + T1).

    Replaces heavy 16D Q-K-V projections with a unified, scale- & O24-invariant 4-term physical metric:
      D_ij = [D_ref, D_qry, D_iso, D_vol] >= 0:
        - D_ref: 0.5 * log1p(sum_k ((x_i - x_j).e_{j,k})^2 / (s_{j,k}^2 + 0.05 * bar_d_i^2))
        - D_qry: 0.5 * log1p((d_ij / bar_d_i)^2 * u_ij^T (C_i + 0.05 I)^{-1} u_ij)  (static cached)
        - D_iso: log1p(d_ij / bar_d_i)                                              (static cached)
        - D_vol: log1p(|mean(log s_j) - bar_ell_d_i|)                               (volume consistency)

    Supports:
      - `attn_mode='maha_kernel'`: Query-adaptive positive temperatures
          tau_i^(m) = softplus(W_tau^(m) h_pos_i + b_tau^(m)) in R_+^4,
          alpha_ij^(m) = softmax_j(-tau_i^(m) . D_ij).
      - `attn_mode='fixed_dist'`: Parameter-free ablation baseline alpha_ij = softmax_j(-D_iso).

    Direct statistical moment aggregation feeds zero-initialized prediction heads:
      - Scale/geom head: [h_pos_q (d), s_ref - bar_ell_d (3), s_disp (3), d_eff (2)] -> LN -> 2d -> ReLU -> 7 (or 14)
      - Feature head:    [h_pos_q (d), f_ref (C), v_disp (C)] -> LN -> 2d -> ReLU -> 2*C + 1
      - Local rot head:  SmolLocalRotPredictor (d+4 -> LN -> 24 -> ReLU -> 9) conditioned on h_pos_q
    """

    def __init__(
        self,
        hidden_dim: int = DEFAULT_POS_HIDDEN_DIM,
        rotation_dim: int = 3,
        attn_mode: str = "maha_kernel",
        feat_dim: int = 8,
        enable_feature_context: bool = False,
        detach_ref_feat: bool = False,
        enable_local_rot_frame: bool = False,
    ) -> None:
        super().__init__()
        if attn_mode not in SUPPORTED_CROSS_ATTN_MODES:
            raise ValueError(f"Unsupported attn_mode={attn_mode!r}; expected {SUPPORTED_CROSS_ATTN_MODES}.")
        self.hidden_dim = int(hidden_dim)
        self.rotation_dim = int(rotation_dim)
        self.attn_mode = str(attn_mode)
        self.feat_dim = int(feat_dim)
        self.enable_feature_context = bool(enable_feature_context)
        self.detach_ref_feat = bool(detach_ref_feat)
        self.enable_local_rot_frame = bool(enable_local_rot_frame) and (self.rotation_dim > 0)

        init_tau_bias = math.log(math.expm1(float(DEFAULT_MAHA_TAU_INIT)))
        if self.attn_mode == "maha_kernel":
            self.w_tau_g: Optional[nn.Linear] = nn.Linear(self.hidden_dim, DEFAULT_MAHA_METRIC_DIM)
            nn.init.zeros_(self.w_tau_g.weight)
            nn.init.constant_(self.w_tau_g.bias, init_tau_bias)
        else:
            self.w_tau_g = None

        # Geometry/Scale head: [h_pos_q (d), s_ref - bar_ell_d (3), s_disp (3), d_eff (2)] -> d + 8
        s_in_dim = self.hidden_dim + 8
        s_mid_dim = 2 * self.hidden_dim
        s_out_dim = 7 if (self.enable_local_rot_frame or self.rotation_dim == 0) else 14
        self.s_norm = nn.LayerNorm(s_in_dim)
        self.s_fc1 = nn.Linear(s_in_dim, s_mid_dim)
        self.s_fc2 = nn.Linear(s_mid_dim, s_out_dim)
        nn.init.zeros_(self.s_fc2.weight)
        nn.init.zeros_(self.s_fc2.bias)

        self.rot_head: Optional[SmolLocalRotPredictor] = (
            SmolLocalRotPredictor(hidden_dim=self.hidden_dim) if self.enable_local_rot_frame else None
        )

        if self.enable_feature_context:
            if self.feat_dim < 1:
                raise ValueError(f"feat_dim must be >= 1 when enable_feature_context=True, got {self.feat_dim}.")
            if self.attn_mode == "maha_kernel":
                self.w_tau_f: Optional[nn.Linear] = nn.Linear(self.hidden_dim, DEFAULT_MAHA_METRIC_DIM)
                nn.init.zeros_(self.w_tau_f.weight)
                nn.init.constant_(self.w_tau_f.bias, init_tau_bias)
            else:
                self.w_tau_f = None
            feat_in_dim = self.hidden_dim + 2 * self.feat_dim
            feat_mid_dim = 2 * self.hidden_dim
            feat_out_dim = 2 * self.feat_dim + 1
            self.feat_norm: Optional[nn.LayerNorm] = nn.LayerNorm(feat_in_dim)
            self.feat_fc1: Optional[nn.Linear] = nn.Linear(feat_in_dim, feat_mid_dim)
            self.feat_fc2: Optional[nn.Linear] = nn.Linear(feat_mid_dim, feat_out_dim)
            nn.init.zeros_(self.feat_fc2.weight)
            nn.init.zeros_(self.feat_fc2.bias)
        else:
            self.w_tau_f = None
            self.feat_norm = None
            self.feat_fc1 = None
            self.feat_fc2 = None

    def ordered_tensors(self, prefix: str) -> list:
        out = []
        if self.attn_mode == "maha_kernel":
            assert self.w_tau_g is not None
            out.extend(
                [
                    (f"{prefix}.w_tau_g.weight", self.w_tau_g.weight),
                    (f"{prefix}.w_tau_g.bias", self.w_tau_g.bias),
                ]
            )
        out.extend(
            [
                (f"{prefix}.s_norm.weight", self.s_norm.weight),
                (f"{prefix}.s_norm.bias", self.s_norm.bias),
                (f"{prefix}.s_fc1.weight", self.s_fc1.weight),
                (f"{prefix}.s_fc1.bias", self.s_fc1.bias),
                (f"{prefix}.s_fc2.weight", self.s_fc2.weight),
                (f"{prefix}.s_fc2.bias", self.s_fc2.bias),
            ]
        )
        if self.enable_feature_context:
            if self.attn_mode == "maha_kernel":
                assert self.w_tau_f is not None
                out.extend(
                    [
                        (f"{prefix}.w_tau_f.weight", self.w_tau_f.weight),
                        (f"{prefix}.w_tau_f.bias", self.w_tau_f.bias),
                    ]
                )
            assert self.feat_norm is not None and self.feat_fc1 is not None and self.feat_fc2 is not None
            out.extend(
                [
                    (f"{prefix}.feat_norm.weight", self.feat_norm.weight),
                    (f"{prefix}.feat_norm.bias", self.feat_norm.bias),
                    (f"{prefix}.feat_fc1.weight", self.feat_fc1.weight),
                    (f"{prefix}.feat_fc1.bias", self.feat_fc1.bias),
                    (f"{prefix}.feat_fc2.weight", self.feat_fc2.weight),
                    (f"{prefix}.feat_fc2.bias", self.feat_fc2.bias),
                ]
            )
        if self.enable_local_rot_frame:
            assert self.rot_head is not None
            out.extend(self.rot_head.ordered_tensors(f"{prefix}.rot_head"))
        return out

    def forward_chunk(
        self,
        h_pos_q: torch.Tensor,  # [B, d]
        xyz_q: torch.Tensor,  # [B, 3]
        q_bar_ell_d: torch.Tensor,  # [B, 1]
        nbr_idx: torch.Tensor,  # [B, k] into 0..R-1
        log_one_plus_d: torch.Tensor,  # [B, k] D_iso
        d_qry_maha: torch.Tensor,  # [B, k] D_qry
        xyz_ref_all: torch.Tensor,  # [R, 3] detached ref coordinates
        rot_ref_all: torch.Tensor,  # [R, 3, 3] detached ref principal axes (cols)
        scale2_ref_all: torch.Tensor,  # [R, 3] detached exp(2*log_s)
        mean_log_s_ref_all: torch.Tensor,  # [R] detached mean(log_s)
        ref_log_s_all: torch.Tensor,  # [R, 3] grad-enabled lower-layer log_s for Scale Reference
        ref_feat_all: Optional[torch.Tensor] = None,  # [R, C] lower-layer quantized feature
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Run one chunk of Bidirectional Mahalanobis Kernel aggregation.

        Returns:
            (s_out, s_ref, alpha_g, feat_out, f_ref, alpha_f, tau_g, tau_f)
        """
        with torch.no_grad():
            diff_x = xyz_q.unsqueeze(1) - xyz_ref_all[nbr_idx]  # [B, k, 3]
            rot_nb = rot_ref_all[nbr_idx]  # [B, k, 3, 3]
            # Explicit elementwise projection (bit-exact & chunk-invariant; avoids cuBLAS bmm drift)
            proj = (diff_x.unsqueeze(-1) * rot_nb).sum(dim=2)  # [B, k, 3]
            bar_d2 = torch.exp(2.0 * q_bar_ell_d.clamp(-20.0, 20.0)).unsqueeze(-1)  # [B, 1, 1]
            denom = (scale2_ref_all[nbr_idx] + float(DEFAULT_MAHA_EPS) * bar_d2).clamp_min(1e-12)
            maha_ref2 = ((proj * proj) / denom).sum(dim=-1)  # [B, k]
            d_ref = 0.5 * torch.log1p(maha_ref2.clamp_min(0.0))  # [B, k]
            d_vol = torch.log1p((mean_log_s_ref_all[nbr_idx] - q_bar_ell_d).abs())  # [B, k]
            d4 = torch.stack((d_ref, d_qry_maha, log_one_plus_d, d_vol), dim=-1)  # [B, k, 4]

        tau_g: Optional[torch.Tensor] = None
        if self.attn_mode == "maha_kernel":
            assert self.w_tau_g is not None
            tau_g = F.softplus(self.w_tau_g(h_pos_q))  # [B, 4] > 0
            logits_g = -(tau_g.unsqueeze(1) * d4).sum(dim=-1)  # [B, k]
            alpha_g = torch.softmax(logits_g, dim=-1)  # [B, k]
        else:
            alpha_g = torch.softmax(-log_one_plus_d, dim=-1)  # [B, k]

        # Option S1: First-order Scale Reference (grad-enabled) + detached 2nd-order dispersion & effective metric
        s_ref = (alpha_g.unsqueeze(-1) * ref_log_s_all[nbr_idx]).sum(dim=1)  # [B, 3]
        s_ref_rel = s_ref - q_bar_ell_d  # [B, 3]
        with torch.no_grad():
            alpha_g_det = alpha_g.detach().unsqueeze(-1)  # [B, k, 1]
            nbr_s_det = ref_log_s_all.detach()[nbr_idx]  # [B, k, 3]
            s_ref_det = (alpha_g_det * nbr_s_det).sum(dim=1, keepdim=True)  # [B, 1, 3]
            var_s = (alpha_g_det * (nbr_s_det - s_ref_det).square()).sum(dim=1)  # [B, 3]
            s_disp = torch.log1p(torch.sqrt(var_s + 1e-6))  # [B, 3]
            d_eff = (alpha_g_det * d4[..., 0:2]).sum(dim=1)  # [B, 2] = [E[D_ref], E[D_qry]]

        s_in = self.s_norm(torch.cat((h_pos_q, s_ref_rel, s_disp, d_eff), dim=-1))
        s_out = self.s_fc2(F.relu(self.s_fc1(s_in)))  # [B, 7 or 14]

        feat_out: Optional[torch.Tensor] = None
        f_ref: Optional[torch.Tensor] = None
        alpha_f: Optional[torch.Tensor] = None
        tau_f: Optional[torch.Tensor] = None
        if self.enable_feature_context:
            if ref_feat_all is None:
                raise ValueError("ref_feat_all must be provided when enable_feature_context=True.")
            if self.attn_mode == "maha_kernel":
                assert self.w_tau_f is not None
                tau_f = F.softplus(self.w_tau_f(h_pos_q))  # [B, 4] > 0
                logits_f = -(tau_f.unsqueeze(1) * d4).sum(dim=-1)  # [B, k]
                alpha_f = torch.softmax(logits_f, dim=-1)  # [B, k]
            else:
                alpha_f = alpha_g

            ref_f_src = ref_feat_all.detach() if self.detach_ref_feat else ref_feat_all
            f_ref = (alpha_f.unsqueeze(-1) * ref_f_src[nbr_idx]).sum(dim=1)  # [B, C]

            with torch.no_grad():
                alpha_f_det = alpha_f.detach().unsqueeze(-1)  # [B, k, 1]
                nbr_f_det = ref_feat_all.detach()[nbr_idx]  # [B, k, C]
                f_ref_det = (alpha_f_det * nbr_f_det).sum(dim=1, keepdim=True)  # [B, 1, C]
                var_f = (alpha_f_det * (nbr_f_det - f_ref_det).square()).sum(dim=1)  # [B, C]
                v_disp = torch.log1p(torch.sqrt(var_f + 1e-6))  # [B, C]

            assert self.feat_norm is not None and self.feat_fc1 is not None and self.feat_fc2 is not None
            feat_in = self.feat_norm(torch.cat((h_pos_q, f_ref, v_disp), dim=-1))
            feat_out = self.feat_fc2(F.relu(self.feat_fc1(feat_in)))

        return s_out, s_ref, alpha_g, feat_out, f_ref, alpha_f, tau_g, tau_f


# ==============================================================================
# Zero-Math-Drift Training Acceleration Helpers (BijectivePermute + Compiled Kernels)
# Eval/Encode/Decode ALWAYS bypasses these and runs the exact eager deterministic path.
# ==============================================================================


class _BijectivePermuteFn(torch.autograd.Function):
    """Exact bijective row permutation whose backward is an inverse gather (avoids RadixSort scatter-add)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        idx: torch.Tensor,
        inv_idx: torch.Tensor,
    ) -> torch.Tensor:
        ctx.inv_idx = inv_idx
        return torch.index_select(x, 0, idx)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        return torch.index_select(grad_out, 0, ctx.inv_idx), None, None


def bijective_permute(x: torch.Tensor, idx: torch.Tensor, inv_idx: torch.Tensor) -> torch.Tensor:
    """Apply exact bijective row permutation `x[idx]` with O(N) gather backward `dy[inv_idx]`."""
    return _BijectivePermuteFn.apply(x, idx, inv_idx)


def _canon_d2_where_f32(
    w: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Branchless D2 4-fold canonicalization matching canonicalize_quat_d2_to_v_rp to <1e-7."""
    with torch.no_grad():
        aw, ax, ay, az = w.abs(), x.abs(), y.abs(), z.abs()
        m0 = (aw >= ax) & (aw >= ay) & (aw >= az)
        m1 = (~m0) & (ax >= ay) & (ax >= az)
        m2 = (~m0) & (~m1) & (ay >= az)
    bw = torch.where(m0, w, torch.where(m1, -x, torch.where(m2, -y, -z)))
    bx = torch.where(m0, x, torch.where(m1, w, torch.where(m2, -z, y)))
    by = torch.where(m0, y, torch.where(m1, z, torch.where(m2, w, -x)))
    bz = torch.where(m0, z, torch.where(m1, -y, torch.where(m2, x, w)))
    with torch.no_grad():
        sgn = torch.where(bw < 0.0, -1.0, 1.0)
    bw_pos = (bw * sgn).clamp_min(float(eps))
    return torch.stack(((bx * sgn) / bw_pos, (by * sgn) / bw_pos, (bz * sgn) / bw_pos), dim=-1)


def _d2_local_quant_global_impl(
    raw_r: torch.Tensor,
    q_loc: torch.Tensor,
    r_step: torch.Tensor,
    u_noise: torch.Tensor,
    step_recon_scale: Any = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    vx, vy, vz = raw_r.unbind(dim=-1)
    inv_n = torch.rsqrt((1.0 + vx * vx + vy * vy + vz * vz).clamp_min(1e-16))
    qw, qx, qy, qz = inv_n, vx * inv_n, vy * inv_n, vz * inv_n
    lw, lx, ly, lz = q_loc.unbind(dim=-1)
    rw = lw * qw + lx * qx + ly * qy + lz * qz
    rx = lw * qx - lx * qw - ly * qz + lz * qy
    ry = lw * qy + lx * qz - ly * qw - lz * qx
    rz = lw * qz - lx * qy + ly * qx - lz * qw
    raw_dr = _canon_d2_where_f32(rw, rx, ry, rz)
    noise_r = u_noise * r_step
    q_dr = raw_dr + noise_r
    q_dr_render = q_dr + (step_recon_scale - 1.0) * (noise_r - noise_r.detach())
    dx, dy, dz = q_dr_render.unbind(dim=-1)
    inv_n2 = torch.rsqrt((1.0 + dx * dx + dy * dy + dz * dz).clamp_min(1e-16))
    qw2, qx2, qy2, qz2 = inv_n2, dx * inv_n2, dy * inv_n2, dz * inv_n2
    gw = lw * qw2 - lx * qx2 - ly * qy2 - lz * qz2
    gx = lw * qx2 + lx * qw2 + ly * qz2 - lz * qy2
    gy = lw * qy2 - lx * qz2 + ly * qw2 + lz * qx2
    gz = lw * qz2 + lx * qy2 - ly * qx2 + lz * qw2
    q_r = _canon_d2_where_f32(gw, gx, gy, gz)
    return q_dr, q_r


def _precompute_ref_ellipsoid_metric_impl(
    ref_log_s: torch.Tensor,
    ref_v_rp: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ls = ref_log_s.float()
    scale2 = torch.exp((2.0 * ls).clamp(-24.0, 10.0)).clamp(1e-10, 1e4)
    mls = ls.mean(dim=-1)
    vx, vy, vz = ref_v_rp.float().unbind(dim=-1)
    inv_n = torch.rsqrt((1.0 + vx * vx + vy * vy + vz * vz).clamp_min(1e-16))
    r, x, y, z = inv_n, vx * inv_n, vy * inv_n, vz * inv_n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    rx, ry, rz = r * x, r * y, r * z
    c0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy + rz), 2.0 * (xz - ry)), dim=-1)
    c1 = torch.stack((2.0 * (xy - rz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + rx)), dim=-1)
    c2 = torch.stack((2.0 * (xz + ry), 2.0 * (yz - rx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    rot_ref = torch.stack((c0, c1, c2), dim=-1)
    s0, s1, s2 = ls[:, 0], ls[:, 1], ls[:, 2]
    max0 = (s0 >= s1) & (s0 >= s2)
    max1 = (~max0) & (s1 >= s2)
    e_max = torch.where(max0.unsqueeze(-1), c0, torch.where(max1.unsqueeze(-1), c1, c2))
    # Matches stable descending argsort[:, 2] tie-breaking (prefer index 2, then 1, then 0)
    min2 = (s2 <= s1) & (s2 <= s0)
    min1 = (~min2) & (s1 <= s0)
    e_min = torch.where(min2.unsqueeze(-1), c2, torch.where(min1.unsqueeze(-1), c1, c0))
    return rot_ref, scale2, mls, e_min, e_max


def _compute_nbr_local_frames_impl(
    e_min_ref: torch.Tensor,
    e_max_ref: torch.Tensor,
    nbr_idx: torch.Tensor,
    alpha_det: torch.Tensor,
    fallback_pca_q_loc: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    top_pos = torch.argmax(alpha_det, dim=1, keepdim=True)
    idx_exp = top_pos.unsqueeze(-1).expand(-1, 1, 3)
    n_nb = e_min_ref[nbr_idx]
    t_nb = e_max_ref[nbr_idx]
    n_anc = torch.gather(n_nb, 1, idx_exp)
    t_anc = torch.gather(t_nb, 1, idx_exp)
    sgn_n = torch.where((n_nb * n_anc).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
    sgn_t = torch.where((t_nb * t_anc).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
    aw = alpha_det.unsqueeze(-1)
    n_sum = (aw * sgn_n * n_nb).sum(dim=1)
    t_sum = (aw * sgn_t * t_nb).sum(dim=1)
    coh_n_raw = torch.linalg.norm(n_sum, dim=-1, keepdim=True)
    deg_n = coh_n_raw < 1e-5
    fallback_e0 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=n_sum.device)
    n_vec = torch.where(
        deg_n,
        fallback_e0,
        _canonicalize_unit_vec_sign_f32(n_sum / coh_n_raw.clamp_min(1e-8)),
    )
    t_proj = t_sum - (t_sum * n_vec).sum(dim=-1, keepdim=True) * n_vec
    coh_t_raw = torch.linalg.norm(t_proj, dim=-1, keepdim=True)
    t_orth = _deterministic_orth_vec_f32(n_vec)
    t0 = torch.where(
        coh_t_raw < 1e-5,
        t_orth,
        _canonicalize_unit_vec_sign_f32(t_proj / coh_t_raw.clamp_min(1e-8)),
    )
    t1 = torch.cross(n_vec, t0, dim=-1)
    t1 = t1 / torch.linalg.norm(t1, dim=-1, keepdim=True).clamp_min(1e-8)
    q_loc = rotmat_cols_to_quat_deterministic_f32(t0, t1, n_vec)
    q_loc = torch.where(deg_n, fallback_pca_q_loc, q_loc)
    return q_loc, coh_n_raw.clamp(0.0, 1.0), coh_t_raw.clamp(0.0, 1.0)


def _maha_d4_impl(
    xyz_q: torch.Tensor,
    q_bar_ell_d: torch.Tensor,
    nbr_idx: torch.Tensor,
    d_iso: torch.Tensor,
    d_qry: torch.Tensor,
    xyz_ref: torch.Tensor,
    rot_ref: torch.Tensor,
    scale2_ref: torch.Tensor,
    mls_ref: torch.Tensor,
) -> torch.Tensor:
    diff_x = xyz_q.unsqueeze(1) - xyz_ref[nbr_idx]
    proj = (diff_x.unsqueeze(-1) * rot_ref[nbr_idx]).sum(dim=2)
    bar_d2 = torch.exp(2.0 * q_bar_ell_d.clamp(-20.0, 20.0)).unsqueeze(-1)
    denom = (scale2_ref[nbr_idx] + float(DEFAULT_MAHA_EPS) * bar_d2).clamp_min(1e-12)
    d_ref = 0.5 * torch.log1p(((proj * proj) / denom).sum(dim=-1).clamp_min(0.0))
    d_vol = torch.log1p((mls_ref[nbr_idx] - q_bar_ell_d).abs())
    return torch.stack((d_ref, d_qry, d_iso, d_vol), dim=-1)


def _maha_agg_impl(
    tau_g: torch.Tensor,
    tau_f: torch.Tensor,
    d4: torch.Tensor,
    q_bar_ell_d: torch.Tensor,
    nbr_idx: torch.Tensor,
    ref_log_s: torch.Tensor,
    ref_feat_src: torch.Tensor,
    ref_feat_det: torch.Tensor,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    al_g = torch.softmax(-(tau_g.unsqueeze(1) * d4).sum(dim=-1), dim=-1)
    al_f = torch.softmax(-(tau_f.unsqueeze(1) * d4).sum(dim=-1), dim=-1)
    nbr_s = ref_log_s[nbr_idx]
    s_ref = (al_g.unsqueeze(-1) * nbr_s).sum(dim=1)
    s_ref_rel = s_ref - q_bar_ell_d
    ag_d = al_g.detach().unsqueeze(-1)
    ns_d = nbr_s.detach()
    sr_d = (ag_d * ns_d).sum(dim=1, keepdim=True)
    s_disp = torch.log1p(torch.sqrt((ag_d * (ns_d - sr_d).square()).sum(dim=1) + 1e-6))
    d_eff = (ag_d * d4[..., 0:2]).sum(dim=1)
    f_ref = (al_f.unsqueeze(-1) * ref_feat_src[nbr_idx]).sum(dim=1)
    af_d = al_f.detach().unsqueeze(-1)
    nf_d = ref_feat_det[nbr_idx]
    fr_d = (af_d * nf_d).sum(dim=1, keepdim=True)
    v_disp = torch.log1p(torch.sqrt((af_d * (nf_d - fr_d).square()).sum(dim=1) + 1e-6))
    return al_g, s_ref, s_ref_rel, s_disp, d_eff, f_ref, v_disp


def _scale_aniso_impl(log_s: torch.Tensor) -> torch.Tensor:
    ls = log_s.float()
    s0, s1, s2 = ls[:, 0], ls[:, 1], ls[:, 2]
    smax = torch.maximum(s0, torch.maximum(s1, s2))
    smin = torch.minimum(s0, torch.minimum(s1, s2))
    smid = s0 + s1 + s2 - smax - smin
    return torch.stack(
        (torch.tanh((smax - smid).clamp_min(0.0)), torch.tanh((smid - smin).clamp_min(0.0))),
        dim=-1,
    )


def _param_and_quant_s_impl(
    out: torch.Tensor,
    anchor: torch.Tensor,
    raw_s: torch.Tensor,
    u_s: torch.Tensor,
    smin: float,
    qbs: float,
    qmin: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s_m = anchor + out[:, 0:3]
    s_s = F.softplus(out[:, 3:6]) + smin
    rqs = out[:, 6:7]
    s_st = qmin + (qbs - qmin) * (1.0 + torch.tanh(rqs))
    q_s = raw_s + u_s * s_st
    return s_m, s_s, rqs, s_st, q_s


def _param_rot_out_impl(
    rot_out: torch.Tensor,
    smin: float,
    qbr: float,
    qmin: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r_m = rot_out[:, 0:3]
    r_s = F.softplus(rot_out[:, 3:6]) + smin
    rqr = rot_out[:, 6:9]
    r_st = qmin + (qbr - qmin) * (1.0 + torch.tanh(rqr))
    return r_m, r_s, rqr, r_st


def _param_and_quant_f_impl(
    fo: torch.Tensor,
    f_ref: torch.Tensor,
    base_std: torch.Tensor,
    base_q: torch.Tensor,
    raw_f: torch.Tensor,
    u_f: torch.Tensor,
    smin: float,
    qbf: float,
    qmin: float,
    c: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    f_m = f_ref + fo[:, :c]
    f_s = F.softplus(base_std + fo[:, c : 2 * c]) + smin
    rqf = base_q + fo[:, 2 * c : 2 * c + 1]
    f_st = qmin + (qbf - qmin) * (1.0 + torch.tanh(rqf))
    q_f = raw_f + u_f * f_st
    return f_m, f_s, rqf, f_st, q_f


_COMPILED_GMKC_KERNELS: Optional[Dict[str, Any]] = None
_COMPILED_D2_LQG_CACHED: Optional[Any] = None
_GMKC_COMPILE_MIN_PTS: int = 8192


def should_use_compiled_gmkc(num_pts: int, is_cuda: bool) -> bool:
    """Enable compiled Triton training kernels on CUDA for real scenes (N >= 8192) unless disabled."""
    if not is_cuda:
        return False
    if os.environ.get("SMOL_DISABLE_TORCH_COMPILE", "0") == "1":
        return False
    if os.environ.get("SMOL_FORCE_TORCH_COMPILE", "0") == "1":
        return True
    return int(num_pts) >= _GMKC_COMPILE_MIN_PTS


def get_compiled_d2_lqg_cached() -> Optional[Any]:
    """Lazily compile a dedicated dynamic Triton kernel for Option R1 cached-step D2 rotation noise."""
    global _COMPILED_D2_LQG_CACHED
    if _COMPILED_D2_LQG_CACHED is not None:
        return _COMPILED_D2_LQG_CACHED
    if not hasattr(torch, "compile"):
        return None
    try:
        _COMPILED_D2_LQG_CACHED = torch.compile(_d2_local_quant_global_impl, dynamic=True)
        return _COMPILED_D2_LQG_CACHED
    except Exception:
        return None


def get_compiled_gmkc_kernels() -> Optional[Dict[str, Any]]:
    """Lazily compile dynamic-shape Triton kernels for the GMKC training path (falls back cleanly to None)."""
    global _COMPILED_GMKC_KERNELS
    if _COMPILED_GMKC_KERNELS is not None:
        return _COMPILED_GMKC_KERNELS
    if not hasattr(torch, "compile"):
        return None
    try:
        _COMPILED_GMKC_KERNELS = {
            "d2_lqg": torch.compile(_d2_local_quant_global_impl, dynamic=True),
            "precomp_ref": torch.compile(_precompute_ref_ellipsoid_metric_impl, dynamic=True),
            "nbr_frame": torch.compile(_compute_nbr_local_frames_impl, dynamic=True),
            "maha_d4": torch.compile(_maha_d4_impl, dynamic=True),
            "maha_agg": torch.compile(_maha_agg_impl, dynamic=True),
            "aniso": torch.compile(_scale_aniso_impl, dynamic=True),
            "param_s": torch.compile(_param_and_quant_s_impl, dynamic=True),
            "param_r": torch.compile(_param_rot_out_impl, dynamic=True),
            "param_f": torch.compile(_param_and_quant_f_impl, dynamic=True),
        }
        return _COMPILED_GMKC_KERNELS
    except Exception:
        return None
