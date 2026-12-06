"""Smol-GS Binary Hash Grid spatial context encoder (Step 6.3).

Reuses the validated HAC/HAC++ GridEncoder, STE_binary, and _gridencoder CUDA
extension (utils/encodings.py) under the Smol-GS v3 Appendix A.4 configuration:
  - 3D Hash Grid: 12 levels, log2_hashmap_size=13, feature_per_level=4 -> 48 dims
  - 2D Hash Grids (xy, xz, yz): 4 levels each, log2_hashmap_size_2D=15,
    feature_per_level=4 -> 3 * 16 = 48 dims
  - Concatenation order: [out_xyz, out_xy, out_xz, out_yz] -> 96 dims

This module intentionally implements ONLY the Binary Hash Grid, coordinate
normalization/bounds, and 1-bit packed export/load. It does NOT implement MLP_h,
attribute quantization, NLL rate loss, or arithmetic attribute coding.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from utils.encodings import GridEncoder, STE_binary, get_binary_vxl_size
from utils.smol_geometry import SmolAABB


DEFAULT_3D_RESOLUTIONS: Tuple[int, ...] = (
    18,
    24,
    33,
    44,
    59,
    80,
    108,
    148,
    201,
    275,
    376,
    514,
)
DEFAULT_2D_RESOLUTIONS: Tuple[int, ...] = (130, 258, 514, 1026)
DEFAULT_LOG2_HASHMAP_SIZE_3D: int = 13
DEFAULT_LOG2_HASHMAP_SIZE_2D: int = 15
DEFAULT_FEATURE_PER_LEVEL: int = 4
PLANE_ORDER: Tuple[str, str, str, str] = ("xyz", "xy", "xz", "yz")
DEFAULT_HASH_PADDING_RATIO: float = 0.1
DEFAULT_DEGENERATE_EPS: float = 1e-12

# Supported channel counts instantiated in gridencoder/src/gridencoder.cu
_SUPPORTED_FEATURES_PER_LEVEL = frozenset({1, 2, 4, 8, 16, 32})

BINARY_HASH_MAGIC = b"SMOLBH01"
BINARY_HASH_VERSION = 1
ENCODING_MODE_RAW_BITPACK = 0
_BITORDER_TO_FLAG = {"little": 0, "big": 1}
_FLAG_TO_BITORDER = {0: "little", 1: "big"}

# Header layout (little-endian, 88 bytes):
#   magic (8s)
#   version (H), flags (H)
#   encoding_mode (B), bitorder_flag (B), plane_order_flag (B), feature_per_level (B)
#   log2_hashmap_size_3d (B), log2_hashmap_size_2d (B), has_bound (B), padding_bits (B)
#   n_levels_3d (H), n_levels_2d (H)
#   padding_ratio (f), degenerate_eps (d)
#   total_params (Q), num_packed_bytes (Q)
#   subtable_lengths[4] (4Q)
#   crc32 (I) -> computed over all bytes except this final u32 crc field
_BINARY_HASH_HEADER_STRUCT = struct.Struct("<8sHHBBBBBBBBHHfdQQ4QI")
_BOUND_STRUCT = struct.Struct("<3f3f")


def _validate_positive_int(name: str, value: Any, min_val: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {value}.")
    return int(value)


def _compute_level_entries(resolutions: Sequence[int], num_dim: int, log2_hashmap_size: int) -> Tuple[int, ...]:
    """Mirror GridEncoder.__init__ exact 8-aligned per-level entry allocation."""
    max_params = 1 << int(log2_hashmap_size)
    entries = []
    for res in resolutions:
        raw = min(max_params, int(res) ** num_dim)
        aligned = ((raw + 7) // 8) * 8
        entries.append(aligned)
    return tuple(entries)


@dataclass(frozen=True)
class SmolHashGridConfig:
    """Configuration for Smol-GS 2D+3D Binary Hash Grid (Appendix A.4)."""

    resolutions_3d: Tuple[int, ...] = DEFAULT_3D_RESOLUTIONS
    resolutions_2d: Tuple[int, ...] = DEFAULT_2D_RESOLUTIONS
    log2_hashmap_size_3d: int = DEFAULT_LOG2_HASHMAP_SIZE_3D
    log2_hashmap_size_2d: int = DEFAULT_LOG2_HASHMAP_SIZE_2D
    feature_per_level: int = DEFAULT_FEATURE_PER_LEVEL
    plane_order: Tuple[str, str, str, str] = PLANE_ORDER
    padding_ratio: float = DEFAULT_HASH_PADDING_RATIO
    degenerate_eps: float = DEFAULT_DEGENERATE_EPS

    def __post_init__(self) -> None:
        res3 = tuple(_validate_positive_int("resolutions_3d[i]", int(r), min_val=3) for r in self.resolutions_3d)
        res2 = tuple(_validate_positive_int("resolutions_2d[i]", int(r), min_val=3) for r in self.resolutions_2d)
        if len(res3) == 0:
            raise ValueError("resolutions_3d must be non-empty.")
        if len(res2) == 0:
            raise ValueError("resolutions_2d must be non-empty.")
        object.__setattr__(self, "resolutions_3d", res3)
        object.__setattr__(self, "resolutions_2d", res2)

        log2_3d = _validate_positive_int("log2_hashmap_size_3d", self.log2_hashmap_size_3d, min_val=1)
        log2_2d = _validate_positive_int("log2_hashmap_size_2d", self.log2_hashmap_size_2d, min_val=1)
        if log2_3d > 30 or log2_2d > 30:
            raise ValueError(f"log2_hashmap_size must be <= 30, got ({log2_3d}, {log2_2d}).")
        object.__setattr__(self, "log2_hashmap_size_3d", log2_3d)
        object.__setattr__(self, "log2_hashmap_size_2d", log2_2d)

        fpl = _validate_positive_int("feature_per_level", self.feature_per_level, min_val=1)
        if fpl not in _SUPPORTED_FEATURES_PER_LEVEL:
            raise ValueError(
                f"feature_per_level={fpl} is not supported by _gridencoder CUDA kernel; "
                f"expected one of {sorted(_SUPPORTED_FEATURES_PER_LEVEL)}."
            )
        object.__setattr__(self, "feature_per_level", fpl)

        planes = tuple(self.plane_order)
        if planes != PLANE_ORDER:
            raise ValueError(
                f"plane_order must be {PLANE_ORDER} to maintain canonical [xyz, xy, xz, yz] layout, "
                f"got {planes}."
            )
        object.__setattr__(self, "plane_order", planes)

        pad = float(self.padding_ratio)
        if not math.isfinite(pad) or pad < 0.0:
            raise ValueError(f"padding_ratio must be finite and >= 0, got {self.padding_ratio}.")
        object.__setattr__(self, "padding_ratio", pad)

        eps = float(self.degenerate_eps)
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"degenerate_eps must be finite and > 0, got {self.degenerate_eps}.")
        object.__setattr__(self, "degenerate_eps", eps)

    @property
    def n_levels_3d(self) -> int:
        return len(self.resolutions_3d)

    @property
    def n_levels_2d(self) -> int:
        return len(self.resolutions_2d)

    @property
    def output_dim_3d(self) -> int:
        return self.n_levels_3d * self.feature_per_level

    @property
    def output_dim_2d_per_plane(self) -> int:
        return self.n_levels_2d * self.feature_per_level

    @property
    def output_dim(self) -> int:
        return self.output_dim_3d + 3 * self.output_dim_2d_per_plane

    def expected_level_entries(self) -> Dict[str, Tuple[int, ...]]:
        entries_3d = _compute_level_entries(self.resolutions_3d, 3, self.log2_hashmap_size_3d)
        entries_2d = _compute_level_entries(self.resolutions_2d, 2, self.log2_hashmap_size_2d)
        return {
            "xyz": entries_3d,
            "xy": entries_2d,
            "xz": entries_2d,
            "yz": entries_2d,
        }

    def expected_subtable_param_counts(self) -> Tuple[int, int, int, int]:
        entries = self.expected_level_entries()
        fpl = self.feature_per_level
        return (
            sum(entries["xyz"]) * fpl,
            sum(entries["xy"]) * fpl,
            sum(entries["xz"]) * fpl,
            sum(entries["yz"]) * fpl,
        )

    @property
    def expected_total_params(self) -> int:
        return sum(self.expected_subtable_param_counts())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "resolutions_3d": list(self.resolutions_3d),
            "resolutions_2d": list(self.resolutions_2d),
            "log2_hashmap_size_3d": int(self.log2_hashmap_size_3d),
            "log2_hashmap_size_2d": int(self.log2_hashmap_size_2d),
            "feature_per_level": int(self.feature_per_level),
            "plane_order": list(self.plane_order),
            "padding_ratio": float(self.padding_ratio),
            "degenerate_eps": float(self.degenerate_eps),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolHashGridConfig":
        return cls(
            resolutions_3d=tuple(int(v) for v in data["resolutions_3d"]),
            resolutions_2d=tuple(int(v) for v in data["resolutions_2d"]),
            log2_hashmap_size_3d=int(data["log2_hashmap_size_3d"]),
            log2_hashmap_size_2d=int(data["log2_hashmap_size_2d"]),
            feature_per_level=int(data["feature_per_level"]),
            plane_order=tuple(str(v) for v in data.get("plane_order", PLANE_ORDER)),
            padding_ratio=float(data.get("padding_ratio", DEFAULT_HASH_PADDING_RATIO)),
            degenerate_eps=float(data.get("degenerate_eps", DEFAULT_DEGENERATE_EPS)),
        )


@dataclass
class SmolHashBound:
    """Persistent spatial normalization box for Smol-GS Binary Hash Grid.

    Stored separately from Step 4's geometry SmolAABB so Hash Grid coordinate
    normalization remains decoupled from octree bounds and frozen across Stage 4/5.
    """

    bound_min: torch.Tensor
    bound_max: torch.Tensor
    padding_ratio: float = DEFAULT_HASH_PADDING_RATIO
    degenerate_eps: float = DEFAULT_DEGENERATE_EPS
    is_frozen: bool = True

    def __post_init__(self) -> None:
        validate_hash_bound(self)

    @property
    def device(self) -> torch.device:
        return self.bound_min.device

    @property
    def dtype(self) -> torch.dtype:
        return self.bound_min.dtype

    @property
    def extent(self) -> torch.Tensor:
        return self.bound_max - self.bound_min

    def to(self, device: Optional[Union[str, torch.device]] = None) -> "SmolHashBound":
        target_dev = self.device if device is None else torch.device(device)
        return SmolHashBound(
            bound_min=self.bound_min.to(device=target_dev, dtype=torch.float32),
            bound_max=self.bound_max.to(device=target_dev, dtype=torch.float32),
            padding_ratio=float(self.padding_ratio),
            degenerate_eps=float(self.degenerate_eps),
            is_frozen=bool(self.is_frozen),
        )

    def freeze(self) -> "SmolHashBound":
        return SmolHashBound(
            bound_min=self.bound_min.detach().clone(),
            bound_max=self.bound_max.detach().clone(),
            padding_ratio=float(self.padding_ratio),
            degenerate_eps=float(self.degenerate_eps),
            is_frozen=True,
        )

    def to_dict(self) -> Dict[str, Any]:
        bmin_cpu = self.bound_min.detach().to(device="cpu", dtype=torch.float32)
        bmax_cpu = self.bound_max.detach().to(device="cpu", dtype=torch.float32)
        return {
            "format": "smol_hash_bound_v1",
            "dtype": "float32",
            "bound_min": [float(v) for v in bmin_cpu.tolist()],
            "bound_max": [float(v) for v in bmax_cpu.tolist()],
            "bound_min_hex": bmin_cpu.numpy().astype("<f4").tobytes().hex(),
            "bound_max_hex": bmax_cpu.numpy().astype("<f4").tobytes().hex(),
            "padding_ratio": float(self.padding_ratio),
            "degenerate_eps": float(self.degenerate_eps),
            "is_frozen": bool(self.is_frozen),
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        device: Optional[Union[str, torch.device]] = None,
    ) -> "SmolHashBound":
        if not isinstance(data, dict) or data.get("format") != "smol_hash_bound_v1":
            raise ValueError("Invalid SmolHashBound dict format; expected 'smol_hash_bound_v1'.")
        target_dev = torch.device("cpu") if device is None else torch.device(device)
        if "bound_min_hex" in data and "bound_max_hex" in data:
            bmin_np = np.frombuffer(bytes.fromhex(data["bound_min_hex"]), dtype="<f4").copy()
            bmax_np = np.frombuffer(bytes.fromhex(data["bound_max_hex"]), dtype="<f4").copy()
            bmin = torch.from_numpy(bmin_np).to(device=target_dev, dtype=torch.float32)
            bmax = torch.from_numpy(bmax_np).to(device=target_dev, dtype=torch.float32)
        else:
            bmin = torch.tensor(data["bound_min"], dtype=torch.float32, device=target_dev)
            bmax = torch.tensor(data["bound_max"], dtype=torch.float32, device=target_dev)
        return cls(
            bound_min=bmin,
            bound_max=bmax,
            padding_ratio=float(data.get("padding_ratio", DEFAULT_HASH_PADDING_RATIO)),
            degenerate_eps=float(data.get("degenerate_eps", DEFAULT_DEGENERATE_EPS)),
            is_frozen=bool(data.get("is_frozen", True)),
        )


def validate_hash_bound(hash_bound: SmolHashBound) -> None:
    """Validate SmolHashBound shapes, dtypes, finiteness, and strict positive extent."""
    if not isinstance(hash_bound, SmolHashBound):
        raise TypeError(f"Expected SmolHashBound, got {type(hash_bound).__name__}.")
    for name, t in (("bound_min", hash_bound.bound_min), ("bound_max", hash_bound.bound_max)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
        if tuple(t.shape) != (3,):
            raise ValueError(f"{name} must have shape (3,), got {tuple(t.shape)}.")
        if t.dtype != torch.float32:
            raise ValueError(f"{name} must have dtype torch.float32, got {t.dtype}.")
        if not torch.isfinite(t).all():
            raise ValueError(f"{name} contains NaN or Inf values.")
    if hash_bound.bound_min.device != hash_bound.bound_max.device:
        raise ValueError(
            f"bound_min ({hash_bound.bound_min.device}) and bound_max "
            f"({hash_bound.bound_max.device}) must live on the same device."
        )
    if not torch.all(hash_bound.bound_max > hash_bound.bound_min):
        raise ValueError(
            f"Hash bound must satisfy bound_max > bound_min on all axes, got "
            f"min={hash_bound.bound_min.tolist()}, max={hash_bound.bound_max.tolist()}."
        )
    if not math.isfinite(hash_bound.padding_ratio) or hash_bound.padding_ratio < 0.0:
        raise ValueError(f"padding_ratio must be finite and >= 0, got {hash_bound.padding_ratio}.")
    if not math.isfinite(hash_bound.degenerate_eps) or hash_bound.degenerate_eps <= 0.0:
        raise ValueError(f"degenerate_eps must be finite and > 0, got {hash_bound.degenerate_eps}.")


@torch.no_grad()
def compute_hash_bound(
    xyz_or_aabb: Union[torch.Tensor, SmolAABB],
    padding_ratio: float = DEFAULT_HASH_PADDING_RATIO,
    degenerate_eps: float = DEFAULT_DEGENERATE_EPS,
    freeze: bool = True,
) -> SmolHashBound:
    """Compute global SmolHashBound from full-scene xyz [N, 3] or SmolAABB.

    Steps (Step 6.2 §6.3):
      1. Extract per-axis min/max in float64.
      2. Guard degenerate axes whose span < degenerate_eps around midpoint.
      3. Expand both ends by padding_ratio * guarded_span (default 10%).
      4. Convert to float32 and guarantee strict float32 inequality bound_max > bound_min.
    """
    pad = float(padding_ratio)
    eps = float(degenerate_eps)
    if not math.isfinite(pad) or pad < 0.0:
        raise ValueError(f"padding_ratio must be finite and >= 0, got {padding_ratio}.")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"degenerate_eps must be finite and > 0, got {degenerate_eps}.")

    if isinstance(xyz_or_aabb, SmolAABB):
        raw_min = xyz_or_aabb.xyz_min.detach().to(dtype=torch.float64)
        raw_max = xyz_or_aabb.xyz_max.detach().to(dtype=torch.float64)
        target_dev = xyz_or_aabb.device
    elif isinstance(xyz_or_aabb, torch.Tensor):
        xyz = xyz_or_aabb.detach()
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"xyz must have shape [N, 3], got {tuple(xyz.shape)}.")
        if xyz.shape[0] == 0:
            raise ValueError("Cannot compute hash bound from empty point cloud (N=0).")
        if not xyz.is_floating_point():
            raise ValueError(f"xyz must be floating point, got {xyz.dtype}.")
        if not torch.isfinite(xyz).all():
            raise ValueError("xyz contains NaN or Inf values.")
        target_dev = xyz.device
        xyz_f64 = xyz.to(dtype=torch.float64)
        raw_min = xyz_f64.min(dim=0).values
        raw_max = xyz_f64.max(dim=0).values
    else:
        raise TypeError(
            f"Expected torch.Tensor [N, 3] or SmolAABB, got {type(xyz_or_aabb).__name__}."
        )

    span = raw_max - raw_min
    mid = 0.5 * (raw_min + raw_max)
    guarded_span = torch.clamp_min(span, eps)
    half_extent = 0.5 * guarded_span * (1.0 + 2.0 * pad)

    bmin_f32 = (mid - half_extent).to(device=target_dev, dtype=torch.float32)
    bmax_f32 = (mid + half_extent).to(device=target_dev, dtype=torch.float32)

    # Guard against float32 rounding collapse on large-offset degenerate axes (e.g. x=100.0, eps=1e-12)
    collapsed = bmax_f32 <= bmin_f32
    if bool(collapsed.any()):
        for axis in range(3):
            if bool(collapsed[axis]):
                center_f32 = mid[axis].to(device=target_dev, dtype=torch.float32)
                bmin_f32[axis] = torch.nextafter(
                    center_f32,
                    torch.tensor(float("-inf"), dtype=torch.float32, device=target_dev),
                )
                bmax_f32[axis] = torch.nextafter(
                    center_f32,
                    torch.tensor(float("inf"), dtype=torch.float32, device=target_dev),
                )

    return SmolHashBound(
        bound_min=bmin_f32,
        bound_max=bmax_f32,
        padding_ratio=pad,
        degenerate_eps=eps,
        is_frozen=bool(freeze),
    )


def normalize_hash_coordinates(
    xyz: torch.Tensor,
    hash_bound: SmolHashBound,
    detach_coords: bool = True,
    clamp_to_unit: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Normalize world-space xyz [N, 3] into [0, 1]^3 using persistent SmolHashBound.

    Statistics about out-of-bounds points (before clamping) are always collected
    using detached values so callers can detect range drift without blocking gradients
    when detach_coords=False in diagnostic tests.
    """
    if not isinstance(xyz, torch.Tensor):
        raise TypeError(f"xyz must be a torch.Tensor, got {type(xyz).__name__}.")
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must have shape [N, 3], got {tuple(xyz.shape)}.")
    if xyz.dtype != torch.float32:
        raise ValueError(f"xyz must have dtype torch.float32, got {xyz.dtype}.")
    if not torch.isfinite(xyz).all():
        raise ValueError("xyz contains NaN or Inf values.")

    validate_hash_bound(hash_bound)
    if xyz.device != hash_bound.device:
        raise ValueError(
            f"Device mismatch: xyz is on {xyz.device}, hash_bound is on {hash_bound.device}."
        )

    num_pts = int(xyz.shape[0])
    if num_pts == 0:
        empty = torch.empty((0, 3), dtype=torch.float32, device=xyz.device)
        return empty, {
            "num_points": 0,
            "oob_point_count": 0,
            "oob_ratio": 0.0,
            "oob_below_count": 0,
            "oob_above_count": 0,
            "detached": bool(detach_coords),
            "clamped": bool(clamp_to_unit),
        }

    bmin = hash_bound.bound_min.detach().unsqueeze(0)
    bmax = hash_bound.bound_max.detach().unsqueeze(0)
    extent = bmax - bmin

    xyz_used = xyz.detach() if detach_coords else xyz
    raw_norm = (xyz_used - bmin) / extent

    with torch.no_grad():
        below_mask = raw_norm < 0.0
        above_mask = raw_norm > 1.0
        oob_point_mask = (below_mask | above_mask).any(dim=-1)
        oob_point_count = int(oob_point_mask.sum().item())
        oob_below_count = int(below_mask.any(dim=-1).sum().item())
        oob_above_count = int(above_mask.any(dim=-1).sum().item())

    norm_coords = torch.clamp(raw_norm, min=0.0, max=1.0) if clamp_to_unit else raw_norm
    stats = {
        "num_points": num_pts,
        "oob_point_count": oob_point_count,
        "oob_ratio": float(oob_point_count) / float(num_pts),
        "oob_below_count": oob_below_count,
        "oob_above_count": oob_above_count,
        "detached": bool(detach_coords),
        "clamped": bool(clamp_to_unit),
    }
    return norm_coords, stats


class SmolBinaryHashGrid(nn.Module):
    """Smol-GS mixed 3D + 2D Binary Hash Grid reusing HAC's GridEncoder & STE_binary.

    Subtables and concatenation order strictly match Appendix A.4 & HAC:
      [encoding_xyz(u_xyz), encoding_xy(u_xy), encoding_xz(u_xz), encoding_yz(u_yz)]
    producing [N, 96] float32 features by default.
    """

    def __init__(
        self,
        config: Optional[SmolHashGridConfig] = None,
        hash_bound: Optional[SmolHashBound] = None,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        self.config = config if config is not None else SmolHashGridConfig()
        target_dev = torch.device(device)

        cfg = self.config
        self.encoding_xyz = GridEncoder(
            num_dim=3,
            n_features=cfg.feature_per_level,
            resolutions_list=cfg.resolutions_3d,
            log2_hashmap_size=cfg.log2_hashmap_size_3d,
            ste_binary=True,
            ste_multistep=False,
            add_noise=False,
            Q=1,
        )
        self.encoding_xy = GridEncoder(
            num_dim=2,
            n_features=cfg.feature_per_level,
            resolutions_list=cfg.resolutions_2d,
            log2_hashmap_size=cfg.log2_hashmap_size_2d,
            ste_binary=True,
            ste_multistep=False,
            add_noise=False,
            Q=1,
        )
        self.encoding_xz = GridEncoder(
            num_dim=2,
            n_features=cfg.feature_per_level,
            resolutions_list=cfg.resolutions_2d,
            log2_hashmap_size=cfg.log2_hashmap_size_2d,
            ste_binary=True,
            ste_multistep=False,
            add_noise=False,
            Q=1,
        )
        self.encoding_yz = GridEncoder(
            num_dim=2,
            n_features=cfg.feature_per_level,
            resolutions_list=cfg.resolutions_2d,
            log2_hashmap_size=cfg.log2_hashmap_size_2d,
            ste_binary=True,
            ste_multistep=False,
            add_noise=False,
            Q=1,
        )
        self.output_dim: int = (
            self.encoding_xyz.output_dim
            + self.encoding_xy.output_dim
            + self.encoding_xz.output_dim
            + self.encoding_yz.output_dim
        )

        # Register persistent hash_bound buffers inside state_dict
        self.register_buffer("_has_hash_bound", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("_hash_bound_min", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("_hash_bound_max", torch.ones(3, dtype=torch.float32))
        self.hash_bound_padding_ratio: float = cfg.padding_ratio
        self.hash_bound_degenerate_eps: float = cfg.degenerate_eps

        self.to(target_dev)
        if hash_bound is not None:
            self.set_hash_bound(hash_bound)

    def extra_repr(self) -> str:
        counts = self.subtable_param_counts()
        return (
            f"output_dim={self.output_dim}, feature_per_level={self.config.feature_per_level}, "
            f"log2=(3D:{self.config.log2_hashmap_size_3d}, 2D:{self.config.log2_hashmap_size_2d}), "
            f"subtable_params={counts}, total_params={sum(counts)}, "
            f"has_bound={bool(self._has_hash_bound.item())}"
        )

    def _subtables(self) -> Tuple[Tuple[str, GridEncoder], ...]:
        return (
            ("xyz", self.encoding_xyz),
            ("xy", self.encoding_xy),
            ("xz", self.encoding_xz),
            ("yz", self.encoding_yz),
        )

    def subtable_param_counts(self) -> Tuple[int, int, int, int]:
        return tuple(int(enc.params.numel()) for _, enc in self._subtables())  # type: ignore[return-value]

    @property
    def total_params(self) -> int:
        return sum(self.subtable_param_counts())

    @property
    def has_hash_bound(self) -> bool:
        return bool(self._has_hash_bound.item())

    def get_hash_bound(self) -> SmolHashBound:
        if not self.has_hash_bound:
            raise RuntimeError(
                "SmolBinaryHashGrid has no frozen hash_bound set. Call set_hash_bound() "
                "or init_hash_bound_from_xyz() before querying world coordinates."
            )
        return SmolHashBound(
            bound_min=self._hash_bound_min.detach().clone(),
            bound_max=self._hash_bound_max.detach().clone(),
            padding_ratio=float(self.hash_bound_padding_ratio),
            degenerate_eps=float(self.hash_bound_degenerate_eps),
            is_frozen=True,
        )

    @torch.no_grad()
    def set_hash_bound(self, hash_bound: SmolHashBound) -> SmolHashBound:
        validate_hash_bound(hash_bound)
        target_dev = self.encoding_xyz.params.device
        aligned = hash_bound.to(device=target_dev).freeze()
        self._hash_bound_min.copy_(aligned.bound_min)
        self._hash_bound_max.copy_(aligned.bound_max)
        self._has_hash_bound.fill_(True)
        self.hash_bound_padding_ratio = float(aligned.padding_ratio)
        self.hash_bound_degenerate_eps = float(aligned.degenerate_eps)
        return aligned

    @torch.no_grad()
    def init_hash_bound_from_xyz(
        self,
        xyz_or_aabb: Union[torch.Tensor, SmolAABB],
        padding_ratio: Optional[float] = None,
        degenerate_eps: Optional[float] = None,
    ) -> SmolHashBound:
        pad = self.config.padding_ratio if padding_ratio is None else float(padding_ratio)
        eps = self.config.degenerate_eps if degenerate_eps is None else float(degenerate_eps)
        bound = compute_hash_bound(xyz_or_aabb, padding_ratio=pad, degenerate_eps=eps, freeze=True)
        return self.set_hash_bound(bound)

    def get_latent_params(self, flat: bool = False) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        """Return latent float32 trainable parameters (distinct from binary weights)."""
        if flat:
            return torch.cat([enc.params.reshape(-1) for _, enc in self._subtables()], dim=0)
        return {name: enc.params for name, enc in self._subtables()}

    def get_binary_params(self, flat: bool = False) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        """Return actual binary {-1.0, +1.0} weights used in forward via STE_binary."""
        binaries = {name: STE_binary.apply(enc.params) for name, enc in self._subtables()}
        if flat:
            return torch.cat([binaries[name].reshape(-1) for name, _ in self._subtables()], dim=0)
        return binaries

    @torch.no_grad()
    def set_binary_weights_from_flat(self, flat_binary: torch.Tensor) -> None:
        """Overwrite all 4 subtable parameters directly from decoded {-1.0, +1.0} tensor."""
        if flat_binary.ndim != 1 or int(flat_binary.numel()) != self.total_params:
            raise ValueError(
                f"Expected flat binary tensor of length {self.total_params}, "
                f"got shape {tuple(flat_binary.shape)}."
            )
        valid_mask = (flat_binary == -1.0) | (flat_binary == 1.0)
        if not bool(valid_mask.all()):
            raise ValueError("Decoded hash weights must strictly belong to {-1.0, +1.0}.")
        offset = 0
        for _, enc in self._subtables():
            n_elem = int(enc.params.numel())
            target_dev = enc.params.device
            target_dtype = enc.params.dtype
            sliced = flat_binary[offset : offset + n_elem].view_as(enc.params).to(
                device=target_dev, dtype=target_dtype
            )
            enc.params.data.copy_(sliced)
            offset += n_elem

    def parameter_summary(self) -> Dict[str, Any]:
        counts = self.subtable_param_counts()
        total = sum(counts)
        entries_3d = sum(_compute_level_entries(self.config.resolutions_3d, 3, self.config.log2_hashmap_size_3d))
        entries_2d = sum(_compute_level_entries(self.config.resolutions_2d, 2, self.config.log2_hashmap_size_2d))
        packed_bytes = (total + 7) // 8
        padding_bits = (8 - (total % 8)) % 8
        return {
            "entries_3d": int(entries_3d),
            "entries_2d_per_plane": int(entries_2d),
            "total_entries": int(entries_3d + 3 * entries_2d),
            "subtable_params": {name: int(c) for (name, _), c in zip(self._subtables(), counts)},
            "total_params": int(total),
            "latent_float32_bytes": int(total * 4),
            "latent_float32_mb": float(total * 4) / (1024.0 * 1024.0),
            "theoretical_1bit_bytes": float(total) / 8.0,
            "theoretical_1bit_mb": float(total) / 8.0 / (1024.0 * 1024.0),
            "packed_bitstream_bytes": int(packed_bytes),
            "packed_padding_bits": int(padding_bits),
            "output_dim": int(self.output_dim),
        }

    def measure_binary_hash_entropy(self) -> Dict[str, float]:
        """Compute optional Bernoulli entropy estimate (separate from raw 1-bit packing)."""
        flat_bin = self.get_binary_params(flat=True)
        bits_01 = (flat_bin + 1.0) * 0.5
        prob_1, ttl_bits, ttl_mb, ttl_num = get_binary_vxl_size(bits_01)
        return {
            "prob_positive_one": float(prob_1.item()),
            "bernoulli_entropy_bits": float(ttl_bits.item()),
            "bernoulli_entropy_bytes": float(ttl_bits.item()) / 8.0,
            "bernoulli_entropy_mb": float(ttl_mb),
            "total_params": int(ttl_num),
        }

    def _encode_normalized_chunk(self, u: torch.Tensor) -> torch.Tensor:
        u_x, u_y, u_z = torch.chunk(u, 3, dim=-1)
        out_xyz = self.encoding_xyz(u)
        out_xy = self.encoding_xy(torch.cat([u_x, u_y], dim=-1))
        out_xz = self.encoding_xz(torch.cat([u_x, u_z], dim=-1))
        out_yz = self.encoding_yz(torch.cat([u_y, u_z], dim=-1))
        return torch.cat([out_xyz, out_xy, out_xz, out_yz], dim=-1)

    def forward(
        self,
        xyz: torch.Tensor,
        hash_bound: Optional[SmolHashBound] = None,
        coords_normalized: bool = False,
        detach_coords: bool = True,
        chunk_size: Optional[int] = None,
        return_stats: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Query [N, 96] spatial context features from world or normalized [0, 1] coords."""
        if not isinstance(xyz, torch.Tensor):
            raise TypeError(f"xyz must be a torch.Tensor, got {type(xyz).__name__}.")
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"xyz must have shape [N, 3], got {tuple(xyz.shape)}.")
        if xyz.dtype != torch.float32:
            raise ValueError(f"xyz must have dtype torch.float32, got {xyz.dtype}.")
        if not xyz.is_cuda:
            raise ValueError(
                f"SmolBinaryHashGrid requires CUDA tensors for _gridencoder, got {xyz.device}."
            )
        if not torch.isfinite(xyz).all():
            raise ValueError("xyz contains NaN or Inf values.")
        if xyz.device != self.encoding_xyz.params.device:
            raise ValueError(
                f"Device mismatch: xyz is on {xyz.device}, grid is on "
                f"{self.encoding_xyz.params.device}."
            )

        if chunk_size is not None:
            _validate_positive_int("chunk_size", chunk_size, min_val=1)

        with torch.cuda.amp.autocast(enabled=False):
            if coords_normalized:
                u_in = xyz.detach() if detach_coords else xyz
                with torch.no_grad():
                    below_mask = u_in < 0.0
                    above_mask = u_in > 1.0
                    oob_mask = (below_mask | above_mask).any(dim=-1)
                    norm_stats: Dict[str, Any] = {
                        "num_points": int(xyz.shape[0]),
                        "oob_point_count": int(oob_mask.sum().item()),
                        "oob_ratio": float(oob_mask.sum().item()) / float(max(int(xyz.shape[0]), 1)),
                        "oob_below_count": int(below_mask.any(dim=-1).sum().item()),
                        "oob_above_count": int(above_mask.any(dim=-1).sum().item()),
                        "detached": bool(detach_coords),
                        "clamped": True,
                    }
                u = torch.clamp(u_in, min=0.0, max=1.0)
            else:
                active_bound = self.get_hash_bound() if hash_bound is None else hash_bound
                u, norm_stats = normalize_hash_coordinates(
                    xyz=xyz,
                    hash_bound=active_bound,
                    detach_coords=detach_coords,
                    clamp_to_unit=True,
                )

            num_pts = int(u.shape[0])
            if num_pts == 0:
                out = torch.empty((0, self.output_dim), dtype=torch.float32, device=u.device)
            elif chunk_size is None or num_pts <= int(chunk_size):
                out = self._encode_normalized_chunk(u)
            else:
                parts = [
                    self._encode_normalized_chunk(u[start : start + int(chunk_size)])
                    for start in range(0, num_pts, int(chunk_size))
                ]
                out = torch.cat(parts, dim=0)

        if return_stats:
            return out, norm_stats
        return out


def pack_binary_weights(
    binary_weights_1d: Union[torch.Tensor, np.ndarray],
    bitorder: str = "little",
) -> Tuple[bytes, int, int]:
    """Pack 1D binary {-1.0, +1.0} weights into 1-bit-per-weight bytes.

    Returns (packed_bytes, total_params, padding_bits) where +1.0 -> bit 1, -1.0 -> bit 0.
    Trailing padding bits in the final byte are always zero-filled.
    """
    if bitorder not in _BITORDER_TO_FLAG:
        raise ValueError(f"Unsupported bitorder {bitorder!r}; expected 'little' or 'big'.")
    if isinstance(binary_weights_1d, torch.Tensor):
        arr = binary_weights_1d.detach().to(device="cpu", dtype=torch.float32).numpy()
    else:
        arr = np.asarray(binary_weights_1d, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D binary weight array, got shape {arr.shape}.")
    total_params = int(arr.size)
    if total_params == 0:
        raise ValueError("Cannot pack empty binary weights.")
    if not np.all((arr == -1.0) | (arr == 1.0)):
        raise ValueError("Binary weights must strictly equal -1.0 or +1.0 before packing.")

    bits = (arr > 0.0).astype(np.uint8)
    packed = np.packbits(bits, bitorder=bitorder)  # type: ignore[arg-type]
    padding_bits = (8 - (total_params % 8)) % 8
    return packed.tobytes(), total_params, padding_bits


def unpack_binary_weights(
    packed_bytes: bytes,
    total_params: int,
    padding_bits: int,
    bitorder: str = "little",
) -> np.ndarray:
    """Unpack 1-bit packed bytes back into float32 {-1.0, +1.0} weights."""
    if bitorder not in _BITORDER_TO_FLAG:
        raise ValueError(f"Unsupported bitorder {bitorder!r}; expected 'little' or 'big'.")
    total = _validate_positive_int("total_params", total_params, min_val=1)
    pad = _validate_positive_int("padding_bits", padding_bits, min_val=0)
    expected_pad = (8 - (total % 8)) % 8
    if pad != expected_pad:
        raise ValueError(
            f"padding_bits mismatch: expected {expected_pad} for total_params={total}, got {pad}."
        )
    expected_bytes = (total + 7) // 8
    if len(packed_bytes) != expected_bytes:
        raise ValueError(
            f"Packed payload byte length mismatch: expected {expected_bytes}, got {len(packed_bytes)}."
        )

    packed_arr = np.frombuffer(packed_bytes, dtype=np.uint8)
    bits_full = np.unpackbits(packed_arr, bitorder=bitorder)  # type: ignore[arg-type]
    if pad > 0:
        trailing = bits_full[total : total + pad]
        if np.any(trailing != 0):
            raise ValueError("Corrupted bitpack payload: non-zero trailing padding bits detected.")
    bits = bits_full[:total]
    weights = np.where(bits > 0, 1.0, -1.0).astype(np.float32)
    return weights


def export_binary_hash(
    hash_grid: SmolBinaryHashGrid,
    include_bound: bool = True,
    bitorder: str = "little",
) -> bytes:
    """Serialize SmolBinaryHashGrid actual binary {-1, +1} weights into compact SMOLBH01 container."""
    if not isinstance(hash_grid, SmolBinaryHashGrid):
        raise TypeError(f"Expected SmolBinaryHashGrid, got {type(hash_grid).__name__}.")
    if bitorder not in _BITORDER_TO_FLAG:
        raise ValueError(f"Unsupported bitorder {bitorder!r}; expected 'little' or 'big'.")

    cfg = hash_grid.config
    flat_binary = hash_grid.get_binary_params(flat=True)
    packed_bytes, total_params, padding_bits = pack_binary_weights(flat_binary, bitorder=bitorder)
    subtable_lengths = hash_grid.subtable_param_counts()
    if sum(subtable_lengths) != total_params:
        raise RuntimeError("Internal subtable param count mismatch.")

    has_bound = bool(include_bound and hash_grid.has_hash_bound)
    if include_bound and not hash_grid.has_hash_bound:
        raise RuntimeError(
            "include_bound=True requested, but hash_grid has no frozen SmolHashBound."
        )

    res_bytes = struct.pack(
        f"<{cfg.n_levels_3d}I{cfg.n_levels_2d}I",
        *cfg.resolutions_3d,
        *cfg.resolutions_2d,
    )
    bound_bytes = b""
    if has_bound:
        hb = hash_grid.get_hash_bound()
        bmin_cpu = hb.bound_min.detach().to(device="cpu", dtype=torch.float32).tolist()
        bmax_cpu = hb.bound_max.detach().to(device="cpu", dtype=torch.float32).tolist()
        bound_bytes = _BOUND_STRUCT.pack(*bmin_cpu, *bmax_cpu)
        pad_ratio = float(hb.padding_ratio)
        deg_eps = float(hb.degenerate_eps)
    else:
        pad_ratio = float(cfg.padding_ratio)
        deg_eps = float(cfg.degenerate_eps)

    header_no_crc = _BINARY_HASH_HEADER_STRUCT.pack(
        BINARY_HASH_MAGIC,
        BINARY_HASH_VERSION,
        0,  # flags
        ENCODING_MODE_RAW_BITPACK,
        _BITORDER_TO_FLAG[bitorder],
        0,  # plane_order_flag=0 -> ("xyz", "xy", "xz", "yz")
        cfg.feature_per_level,
        cfg.log2_hashmap_size_3d,
        cfg.log2_hashmap_size_2d,
        1 if has_bound else 0,
        padding_bits,
        cfg.n_levels_3d,
        cfg.n_levels_2d,
        pad_ratio,
        deg_eps,
        total_params,
        len(packed_bytes),
        *subtable_lengths,
        0,  # placeholder crc32
    )
    body = res_bytes + bound_bytes + packed_bytes
    crc_val = zlib.crc32(header_no_crc[:-4] + body) & 0xFFFFFFFF
    header = header_no_crc[:-4] + struct.pack("<I", crc_val)
    return header + body


def load_binary_hash(
    payload: bytes,
    device: Union[str, torch.device] = "cuda",
    target_grid: Optional[SmolBinaryHashGrid] = None,
) -> Tuple[SmolBinaryHashGrid, Dict[str, Any]]:
    """Deserialize SMOLBH01 bytes into a standalone SmolBinaryHashGrid (or populate target_grid)."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}.")
    raw = bytes(payload)
    if len(raw) < _BINARY_HASH_HEADER_STRUCT.size:
        raise ValueError(
            f"Truncated binary hash payload: {len(raw)} bytes < header {_BINARY_HASH_HEADER_STRUCT.size}."
        )

    header_bytes = raw[: _BINARY_HASH_HEADER_STRUCT.size]
    unpacked = _BINARY_HASH_HEADER_STRUCT.unpack(header_bytes)
    (
        magic,
        version,
        flags,
        encoding_mode,
        bitorder_flag,
        plane_order_flag,
        feature_per_level,
        log2_3d,
        log2_2d,
        has_bound_flag,
        padding_bits,
        n_levels_3d,
        n_levels_2d,
        pad_ratio,
        deg_eps,
        total_params,
        num_packed_bytes,
        len_xyz,
        len_xy,
        len_xz,
        len_yz,
        stored_crc,
    ) = unpacked

    if magic != BINARY_HASH_MAGIC:
        raise ValueError(f"Invalid magic {magic!r}; expected {BINARY_HASH_MAGIC!r}.")
    if version != BINARY_HASH_VERSION:
        raise ValueError(f"Unsupported binary hash version {version}; expected {BINARY_HASH_VERSION}.")
    if flags != 0:
        raise ValueError(f"Unsupported non-zero flags {flags}.")
    if encoding_mode != ENCODING_MODE_RAW_BITPACK:
        raise ValueError(f"Unsupported encoding_mode {encoding_mode}.")
    if bitorder_flag not in _FLAG_TO_BITORDER:
        raise ValueError(f"Invalid bitorder_flag {bitorder_flag}.")
    if plane_order_flag != 0:
        raise ValueError(f"Unsupported plane_order_flag {plane_order_flag}.")
    if has_bound_flag not in (0, 1):
        raise ValueError(f"Invalid has_bound flag {has_bound_flag}.")

    body = raw[_BINARY_HASH_HEADER_STRUCT.size :]
    computed_crc = zlib.crc32(header_bytes[:-4] + body) & 0xFFFFFFFF
    if computed_crc != stored_crc:
        raise ValueError(
            f"CRC32 checksum mismatch: expected 0x{stored_crc:08x}, computed 0x{computed_crc:08x}."
        )

    res_struct = struct.Struct(f"<{n_levels_3d}I{n_levels_2d}I")
    expected_body_len = res_struct.size + (_BOUND_STRUCT.size if has_bound_flag else 0) + num_packed_bytes
    if len(body) != expected_body_len:
        raise ValueError(
            f"Payload length mismatch: expected body {expected_body_len} bytes, got {len(body)} bytes."
        )

    offset = 0
    res_vals = res_struct.unpack(body[offset : offset + res_struct.size])
    offset += res_struct.size
    resolutions_3d = tuple(int(v) for v in res_vals[:n_levels_3d])
    resolutions_2d = tuple(int(v) for v in res_vals[n_levels_3d:])

    cfg = SmolHashGridConfig(
        resolutions_3d=resolutions_3d,
        resolutions_2d=resolutions_2d,
        log2_hashmap_size_3d=log2_3d,
        log2_hashmap_size_2d=log2_2d,
        feature_per_level=feature_per_level,
        plane_order=PLANE_ORDER,
        padding_ratio=pad_ratio,
        degenerate_eps=deg_eps,
    )
    subtable_lengths = (int(len_xyz), int(len_xy), int(len_xz), int(len_yz))
    if subtable_lengths != cfg.expected_subtable_param_counts() or total_params != cfg.expected_total_params:
        raise ValueError(
            f"Subtable parameter layout {subtable_lengths} (total={total_params}) does not match "
            f"config expectation {cfg.expected_subtable_param_counts()}."
        )

    target_dev = torch.device(device)
    loaded_bound: Optional[SmolHashBound] = None
    if has_bound_flag:
        b_vals = _BOUND_STRUCT.unpack(body[offset : offset + _BOUND_STRUCT.size])
        offset += _BOUND_STRUCT.size
        bmin = torch.tensor(b_vals[:3], dtype=torch.float32, device=target_dev)
        bmax = torch.tensor(b_vals[3:], dtype=torch.float32, device=target_dev)
        loaded_bound = SmolHashBound(
            bound_min=bmin,
            bound_max=bmax,
            padding_ratio=pad_ratio,
            degenerate_eps=deg_eps,
            is_frozen=True,
        )

    packed_bytes = body[offset : offset + num_packed_bytes]
    bitorder = _FLAG_TO_BITORDER[bitorder_flag]
    weights_np = unpack_binary_weights(
        packed_bytes=packed_bytes,
        total_params=total_params,
        padding_bits=padding_bits,
        bitorder=bitorder,
    )
    weights_tensor = torch.from_numpy(weights_np).to(device=target_dev, dtype=torch.float32)

    if target_grid is None:
        grid = SmolBinaryHashGrid(config=cfg, hash_bound=loaded_bound, device=target_dev)
    else:
        if target_grid.config != cfg:
            raise ValueError(
                f"target_grid config mismatch: {target_grid.config} != {cfg}."
            )
        grid = target_grid
        if loaded_bound is not None:
            grid.set_hash_bound(loaded_bound)

    grid.set_binary_weights_from_flat(weights_tensor)
    meta = {
        "magic": BINARY_HASH_MAGIC.decode("ascii"),
        "version": int(version),
        "encoding_mode": "raw_bitpack",
        "bitorder": bitorder,
        "config": cfg.to_dict(),
        "total_params": int(total_params),
        "subtable_lengths": subtable_lengths,
        "num_packed_bytes": int(num_packed_bytes),
        "padding_bits": int(padding_bits),
        "total_file_bytes": int(len(raw)),
        "header_bytes": int(_BINARY_HASH_HEADER_STRUCT.size + res_struct.size + (_BOUND_STRUCT.size if has_bound_flag else 0)),
        "has_bound": bool(has_bound_flag),
        "crc32": f"0x{stored_crc:08x}",
    }
    return grid, meta


def save_binary_hash_file(
    path: str,
    hash_grid: SmolBinaryHashGrid,
    include_bound: bool = True,
    bitorder: str = "little",
) -> Dict[str, Any]:
    import os

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = export_binary_hash(hash_grid, include_bound=include_bound, bitorder=bitorder)
    with open(path, "wb") as f:
        f.write(payload)
    summary = hash_grid.parameter_summary()
    summary["file_bytes"] = len(payload)
    summary["overhead_bytes"] = len(payload) - summary["packed_bitstream_bytes"]
    return summary


def load_binary_hash_file(
    path: str,
    device: Union[str, torch.device] = "cuda",
    target_grid: Optional[SmolBinaryHashGrid] = None,
) -> Tuple[SmolBinaryHashGrid, Dict[str, Any]]:
    with open(path, "rb") as f:
        payload = f.read()
    return load_binary_hash(payload, device=device, target_grid=target_grid)
