#
# Smol-GS Coordinate Quantization, AABB, and Dequantization Module (Step 4.3)
#
# Implements the foundational geometry primitives specified in Smol-GS v3
# (arXiv:2512.00850v3) Section 3.1 Eq. (1) and reviewed in docs/step4_2_geometry_design.md:
#   - SmolGeometryConfig
#   - SmolAABB (anisotropic axis-aligned bounding box with bit-exact serialization)
#   - compute_aabb
#   - quantize_xyz
#   - dequantize_xyz
#   - validate_geometry_metadata
#   - compute_quantization_error_stats
#
# Note: Morton code encoding/decoding, binary octree positional encoding, voxel
# deduplication, Occupancy Octree, and Huffman coding are intentionally excluded
# from Step 4.3 and left to subsequent subtasks.
#

import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

MIN_OCTREE_DEPTH = 1
MAX_OCTREE_DEPTH = 20
DEFAULT_OCTREE_DEPTH = 16
DEFAULT_DEGENERATE_EPS = 1e-12

AABB_BINARY_MAGIC = b"SMOLBB01"
_AABB_STRUCT = struct.Struct("<8sBBd6s")
_ALLOWED_FLOAT_DTYPES = (torch.float32, torch.float64)
_ALLOWED_INDEX_DTYPES = (torch.int32, torch.int64)
_AABB_UPDATE_MODES = ("dynamic", "periodic", "frozen")
_DEDUP_POLICIES = ("first", "nearest_center", "max_score")
_OOB_MODES = ("raise", "clamp")


@dataclass(frozen=True)
class SmolGeometryConfig:
    """Unified geometry configuration from which all octree dimensions derive."""

    octree_depth: int = DEFAULT_OCTREE_DEPTH
    octree_embedding_dim: int = 8
    degenerate_eps: float = DEFAULT_DEGENERATE_EPS
    aabb_update_mode: str = "dynamic"
    aabb_update_interval: int = 100
    dedup_policy: str = "first"

    def __post_init__(self) -> None:
        if not isinstance(self.octree_depth, int) or isinstance(self.octree_depth, bool):
            raise TypeError(f"octree_depth must be an int, got {type(self.octree_depth).__name__}.")
        if not (MIN_OCTREE_DEPTH <= self.octree_depth <= MAX_OCTREE_DEPTH):
            raise ValueError(
                f"octree_depth must lie in [{MIN_OCTREE_DEPTH}, {MAX_OCTREE_DEPTH}], "
                f"got {self.octree_depth}."
            )
        if not isinstance(self.octree_embedding_dim, int) or isinstance(self.octree_embedding_dim, bool):
            raise TypeError(
                f"octree_embedding_dim must be an int, got {type(self.octree_embedding_dim).__name__}."
            )
        if self.octree_embedding_dim <= 0:
            raise ValueError(
                f"octree_embedding_dim must be positive, got {self.octree_embedding_dim}."
            )
        if not math.isfinite(self.degenerate_eps) or self.degenerate_eps < 0.0:
            raise ValueError(
                f"degenerate_eps must be finite and >= 0, got {self.degenerate_eps}."
            )
        if self.aabb_update_mode not in _AABB_UPDATE_MODES:
            raise ValueError(
                f"Unsupported aabb_update_mode {self.aabb_update_mode!r}; "
                f"expected one of {_AABB_UPDATE_MODES}."
            )
        if (
            not isinstance(self.aabb_update_interval, int)
            or isinstance(self.aabb_update_interval, bool)
            or self.aabb_update_interval < 1
        ):
            raise ValueError(
                f"aabb_update_interval must be an integer >= 1, got {self.aabb_update_interval}."
            )
        if self.dedup_policy not in _DEDUP_POLICIES:
            raise ValueError(
                f"Unsupported dedup_policy {self.dedup_policy!r}; "
                f"expected one of {_DEDUP_POLICIES}."
            )

    @property
    def grid_resolution(self) -> int:
        return 1 << self.octree_depth

    @property
    def max_voxel_index(self) -> int:
        return self.grid_resolution - 1

    @property
    def morton_code_dim(self) -> int:
        return 3 * self.octree_depth


def _validate_depth(depth: int) -> int:
    if not isinstance(depth, int) or isinstance(depth, bool):
        raise TypeError(f"depth must be an int, got {type(depth).__name__}.")
    if not (MIN_OCTREE_DEPTH <= depth <= MAX_OCTREE_DEPTH):
        raise ValueError(
            f"depth must lie in [{MIN_OCTREE_DEPTH}, {MAX_OCTREE_DEPTH}], got {depth}."
        )
    return depth


def _dtype_to_str(dtype: torch.dtype) -> str:
    if dtype == torch.float32:
        return "float32"
    if dtype == torch.float64:
        return "float64"
    raise ValueError(f"Unsupported floating dtype {dtype}; expected float32 or float64.")


def _str_to_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"Unsupported dtype string {name!r}; expected 'float32' or 'float64'.")


@dataclass
class SmolAABB:
    """Anisotropic axis-aligned bounding box for Smol-GS coordinate quantization.

    Stores per-axis xyz_min and xyz_max [3] without expanding to a cube.
    Derived extent and voxel_size are computed in float64 to preserve precision
    across high octree recursion depths (e.g., R=16..18).
    """

    xyz_min: torch.Tensor
    xyz_max: torch.Tensor
    depth: int = DEFAULT_OCTREE_DEPTH
    degenerate_eps: float = DEFAULT_DEGENERATE_EPS
    is_frozen: bool = False

    def __post_init__(self) -> None:
        validate_geometry_metadata(self)

    @property
    def dtype(self) -> torch.dtype:
        return self.xyz_min.dtype

    @property
    def device(self) -> torch.device:
        return self.xyz_min.device

    @property
    def grid_resolution(self) -> int:
        return 1 << self.depth

    @property
    def max_voxel_index(self) -> int:
        return self.grid_resolution - 1

    @property
    def extent_f64(self) -> torch.Tensor:
        return torch.clamp_min(
            self.xyz_max.to(torch.float64) - self.xyz_min.to(torch.float64),
            0.0,
        )

    @property
    def extent(self) -> torch.Tensor:
        return self.extent_f64.to(dtype=self.dtype)

    @property
    def degenerate_mask(self) -> torch.Tensor:
        return self.extent_f64 <= self.degenerate_eps

    @property
    def voxel_size_f64(self) -> torch.Tensor:
        return self.extent_f64 / float(1 << self.depth)

    @property
    def voxel_size(self) -> torch.Tensor:
        return self.voxel_size_f64.to(dtype=self.dtype)

    def to(
        self,
        device: Optional[Any] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "SmolAABB":
        """Return a cloned SmolAABB moved to the requested device and/or dtype."""
        target_device = self.device if device is None else torch.device(device)
        target_dtype = self.dtype if dtype is None else dtype
        if target_dtype not in _ALLOWED_FLOAT_DTYPES:
            raise ValueError(
                f"AABB dtype must be float32 or float64, got {target_dtype}."
            )
        return SmolAABB(
            xyz_min=self.xyz_min.detach().to(device=target_device, dtype=target_dtype).clone(),
            xyz_max=self.xyz_max.detach().to(device=target_device, dtype=target_dtype).clone(),
            depth=self.depth,
            degenerate_eps=self.degenerate_eps,
            is_frozen=self.is_frozen,
        )

    def freeze(self) -> "SmolAABB":
        """Return a frozen copy of this AABB."""
        return SmolAABB(
            xyz_min=self.xyz_min.detach().clone(),
            xyz_max=self.xyz_max.detach().clone(),
            depth=self.depth,
            degenerate_eps=self.degenerate_eps,
            is_frozen=True,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize AABB metadata with exact bit-preserving IEEE-754 hex strings."""
        xmin_cpu = self.xyz_min.detach().cpu().contiguous()
        xmax_cpu = self.xyz_max.detach().cpu().contiguous()
        return {
            "format": "smol_aabb_v1",
            "dtype": _dtype_to_str(self.dtype),
            "depth": int(self.depth),
            "degenerate_eps": float(self.degenerate_eps),
            "is_frozen": bool(self.is_frozen),
            "xyz_min": [float(v) for v in xmin_cpu.tolist()],
            "xyz_max": [float(v) for v in xmax_cpu.tolist()],
            "xyz_min_hex": xmin_cpu.numpy().tobytes().hex(),
            "xyz_max_hex": xmax_cpu.numpy().tobytes().hex(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], device: Optional[Any] = None) -> "SmolAABB":
        """Reconstruct SmolAABB from to_dict() payload with bit-exact precision."""
        if not isinstance(data, dict):
            raise TypeError(f"Expected dict for SmolAABB.from_dict, got {type(data).__name__}.")
        if data.get("format") != "smol_aabb_v1":
            raise ValueError(f"Unsupported AABB dict format: {data.get('format')!r}.")

        dtype = _str_to_dtype(str(data["dtype"]))
        target_device = torch.device("cpu") if device is None else torch.device(device)
        np_dtype = "<f4" if dtype == torch.float32 else "<f8"
        expected_nbytes = 12 if dtype == torch.float32 else 24

        if "xyz_min_hex" in data and "xyz_max_hex" in data:
            xmin_raw = bytes.fromhex(str(data["xyz_min_hex"]))
            xmax_raw = bytes.fromhex(str(data["xyz_max_hex"]))
            if len(xmin_raw) != expected_nbytes or len(xmax_raw) != expected_nbytes:
                raise ValueError("Corrupted hex byte length in AABB dict.")
            import numpy as np

            xmin_np = np.frombuffer(xmin_raw, dtype=np_dtype).copy()
            xmax_np = np.frombuffer(xmax_raw, dtype=np_dtype).copy()
            xyz_min = torch.from_numpy(xmin_np).to(device=target_device, dtype=dtype)
            xyz_max = torch.from_numpy(xmax_np).to(device=target_device, dtype=dtype)
        else:
            xyz_min = torch.tensor(data["xyz_min"], dtype=dtype, device=target_device)
            xyz_max = torch.tensor(data["xyz_max"], dtype=dtype, device=target_device)

        return cls(
            xyz_min=xyz_min,
            xyz_max=xyz_max,
            depth=int(data["depth"]),
            degenerate_eps=float(data.get("degenerate_eps", DEFAULT_DEGENERATE_EPS)),
            is_frozen=bool(data.get("is_frozen", False)),
        )

    def to_bytes(self) -> bytes:
        """Serialize AABB metadata into a compact little-endian binary record."""
        dtype_code = 0 if self.dtype == torch.float32 else 1
        xmin_bytes = self.xyz_min.detach().cpu().contiguous().numpy().astype(
            "<f4" if dtype_code == 0 else "<f8"
        ).tobytes()
        xmax_bytes = self.xyz_max.detach().cpu().contiguous().numpy().astype(
            "<f4" if dtype_code == 0 else "<f8"
        ).tobytes()
        header = _AABB_STRUCT.pack(
            AABB_BINARY_MAGIC,
            dtype_code,
            int(self.depth),
            float(self.degenerate_eps),
            bytes([1 if self.is_frozen else 0]) + b"\x00" * 5,
        )
        return header + xmin_bytes + xmax_bytes

    @classmethod
    def from_bytes(cls, payload: bytes, device: Optional[Any] = None) -> "SmolAABB":
        """Deserialize SmolAABB from to_bytes() binary record."""
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError(f"Expected bytes-like payload, got {type(payload).__name__}.")
        raw = bytes(payload)
        if len(raw) < _AABB_STRUCT.size:
            raise ValueError(
                f"AABB binary payload too short: expected >= {_AABB_STRUCT.size} bytes, got {len(raw)}."
            )
        magic, dtype_code, depth, degenerate_eps, flags = _AABB_STRUCT.unpack_from(raw, 0)
        if magic != AABB_BINARY_MAGIC:
            raise ValueError(f"Invalid AABB binary magic: {magic!r}.")
        if dtype_code == 0:
            dtype = torch.float32
            np_dtype = "<f4"
            coord_bytes = 12
        elif dtype_code == 1:
            dtype = torch.float64
            np_dtype = "<f8"
            coord_bytes = 24
        else:
            raise ValueError(f"Unsupported AABB binary dtype_code: {dtype_code}.")

        expected_total = _AABB_STRUCT.size + 2 * coord_bytes
        if len(raw) != expected_total:
            raise ValueError(
                f"AABB binary payload size mismatch: expected {expected_total} bytes, got {len(raw)}."
            )

        import numpy as np

        offset = _AABB_STRUCT.size
        xmin_np = np.frombuffer(raw, dtype=np_dtype, count=3, offset=offset).copy()
        xmax_np = np.frombuffer(raw, dtype=np_dtype, count=3, offset=offset + coord_bytes).copy()
        target_device = torch.device("cpu") if device is None else torch.device(device)
        return cls(
            xyz_min=torch.from_numpy(xmin_np).to(device=target_device, dtype=dtype),
            xyz_max=torch.from_numpy(xmax_np).to(device=target_device, dtype=dtype),
            depth=int(depth),
            degenerate_eps=float(degenerate_eps),
            is_frozen=bool(flags[0] & 1),
        )


def validate_geometry_metadata(
    aabb: SmolAABB,
    depth: Optional[int] = None,
    config: Optional[SmolGeometryConfig] = None,
    expected_mlp_oct_in_dim: Optional[int] = None,
) -> None:
    """Validate AABB metadata and cross-check depth/config/MLP_oct input dimensions."""
    if not isinstance(aabb, SmolAABB):
        raise TypeError(f"aabb must be a SmolAABB instance, got {type(aabb).__name__}.")
    if not isinstance(aabb.xyz_min, torch.Tensor) or not isinstance(aabb.xyz_max, torch.Tensor):
        raise TypeError("aabb.xyz_min and aabb.xyz_max must be torch.Tensor instances.")
    if aabb.xyz_min.shape != (3,) or aabb.xyz_max.shape != (3,):
        raise ValueError(
            f"aabb bounds must have shape (3,), got xyz_min={tuple(aabb.xyz_min.shape)}, "
            f"xyz_max={tuple(aabb.xyz_max.shape)}."
        )
    if aabb.xyz_min.dtype not in _ALLOWED_FLOAT_DTYPES:
        raise ValueError(
            f"aabb.xyz_min dtype must be float32 or float64, got {aabb.xyz_min.dtype}."
        )
    if aabb.xyz_max.dtype != aabb.xyz_min.dtype:
        raise ValueError(
            f"aabb bound dtypes must match: {aabb.xyz_min.dtype} vs {aabb.xyz_max.dtype}."
        )
    if aabb.xyz_min.device != aabb.xyz_max.device:
        raise ValueError(
            f"aabb bound devices must match: {aabb.xyz_min.device} vs {aabb.xyz_max.device}."
        )
    if not bool(torch.isfinite(aabb.xyz_min).all().item()):
        raise ValueError("aabb.xyz_min contains NaN or Inf values.")
    if not bool(torch.isfinite(aabb.xyz_max).all().item()):
        raise ValueError("aabb.xyz_max contains NaN or Inf values.")
    if not bool(torch.all(aabb.xyz_min <= aabb.xyz_max).item()):
        raise ValueError("aabb.xyz_min must be <= aabb.xyz_max along every axis.")

    resolved_aabb_depth = _validate_depth(aabb.depth)
    if not math.isfinite(aabb.degenerate_eps) or aabb.degenerate_eps < 0.0:
        raise ValueError(
            f"aabb.degenerate_eps must be finite and >= 0, got {aabb.degenerate_eps}."
        )

    if depth is not None:
        resolved_depth = _validate_depth(depth)
        if resolved_depth != resolved_aabb_depth:
            raise ValueError(
                f"Depth mismatch: requested depth={resolved_depth} != aabb.depth={resolved_aabb_depth}."
            )

    if config is not None:
        if not isinstance(config, SmolGeometryConfig):
            raise TypeError(
                f"config must be SmolGeometryConfig, got {type(config).__name__}."
            )
        if config.octree_depth != resolved_aabb_depth:
            raise ValueError(
                f"Config octree_depth ({config.octree_depth}) does not match "
                f"aabb.depth ({resolved_aabb_depth})."
            )

    if expected_mlp_oct_in_dim is not None:
        required_dim = 3 * resolved_aabb_depth
        if int(expected_mlp_oct_in_dim) != required_dim:
            raise ValueError(
                f"MLP_oct input dimension mismatch: 3 * depth ({required_dim}) != "
                f"expected_mlp_oct_in_dim ({expected_mlp_oct_in_dim})."
            )


def _validate_xyz_tensor(xyz: torch.Tensor, name: str = "xyz") -> None:
    if not isinstance(xyz, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(xyz).__name__}.")
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"{name} must have shape [N, 3], got {tuple(xyz.shape)}.")
    if xyz.dtype not in _ALLOWED_FLOAT_DTYPES:
        raise ValueError(
            f"{name} dtype must be float32 or float64, got {xyz.dtype}."
        )


@torch.no_grad()
def compute_aabb(
    xyz: torch.Tensor,
    depth: int = DEFAULT_OCTREE_DEPTH,
    degenerate_eps: float = DEFAULT_DEGENERATE_EPS,
    is_frozen: bool = False,
    dtype: Optional[torch.dtype] = None,
) -> SmolAABB:
    """Compute a tight anisotropic axis-aligned bounding box from [N, 3] coordinates.

    Does not modify the input tensor, does not expand to a cube, rejects empty or
    non-finite inputs, and preserves per-axis extents (including zero-extent axes).
    """
    _validate_xyz_tensor(xyz, name="xyz")
    resolved_depth = _validate_depth(depth)
    if xyz.shape[0] == 0:
        raise ValueError("Cannot compute AABB from empty point cloud (N=0).")
    if not bool(torch.isfinite(xyz).all().item()):
        raise ValueError("xyz contains NaN or Inf values; cannot compute AABB.")

    target_dtype = xyz.dtype if dtype is None else dtype
    if target_dtype not in _ALLOWED_FLOAT_DTYPES:
        raise ValueError(f"AABB dtype must be float32 or float64, got {target_dtype}.")

    xyz_work = xyz.detach().to(dtype=target_dtype)
    xyz_min = xyz_work.amin(dim=0).clone()
    xyz_max = xyz_work.amax(dim=0).clone()
    return SmolAABB(
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        depth=resolved_depth,
        degenerate_eps=degenerate_eps,
        is_frozen=bool(is_frozen),
    )


@torch.no_grad()
def quantize_xyz(
    xyz: torch.Tensor,
    aabb: SmolAABB,
    depth: Optional[int] = None,
    out_of_bounds: str = "raise",
    oob_tol: float = 0.0,
    compute_dtype: torch.dtype = torch.float64,
    index_dtype: torch.dtype = torch.int64,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Quantize continuous [N, 3] coordinates into discrete voxel indices [N, 3].

    Follows Smol-GS v3 Sec. 3.1 Eq. (1):
        voxel_size = (xyz_max - xyz_min) / (2 ** R)
        q = clamp(floor((xyz - xyz_min) / voxel_size), 0, 2 ** R - 1)
    with degenerate-axis protection (q_d = 0 when extent_d <= degenerate_eps) and
    explicit out-of-bounds rejection by default (out_of_bounds='raise').
    """
    _validate_xyz_tensor(xyz, name="xyz")
    validate_geometry_metadata(aabb, depth=depth)
    resolved_depth = aabb.depth if depth is None else int(depth)

    if out_of_bounds not in _OOB_MODES:
        raise ValueError(
            f"Unsupported out_of_bounds {out_of_bounds!r}; expected one of {_OOB_MODES}."
        )
    if not math.isfinite(oob_tol) or oob_tol < 0.0:
        raise ValueError(f"oob_tol must be finite and >= 0, got {oob_tol}.")
    if compute_dtype not in _ALLOWED_FLOAT_DTYPES:
        raise ValueError(
            f"compute_dtype must be float32 or float64, got {compute_dtype}."
        )
    if index_dtype not in _ALLOWED_INDEX_DTYPES:
        raise ValueError(
            f"index_dtype must be int32 or int64 (cannot use int16/uint8 for R=16), "
            f"got {index_dtype}."
        )
    if xyz.device != aabb.device:
        raise ValueError(
            f"Device mismatch: xyz is on {xyz.device}, aabb is on {aabb.device}."
        )

    if xyz.shape[0] == 0:
        return torch.empty((0, 3), dtype=index_dtype, device=xyz.device)

    xyz_det = xyz.detach()
    if validate_inputs and not bool(torch.isfinite(xyz_det).all().item()):
        raise ValueError("xyz contains NaN or Inf values; cannot quantize.")

    xyz_c = xyz_det.to(dtype=compute_dtype)
    xmin_c = aabb.xyz_min.detach().to(device=xyz.device, dtype=compute_dtype)
    xmax_c = aabb.xyz_max.detach().to(device=xyz.device, dtype=compute_dtype)

    if out_of_bounds == "raise":
        below = xyz_c < (xmin_c.unsqueeze(0) - oob_tol)
        above = xyz_c > (xmax_c.unsqueeze(0) + oob_tol)
        oob_mask = (below | above).any(dim=1)
        if bool(oob_mask.any().item()):
            num_oob = int(oob_mask.sum().item())
            actual_min = xyz_c.amin(dim=0).tolist()
            actual_max = xyz_c.amax(dim=0).tolist()
            raise ValueError(
                f"{num_oob} of {xyz.shape[0]} coordinates fall outside AABB "
                f"(xyz_min={xmin_c.tolist()}, xyz_max={xmax_c.tolist()}, "
                f"actual_min={actual_min}, actual_max={actual_max}). "
                f"Recompute/update AABB or pass out_of_bounds='clamp' explicitly."
            )

    extent_c = torch.clamp_min(xmax_c - xmin_c, 0.0)
    deg_mask = extent_c <= aabb.degenerate_eps
    grid_res = 1 << resolved_depth
    voxel_size_c = extent_c / float(grid_res)
    safe_step = torch.where(deg_mask, torch.ones_like(voxel_size_c), voxel_size_c)

    q = torch.floor((xyz_c - xmin_c.unsqueeze(0)) / safe_step.unsqueeze(0)).to(index_dtype)
    q = torch.clamp(q, min=0, max=grid_res - 1)
    if bool(deg_mask.any().item()):
        q = torch.where(deg_mask.unsqueeze(0), torch.zeros_like(q), q)
    return q


@torch.no_grad()
def dequantize_xyz(
    q: torch.Tensor,
    aabb: SmolAABB,
    depth: Optional[int] = None,
    compute_dtype: torch.dtype = torch.float64,
    output_dtype: Optional[torch.dtype] = None,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Reconstruct voxel center coordinates [N, 3] from discrete indices [N, 3].

    Follows Smol-GS v3 Sec. 3.1 Eq. (1):
        xyz_hat = xyz_min + (q + 0.5) * voxel_size
    with degenerate axes mapped to xyz_min.
    """
    if not isinstance(q, torch.Tensor):
        raise TypeError(f"q must be a torch.Tensor, got {type(q).__name__}.")
    if q.ndim != 2 or q.shape[1] != 3:
        raise ValueError(f"q must have shape [N, 3], got {tuple(q.shape)}.")
    if q.dtype not in _ALLOWED_INDEX_DTYPES:
        raise ValueError(
            f"q dtype must be int32 or int64, got {q.dtype}."
        )

    validate_geometry_metadata(aabb, depth=depth)
    resolved_depth = aabb.depth if depth is None else int(depth)
    if compute_dtype not in _ALLOWED_FLOAT_DTYPES:
        raise ValueError(
            f"compute_dtype must be float32 or float64, got {compute_dtype}."
        )

    resolved_out_dtype = aabb.dtype if output_dtype is None else output_dtype
    if resolved_out_dtype not in _ALLOWED_FLOAT_DTYPES:
        raise ValueError(
            f"output_dtype must be float32 or float64, got {resolved_out_dtype}."
        )
    if q.device != aabb.device:
        raise ValueError(
            f"Device mismatch: q is on {q.device}, aabb is on {aabb.device}."
        )

    if q.shape[0] == 0:
        return torch.empty((0, 3), dtype=resolved_out_dtype, device=q.device)

    max_idx = (1 << resolved_depth) - 1
    xmin_c = aabb.xyz_min.detach().to(device=q.device, dtype=compute_dtype)
    xmax_c = aabb.xyz_max.detach().to(device=q.device, dtype=compute_dtype)
    extent_c = torch.clamp_min(xmax_c - xmin_c, 0.0)
    deg_mask = extent_c <= aabb.degenerate_eps
    voxel_size_c = extent_c / float(1 << resolved_depth)

    if validate_inputs:
        q_min = int(q.min().item())
        q_max = int(q.max().item())
        if q_min < 0 or q_max > max_idx:
            raise ValueError(
                f"Voxel indices out of valid range [0, {max_idx}] for depth={resolved_depth}: "
                f"got min={q_min}, max={q_max}."
            )
        if bool(deg_mask.any().item()):
            deg_vals = q[:, deg_mask]
            if bool((deg_vals != 0).any().item()):
                raise ValueError(
                    "Non-zero voxel index provided on a degenerate (zero-extent) AABB axis."
                )

    xyz_hat_c = xmin_c.unsqueeze(0) + (q.to(compute_dtype) + 0.5) * voxel_size_c.unsqueeze(0)
    if bool(deg_mask.any().item()):
        xyz_hat_c = torch.where(
            deg_mask.unsqueeze(0),
            xmin_c.unsqueeze(0).expand_as(xyz_hat_c),
            xyz_hat_c,
        )
    return xyz_hat_c.to(dtype=resolved_out_dtype)


@torch.no_grad()
def compute_quantization_error_stats(
    xyz: torch.Tensor,
    xyz_hat: torch.Tensor,
    aabb: SmolAABB,
    numerical_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Compute per-axis and overall quantization error statistics against Eq. (1) bounds."""
    _validate_xyz_tensor(xyz, name="xyz")
    _validate_xyz_tensor(xyz_hat, name="xyz_hat")
    validate_geometry_metadata(aabb)
    if xyz.shape != xyz_hat.shape:
        raise ValueError(
            f"Shape mismatch between xyz {tuple(xyz.shape)} and xyz_hat {tuple(xyz_hat.shape)}."
        )
    if xyz.shape[0] == 0:
        raise ValueError("Cannot compute error statistics on empty tensors (N=0).")

    abs_err = torch.abs(xyz_hat.to(torch.float64) - xyz.to(torch.float64))
    sq_err = abs_err * abs_err

    per_axis_mae = abs_err.mean(dim=0)
    per_axis_max = abs_err.amax(dim=0)
    per_axis_rmse = torch.sqrt(sq_err.mean(dim=0))

    voxel_size = aabb.voxel_size_f64.to(device=abs_err.device)
    theoretical_max = 0.5 * voxel_size
    theoretical_uniform_rmse = voxel_size / math.sqrt(12.0)
    within_bound = bool(torch.all(abs_err <= theoretical_max.unsqueeze(0) + numerical_tol).item())

    return {
        "num_points": int(xyz.shape[0]),
        "depth": int(aabb.depth),
        "mae": float(abs_err.mean().item()),
        "max_abs_err": float(abs_err.amax().item()),
        "rmse": float(torch.sqrt(sq_err.mean()).item()),
        "per_axis_mae": [float(v) for v in per_axis_mae.tolist()],
        "per_axis_max_abs_err": [float(v) for v in per_axis_max.tolist()],
        "per_axis_rmse": [float(v) for v in per_axis_rmse.tolist()],
        "voxel_size": [float(v) for v in voxel_size.tolist()],
        "theoretical_max_abs_err": [float(v) for v in theoretical_max.tolist()],
        "theoretical_uniform_rmse": [float(v) for v in theoretical_uniform_rmse.tolist()],
        "within_bound": within_bound,
    }


def _split_by_3_int64(v: torch.Tensor) -> torch.Tensor:
    """Dilate up to 21 low bits into positions 0, 3, 6, ..., 60 inside signed int64."""
    x = v & 0x1FFFFF
    x = (x | (x << 32)) & 0x001F00000000FFFF
    x = (x | (x << 16)) & 0x001F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    x = (x | (x << 2)) & 0x1249249249249249
    return x


def _compact_by_3_int64(v: torch.Tensor) -> torch.Tensor:
    """Compact bits at positions 0, 3, 6, ..., 60 back to contiguous low 21 bits."""
    x = v & 0x1249249249249249
    x = (x | (x >> 2)) & 0x10C30C30C30C30C3
    x = (x | (x >> 4)) & 0x100F00F00F00F00F
    x = (x | (x >> 8)) & 0x001F0000FF0000FF
    x = (x | (x >> 16)) & 0x001F00000000FFFF
    x = (x | (x >> 32)) & 0x1FFFFF
    return x


def _validate_voxel_index_tensor(
    q: torch.Tensor,
    depth: int,
    validate_inputs: bool = True,
) -> int:
    resolved_depth = _validate_depth(depth)
    if not isinstance(q, torch.Tensor):
        raise TypeError(f"q must be a torch.Tensor, got {type(q).__name__}.")
    if q.ndim != 2 or q.shape[1] != 3:
        raise ValueError(f"q must have shape [N, 3], got {tuple(q.shape)}.")
    if q.dtype not in _ALLOWED_INDEX_DTYPES:
        raise ValueError(
            f"q dtype must be int32 or int64 (cannot use {q.dtype} for octree Morton coding)."
        )
    if validate_inputs and q.shape[0] > 0:
        max_idx = (1 << resolved_depth) - 1
        q_min = int(q.min().item())
        q_max = int(q.max().item())
        if q_min < 0 or q_max > max_idx:
            raise ValueError(
                f"Voxel indices out of valid range [0, {max_idx}] for depth={resolved_depth}: "
                f"got min={q_min}, max={q_max}."
            )
    return resolved_depth


def _validate_morton_code_tensor(
    code: torch.Tensor,
    depth: int,
    validate_inputs: bool = True,
) -> int:
    resolved_depth = _validate_depth(depth)
    if not isinstance(code, torch.Tensor):
        raise TypeError(f"code must be a torch.Tensor, got {type(code).__name__}.")
    if code.ndim != 1:
        raise ValueError(f"code must have shape [N], got {tuple(code.shape)}.")
    if code.dtype != torch.int64:
        raise ValueError(
            f"Morton code dtype must be torch.int64 (float32/int32 forbidden), got {code.dtype}."
        )
    if validate_inputs and code.shape[0] > 0:
        max_code = (1 << (3 * resolved_depth)) - 1
        c_min = int(code.min().item())
        c_max = int(code.max().item())
        if c_min < 0 or c_max > max_code:
            raise ValueError(
                f"Morton codes out of valid range [0, {max_code}] for depth={resolved_depth}: "
                f"got min={c_min}, max={c_max}."
            )
    return resolved_depth


@torch.no_grad()
def morton_encode(
    q: torch.Tensor,
    depth: int = DEFAULT_OCTREE_DEPTH,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Encode integer voxel indices [N, 3] into int64 Morton codes [N].

    Engineering convention (docs/step4_2_geometry_design.md Sec. 4):
      - Per-level child_id = (x_bit << 2) | (y_bit << 1) | z_bit = 4*x_bit + 2*y_bit + z_bit.
      - Coarse-to-fine (MSB-first): level 1 occupies highest 3 bits [3R-1 : 3R-3],
        level R occupies lowest 3 bits [2 : 0].
    """
    _validate_voxel_index_tensor(q, depth=depth, validate_inputs=validate_inputs)
    if q.shape[0] == 0:
        return torch.empty((0,), dtype=torch.int64, device=q.device)

    q_i64 = q.to(torch.int64)
    qx = _split_by_3_int64(q_i64[:, 0])
    qy = _split_by_3_int64(q_i64[:, 1])
    qz = _split_by_3_int64(q_i64[:, 2])
    return (qx << 2) | (qy << 1) | qz


@torch.no_grad()
def morton_decode(
    code: torch.Tensor,
    depth: int = DEFAULT_OCTREE_DEPTH,
    index_dtype: torch.dtype = torch.int64,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Decode int64 Morton codes [N] back to integer voxel indices [N, 3]."""
    _validate_morton_code_tensor(code, depth=depth, validate_inputs=validate_inputs)
    if index_dtype not in _ALLOWED_INDEX_DTYPES:
        raise ValueError(f"index_dtype must be int32 or int64, got {index_dtype}.")
    if code.shape[0] == 0:
        return torch.empty((0, 3), dtype=index_dtype, device=code.device)

    qx = _compact_by_3_int64(code >> 2)
    qy = _compact_by_3_int64(code >> 1)
    qz = _compact_by_3_int64(code)
    return torch.stack((qx, qy, qz), dim=1).to(dtype=index_dtype)


@torch.no_grad()
def morton_to_binary(
    code: torch.Tensor,
    depth: int = DEFAULT_OCTREE_DEPTH,
    dtype: torch.dtype = torch.float32,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Expand int64 Morton codes [N] into MSB-first binary path codes [N, 3*R] in {0, 1}.

    Preserves all leading zeros; level r (1 <= r <= R) occupies columns [3*(r-1) : 3*r]
    ordered as (x_bit, y_bit, z_bit).
    """
    resolved_depth = _validate_morton_code_tensor(code, depth=depth, validate_inputs=validate_inputs)
    num_bits = 3 * resolved_depth
    if code.shape[0] == 0:
        return torch.empty((0, num_bits), dtype=dtype, device=code.device)

    shifts = torch.arange(num_bits - 1, -1, -1, dtype=torch.int64, device=code.device)
    bits = (code.unsqueeze(1) >> shifts.unsqueeze(0)) & 1
    return bits.to(dtype=dtype)


@torch.no_grad()
def binary_to_morton(
    bits: torch.Tensor,
    depth: int = DEFAULT_OCTREE_DEPTH,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Pack MSB-first binary path codes [N, 3*R] in {0, 1} back into int64 Morton codes [N]."""
    resolved_depth = _validate_depth(depth)
    num_bits = 3 * resolved_depth
    if not isinstance(bits, torch.Tensor):
        raise TypeError(f"bits must be a torch.Tensor, got {type(bits).__name__}.")
    if bits.ndim != 2 or bits.shape[1] != num_bits:
        raise ValueError(
            f"bits must have shape [N, {num_bits}] for depth={resolved_depth}, "
            f"got {tuple(bits.shape)}."
        )
    if bits.shape[0] == 0:
        return torch.empty((0,), dtype=torch.int64, device=bits.device)

    if validate_inputs:
        if bits.is_floating_point() and not bool(torch.isfinite(bits).all().item()):
            raise ValueError("bits contains NaN or Inf values.")
        is_binary = torch.all((bits == 0) | (bits == 1))
        if not bool(is_binary.item()):
            raise ValueError("bits must contain strictly binary values {0, 1}.")

    shifts = torch.arange(num_bits - 1, -1, -1, dtype=torch.int64, device=bits.device)
    bits_i64 = bits.to(torch.int64)
    return (bits_i64 << shifts.unsqueeze(0)).sum(dim=1, dtype=torch.int64)


@torch.no_grad()
def morton_to_octree_path(
    code: torch.Tensor,
    depth: int = DEFAULT_OCTREE_DEPTH,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Extract coarse-to-fine per-level octant child IDs [N, R] in {0..7} from Morton codes."""
    resolved_depth = _validate_morton_code_tensor(code, depth=depth, validate_inputs=validate_inputs)
    if code.shape[0] == 0:
        return torch.empty((0, resolved_depth), dtype=torch.int64, device=code.device)

    shifts = torch.arange(resolved_depth - 1, -1, -1, dtype=torch.int64, device=code.device) * 3
    return (code.unsqueeze(1) >> shifts.unsqueeze(0)) & 7


@torch.no_grad()
def xyz_to_octree_binary_code(
    xyz: torch.Tensor,
    aabb: SmolAABB,
    depth: Optional[int] = None,
    out_of_bounds: str = "raise",
    oob_tol: float = 0.0,
    dtype: torch.dtype = torch.float32,
    validate_inputs: bool = True,
):
    """Non-destructively compute discrete octree binary positional codes [N, 3R] from continuous xyz."""
    resolved_depth = aabb.depth if depth is None else _validate_depth(depth)
    q = quantize_xyz(
        xyz=xyz,
        aabb=aabb,
        depth=resolved_depth,
        out_of_bounds=out_of_bounds,
        oob_tol=oob_tol,
        index_dtype=torch.int64,
        validate_inputs=validate_inputs,
    )
    morton_codes = morton_encode(q, depth=resolved_depth, validate_inputs=False)
    binary_code = morton_to_binary(
        morton_codes, depth=resolved_depth, dtype=dtype, validate_inputs=False
    )
    return binary_code, q, morton_codes

