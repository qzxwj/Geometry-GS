"""Smol-GS Attribute Arithmetic Codec for Feature and Scaling Controller (Step 6.6).

Reuses the verified CUDA arithmetic extension (`arithmetic`: `calculate_cdf`,
`arithmetic_encode`, `arithmetic_decode`), Step 6.3 Binary Hash Grid serialization
(`export_binary_hash`, `load_binary_hash`), Step 6.4 `SmolEntropyContextModel`,
Step 6.5 hard quantization/dequantization/single-exp activation, and Step 4
Morton-ordered geometry codecs (`smol_dedup`, `smol_octree_codec`).

No Anchor-Offset, Offset Mask, Feature Bank, Channel_CTX_fea, or 2-component GMM
logic is present in this module.

Binary `.smolac` container format (`SMOLAC01`, little-endian):
  Global Header (36 bytes, `<8sHHQIIII`):
    magic(8B="SMOLAC01"), version(u16=1), flags(u16=0), num_rows(u64),
    num_cols(u32), cuda_chunk_size(u32), num_blocks(u32), crc32(u32)
  Body (`num_blocks` contiguous adaptive blocks):
    Block Header (36 bytes, `<QQiiIQ`):
      elem_offset(u64), elem_len(u64), k_min(i32), k_max(i32),
      num_cuda_chunks(u32), payload_len(u64)
    Chunk Byte Counts: `<{num_cuda_chunks}i` (`int32`)
    Encoded Byte Stream: `uint8[payload_len]`
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import struct
import time
import zlib
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import arithmetic

from utils.smol_entropy_model import (
    EntropyParameters,
    SmolEntropyContextConfig,
    SmolEntropyContextModel,
    SmolGlobalEntropyParams,
    SmolHierQKVGeomEntropyParams,
    SmolLocalPosGeomEntropyParams,
    SmolProbabilityMLP,
    SmolProbabilityMLPConfig,
)
from utils.smol_geom_context import (
    compute_pca_local_frames,
    global_v_rp_to_local_d2_v_rp,
    local_v_rp_to_global_d2_v_rp,
)
from utils.smol_hash_grid import (
    SmolBinaryHashGrid,
    export_binary_hash,
    load_binary_hash,
)
from utils.smol_octree_codec import decode_geometry_bytes
from utils.smol_quantization import (
    DEFAULT_SCALE_PARAM_MODE,
    activate_quantized_scaling_controller,
    compute_gaussian_nll_rate_loss,
    dequantization,
    hard_quantization,
    validate_scale_param_mode,
)


SMOLAC_MAGIC = b"SMOLAC01"
SMOLAC_VERSION = 1
SMOLGE_MAGIC = b"SMOLGE01"
SMOLGE_VERSION = 1
SMOLGE02_MAGIC = b"SMOLGE02"
SMOLGE02_VERSION = 1
SMOLGE03_MAGIC = b"SMOLGE03"
SMOLGE03_VERSION = 1
SMOLGE04_MAGIC = b"SMOLGE04"
SMOLGE04_VERSION = 1
SMOLGE05_MAGIC = b"SMOLGE05"
SMOLGE05_VERSION = 1
SMOLHL01_MAGIC = b"SMOLHL01"
_GLOBAL_HEADER_STRUCT = struct.Struct("<8sHHQIIII")
_BLOCK_HEADER_STRUCT = struct.Struct("<QQiiIQ")
_SMOLGE_HEADER_STRUCT = struct.Struct("<8sHBBBBBHfffffff")
_SMOLGE02_HEADER_STRUCT = struct.Struct("<8sHBBBBBBHHIfffffff")
_SMOLGE03_HEADER_STRUCT = struct.Struct("<8sHBBBBBBHBBHIfffffff")
_SMOLGE04_HEADER_STRUCT = struct.Struct("<8sHBBBBBBHBBBHIfffffff")
_SMOLGE05_HEADER_STRUCT = _SMOLGE04_HEADER_STRUCT
_SMOLHL01_HEADER_STRUCT = struct.Struct("<8sIII")

MAX_SYMBOL_SPAN = 32_767  # K = span + 1 <= 32768, Lp = span + 2 <= 32769
MAX_ABS_SYMBOL = (1 << 23) - 1  # 8_388_607: exact half-integer float32 mantissa
DEFAULT_MAX_CDF_BYTES = 64 * 1024 * 1024  # 64 MiB
DEFAULT_CUDA_CHUNK_SIZE = 10_000
DEFAULT_CONTEXT_BATCH_SIZE = 4096
SUPPORTED_MLP_DTYPES = ("float32", "float16")
_MLP_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
}


@dataclass(frozen=True)
class ArithmeticBlockSpec:
    """Contiguous slice of flattened symbols sharing finite [k_min, k_max] CDF bounds."""

    elem_offset: int
    elem_len: int
    k_min: int
    k_max: int

    @property
    def span(self) -> int:
        return int(self.k_max - self.k_min)

    @property
    def num_symbols(self) -> int:
        return int(self.span + 1)

    @property
    def num_cdf_cols(self) -> int:
        return int(self.span + 2)

    @property
    def cdf_bytes(self) -> int:
        return int(4 * self.elem_len * self.num_cdf_cols)


@dataclass
class AttributeCodecStats:
    """Exact byte and structural breakdown produced by `encode_attributes`."""

    num_rows: int
    num_cols: int
    num_elements: int
    total_bytes: int
    global_header_bytes: int
    block_headers_bytes: int
    chunk_cnt_bytes: int
    raw_payload_bytes: int
    num_blocks: int
    num_cuda_chunks: int
    cuda_chunk_size: int
    max_cdf_bytes: int
    max_span: int
    k_min_global: Optional[int]
    k_max_global: Optional[int]
    max_block_span: int
    max_block_cdf_bytes: int
    encode_time_ms: float
    block_specs: List[Dict[str, int]]
    int_cdf_hashes: Optional[List[str]] = None

    @property
    def metadata_and_header_bytes(self) -> int:
        return int(self.global_header_bytes + self.block_headers_bytes + self.chunk_cnt_bytes)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AttributeDecodeStats:
    """Verification and timing metrics produced by `decode_attributes`."""

    num_rows: int
    num_cols: int
    num_elements: int
    total_bytes: int
    num_blocks: int
    num_cuda_chunks: int
    cuda_chunk_size: int
    decode_time_ms: float
    crc32_hex: str
    int_cdf_hashes: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CanonicalAttributesResult:
    """Ordered coordinates and attributes independent of original Gaussian IDs."""

    xyz: torch.Tensor
    feature: torch.Tensor
    scaling_controller_raw: torch.Tensor
    perm: torch.Tensor
    order_mode: str


def canonicalize_continuous_attributes(
    xyz: torch.Tensor,
    feature: torch.Tensor,
    scaling_controller_raw: torch.Tensor,
) -> CanonicalAttributesResult:
    """Sort continuous Gaussians into deterministic lexicographic (x, y, z) order.

    Used only when continuous-geometry diagnostics are needed prior to 30k Morton
    octree quantization/deduplication; final models use Step 4 Morton ascending order.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must have shape [N, 3], got {tuple(xyz.shape)}.")
    num_pts = int(xyz.shape[0])
    if feature.ndim != 2 or feature.shape[0] != num_pts:
        raise ValueError(
            f"feature must have shape [{num_pts}, C], got {tuple(feature.shape)}."
        )
    if scaling_controller_raw.shape != (num_pts, 3):
        raise ValueError(
            f"scaling_controller_raw must have shape ({num_pts}, 3), "
            f"got {tuple(scaling_controller_raw.shape)}."
        )
    if num_pts == 0:
        empty_perm = torch.empty((0,), dtype=torch.long, device=xyz.device)
        return CanonicalAttributesResult(
            xyz=xyz.clone(),
            feature=feature.clone(),
            scaling_controller_raw=scaling_controller_raw.clone(),
            perm=empty_perm,
            order_mode="continuous_xyz_lexsort",
        )

    xyz_np = xyz.detach().to(device="cpu", dtype=torch.float32).numpy()
    order_np = np.lexsort((xyz_np[:, 2], xyz_np[:, 1], xyz_np[:, 0])).astype(np.int64)
    perm = torch.from_numpy(order_np).to(device=xyz.device, dtype=torch.long)
    return CanonicalAttributesResult(
        xyz=xyz[perm].contiguous(),
        feature=feature[perm].contiguous(),
        scaling_controller_raw=scaling_controller_raw[perm].contiguous(),
        perm=perm,
        order_mode="continuous_xyz_lexsort",
    )


def plan_arithmetic_blocks(
    symbols_flat: torch.Tensor,
    max_cdf_bytes: int = DEFAULT_MAX_CDF_BYTES,
    max_span: int = MAX_SYMBOL_SPAN,
    max_abs_symbol: int = MAX_ABS_SYMBOL,
) -> List[ArithmeticBlockSpec]:
    """Partition 1D int32 symbols into contiguous blocks honoring span & CDF memory caps.

    Never clamps symbol values and never alters quantization step sizes.
    Uses vectorized NumPy prefix extrema so both smooth tensors and pathological
    extreme outliers execute cleanly in linear time.
    """
    if symbols_flat.ndim != 1:
        raise ValueError(f"symbols_flat must be 1D, got shape {tuple(symbols_flat.shape)}.")
    if symbols_flat.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError(
            f"symbols_flat must have an integer dtype, got {symbols_flat.dtype}."
        )
    if max_span < 0 or max_span > MAX_SYMBOL_SPAN:
        raise ValueError(f"max_span must be in [0, {MAX_SYMBOL_SPAN}], got {max_span}.")
    if max_cdf_bytes < 8:
        raise ValueError(f"max_cdf_bytes must be >= 8, got {max_cdf_bytes}.")
    if max_abs_symbol < 1 or max_abs_symbol > MAX_ABS_SYMBOL:
        raise ValueError(
            f"max_abs_symbol must be in [1, {MAX_ABS_SYMBOL}], got {max_abs_symbol}."
        )

    total = int(symbols_flat.numel())
    if total == 0:
        return []

    sym_np = symbols_flat.detach().to(device="cpu", dtype=torch.int64).numpy()
    abs_max = int(np.max(np.abs(sym_np)))
    if abs_max > max_abs_symbol:
        raise ValueError(
            f"Symbol magnitude {abs_max} exceeds max_abs_symbol={max_abs_symbol}; "
            "refusing silent clipping."
        )

    blocks: List[ArithmeticBlockSpec] = []
    pos = 0
    max_possible_len = max(1, int(max_cdf_bytes // 8))  # minimum Lp = 2 -> 8 bytes/elem
    hint_len = min(total, max(1024, min(65536, max_possible_len)))

    while pos < total:
        remaining = total - pos
        win = min(remaining, max(1, min(hint_len, max_possible_len)))
        chosen_end = pos + 1

        while True:
            sub = sym_np[pos : pos + win]
            pref_min = np.minimum.accumulate(sub)
            pref_max = np.maximum.accumulate(sub)
            spans = pref_max - pref_min
            lengths = np.arange(1, win + 1, dtype=np.int64)
            cdf_bytes_arr = 4 * lengths * (spans + 2)
            valid = (spans <= max_span) & (cdf_bytes_arr <= max_cdf_bytes)

            if not bool(valid[0]):
                raise ValueError(
                    f"Single symbol at offset {pos} requires 8 bytes > max_cdf_bytes={max_cdf_bytes}."
                )

            if bool(valid[-1]):
                chosen_end = pos + win
                if pos + win == total or win >= max_possible_len:
                    break
                win = min(remaining, max_possible_len, win * 2)
            else:
                first_bad = int(np.argmin(valid))  # index of first False
                chosen_end = pos + first_bad
                break

        blk_slice = sym_np[pos:chosen_end]
        k_min = int(blk_slice.min())
        k_max = int(blk_slice.max())
        blk_len = int(chosen_end - pos)
        blocks.append(
            ArithmeticBlockSpec(
                elem_offset=int(pos),
                elem_len=blk_len,
                k_min=k_min,
                k_max=k_max,
            )
        )
        pos = chosen_end
        hint_len = max(64, blk_len)

    return blocks


def float_cdf_to_int16_cdf(float_cdf: torch.Tensor) -> torch.Tensor:
    """Reproduce exact 16-bit integer CDF table used by arithmetic_kernel.cu.

    For Lp = K + 1 columns (K = max_value - min_value + 1 <= 32768):
      new_max = 65536 - K
      F[:, j] = round(cdf[:, j] * new_max) + j   for j in [0, K-1]
      F[:, K] = 65536
    """
    if float_cdf.ndim != 2 or float_cdf.shape[1] < 2:
        raise ValueError(
            f"float_cdf must be 2D with >= 2 columns, got {tuple(float_cdf.shape)}."
        )
    num_elems, lp = int(float_cdf.shape[0]), int(float_cdf.shape[1])
    k_count = lp - 1
    if k_count > MAX_SYMBOL_SPAN + 1:
        raise ValueError(f"Symbol count K={k_count} exceeds maximum {MAX_SYMBOL_SPAN + 1}.")

    new_max = float(65536 - k_count)
    j_idx = torch.arange(k_count, dtype=torch.int32, device=float_cdf.device).unsqueeze(0)
    prefix = torch.round(float_cdf[:, :k_count] * new_max).to(torch.int32) + j_idx
    last_col = torch.full((num_elems, 1), 65536, dtype=torch.int32, device=float_cdf.device)
    int_cdf = torch.cat([prefix, last_col], dim=1)

    if num_elems > 0:
        if not bool((int_cdf[:, 0] == 0).all().item()):
            raise RuntimeError("Invalid integer CDF: left boundary F[:, 0] != 0.")
        if not bool((int_cdf[:, -1] == 65536).all().item()):
            raise RuntimeError("Invalid integer CDF: right boundary F[:, -1] != 65536.")
        diffs = int_cdf[:, 1:] - int_cdf[:, :-1]
        if not bool((diffs >= 1).all().item()):
            raise RuntimeError(
                f"Invalid integer CDF: minimum frequency {int(diffs.min().item())} < 1."
            )
    return int_cdf


def build_gaussian_cdf_block(
    mean_1d: torch.Tensor,
    std_1d: torch.Tensor,
    step_1d: torch.Tensor,
    k_min: int,
    k_max: int,
    mean2_1d: Optional[torch.Tensor] = None,
    std2_1d: Optional[torch.Tensor] = None,
    weight1_1d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build and strictly validate CUDA float32 CDF [L, Lp] for integer symbols [k_min, k_max].

    Supports both 1-Gaussian (mean2_1d=None) and 2-Component GMM via exact convex mixture
    F(x) = w1 * F_1(x) + (1 - w1) * F_2(x) over arithmetic.calculate_cdf.
    """
    is_gmm2 = (mean2_1d is not None) or (std2_1d is not None) or (weight1_1d is not None)
    if is_gmm2 and (mean2_1d is None or std2_1d is None or weight1_1d is None):
        raise ValueError("mean2_1d, std2_1d, and weight1_1d must all be provided for 2-GMM CDF.")
    check_list = [("mean_1d", mean_1d), ("std_1d", std_1d), ("step_1d", step_1d)]
    if is_gmm2:
        assert mean2_1d is not None and std2_1d is not None and weight1_1d is not None
        check_list.extend([("mean2_1d", mean2_1d), ("std2_1d", std2_1d), ("weight1_1d", weight1_1d)])
    for name, tensor in check_list:
        if tensor.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {tuple(tensor.shape)}.")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must reside on CUDA for arithmetic.calculate_cdf.")
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} must have dtype float32, got {tensor.dtype}.")
    if not (mean_1d.shape == std_1d.shape == step_1d.shape):
        raise ValueError(
            f"Shape mismatch among mean {tuple(mean_1d.shape)}, std {tuple(std_1d.shape)}, "
            f"step {tuple(step_1d.shape)}."
        )
    if is_gmm2:
        assert mean2_1d is not None and std2_1d is not None and weight1_1d is not None
        if not (mean_1d.shape == mean2_1d.shape == std2_1d.shape == weight1_1d.shape):
            raise ValueError(
                f"2-GMM shape mismatch: mean={tuple(mean_1d.shape)}, mean2={tuple(mean2_1d.shape)}, "
                f"std2={tuple(std2_1d.shape)}, weight1={tuple(weight1_1d.shape)}."
            )
    length = int(mean_1d.numel())
    if length == 0:
        raise ValueError("Cannot build CDF block for zero elements.")
    span = int(k_max) - int(k_min)
    if span < 0 or span > MAX_SYMBOL_SPAN:
        raise ValueError(
            f"Invalid symbol span {span} ([{k_min}, {k_max}]); expected [0, {MAX_SYMBOL_SPAN}]."
        )
    if abs(int(k_min)) > MAX_ABS_SYMBOL or abs(int(k_max)) > MAX_ABS_SYMBOL:
        raise ValueError(
            f"Symbol bounds [{k_min}, {k_max}] exceed MAX_ABS_SYMBOL={MAX_ABS_SYMBOL}."
        )

    mean_c = mean_1d.contiguous()
    std_c = std_1d.contiguous()
    step_c = step_1d.contiguous()

    if not bool(torch.isfinite(mean_c).all().item()):
        raise ValueError("mean_1d contains NaN or Inf values.")
    if not bool((torch.isfinite(std_c) & (std_c > 0.0)).all().item()):
        raise ValueError("std_1d must be finite and strictly positive.")
    if not bool((torch.isfinite(step_c) & (step_c > 0.0)).all().item()):
        raise ValueError("step_1d must be finite and strictly positive.")

    lower = arithmetic.calculate_cdf(
        mean_c,
        std_c,
        step_c,
        int(k_min),
        int(k_max),
    )
    if is_gmm2:
        assert mean2_1d is not None and std2_1d is not None and weight1_1d is not None
        mean2_c = mean2_1d.contiguous()
        std2_c = std2_1d.contiguous()
        w1_c = weight1_1d.contiguous()
        if not bool(torch.isfinite(mean2_c).all().item()):
            raise ValueError("mean2_1d contains NaN or Inf values.")
        if not bool((torch.isfinite(std2_c) & (std2_c > 0.0)).all().item()):
            raise ValueError("std2_1d must be finite and strictly positive.")
        if not bool((torch.isfinite(w1_c) & (w1_c >= 0.0) & (w1_c <= 1.0)).all().item()):
            raise ValueError("weight1_1d must be finite and in [0.0, 1.0].")
        lower2 = arithmetic.calculate_cdf(
            mean2_c,
            std2_c,
            step_c,
            int(k_min),
            int(k_max),
        )
        w1_col = w1_c.unsqueeze(1)
        lower = w1_col * lower + (1.0 - w1_col) * lower2
        lower = torch.cummax(lower.clamp(0.0, 1.0), dim=1).values
    # Explicitly fold left tail (-inf, (k_min + 0.5)*Q] into sym=0 and right tail into sym=K-1.
    lower[:, 0] = 0.0
    lower[:, -1] = 1.0

    if not bool(torch.isfinite(lower).all().item()):
        raise ValueError("arithmetic.calculate_cdf returned NaN or Inf values.")
    if not bool(((lower >= 0.0) & (lower <= 1.0)).all().item()):
        raise ValueError("CDF values escaped [0.0, 1.0] bounds.")
    if not bool((lower[:, 1:] >= lower[:, :-1]).all().item()):
        raise ValueError("CDF values violated non-decreasing monotonicity.")

    return lower


def _prepare_1d_gmm2_tensors(
    mean2: Optional[torch.Tensor],
    std2: Optional[torch.Tensor],
    weight1: Optional[torch.Tensor],
    expected_shape: Tuple[int, int],
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if mean2 is None and std2 is None and weight1 is None:
        return None, None, None
    if mean2 is None or std2 is None or weight1 is None:
        raise ValueError("mean2, std2, and weight1 must all be provided together for 2-GMM.")
    rows, cols = int(expected_shape[0]), int(expected_shape[1])
    for name, tensor in (("mean2", mean2), ("std2", std2), ("weight1", weight1)):
        if tensor.ndim != 2 or tuple(tensor.shape) != (rows, cols):
            raise ValueError(f"{name} must have shape {(rows, cols)}, got {tuple(tensor.shape)}.")
        if tensor.device != device:
            raise ValueError(f"{name} device ({tensor.device}) must match mean device ({device}).")
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {tensor.dtype}.")
    return (
        mean2.contiguous().view(-1),
        std2.contiguous().view(-1),
        weight1.contiguous().view(-1),
    )


def _prepare_1d_distribution_tensors(
    mean: torch.Tensor,
    std: torch.Tensor,
    step: torch.Tensor,
    expected_shape: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(expected_shape) != 2:
        raise ValueError(f"expected_shape must be (rows, cols), got {expected_shape}.")
    rows, cols = int(expected_shape[0]), int(expected_shape[1])
    if rows < 0 or cols < 1:
        raise ValueError(f"Invalid expected_shape {expected_shape}.")

    for name, tensor in (("mean", mean), ("std", std), ("step", step)):
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be 2D, got {tuple(tensor.shape)}.")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be on CUDA, got {tensor.device}.")
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {tensor.dtype}.")
    if tuple(mean.shape) != (rows, cols) or tuple(std.shape) != (rows, cols):
        raise ValueError(
            f"mean {tuple(mean.shape)} and std {tuple(std.shape)} must match {(rows, cols)}."
        )
    if tuple(step.shape) == (rows, 1):
        step_expanded = step.expand(rows, cols).contiguous()
    elif tuple(step.shape) == (rows, cols):
        step_expanded = step.contiguous()
    else:
        raise ValueError(
            f"step must have shape {(rows, 1)} or {(rows, cols)}, got {tuple(step.shape)}."
        )

    return (
        mean.contiguous().view(-1),
        std.contiguous().view(-1),
        step_expanded.view(-1),
    )


@torch.no_grad()
def encode_attributes(
    symbols: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    step: torch.Tensor,
    max_cdf_bytes: int = DEFAULT_MAX_CDF_BYTES,
    max_span: int = MAX_SYMBOL_SPAN,
    cuda_chunk_size: int = DEFAULT_CUDA_CHUNK_SIZE,
    return_int_cdf_hashes: bool = False,
    mean2: Optional[torch.Tensor] = None,
    std2: Optional[torch.Tensor] = None,
    weight1: Optional[torch.Tensor] = None,
) -> Tuple[bytes, AttributeCodecStats]:
    """Encode 2D int32 quantized attribute symbols into a CRC32-verified SMOLAC01 bitstream."""
    t0 = time.perf_counter()
    if symbols.ndim != 2:
        raise ValueError(f"symbols must be 2D [N, D], got {tuple(symbols.shape)}.")
    if symbols.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError(f"symbols must have an integer dtype, got {symbols.dtype}.")
    if cuda_chunk_size < 1:
        raise ValueError(f"cuda_chunk_size must be >= 1, got {cuda_chunk_size}.")

    num_rows, num_cols = int(symbols.shape[0]), int(symbols.shape[1])
    mean_1d, std_1d, step_1d = _prepare_1d_distribution_tensors(
        mean=mean,
        std=std,
        step=step,
        expected_shape=(num_rows, num_cols),
    )
    mean2_1d, std2_1d, weight1_1d = _prepare_1d_gmm2_tensors(
        mean2=mean2,
        std2=std2,
        weight1=weight1,
        expected_shape=(num_rows, num_cols),
        device=mean.device,
    )
    if symbols.device != mean.device:
        raise ValueError(
            f"symbols device ({symbols.device}) must match mean device ({mean.device})."
        )

    syms_1d = symbols.contiguous().view(-1)
    num_elements = int(syms_1d.numel())
    blocks = plan_arithmetic_blocks(
        syms_1d,
        max_cdf_bytes=int(max_cdf_bytes),
        max_span=int(max_span),
        max_abs_symbol=MAX_ABS_SYMBOL,
    )

    body_parts: List[bytes] = []
    block_headers_bytes = 0
    chunk_cnt_bytes = 0
    raw_payload_bytes = 0
    total_cuda_chunks = 0
    max_block_span = 0
    max_block_cdf_bytes = 0
    k_min_global: Optional[int] = None
    k_max_global: Optional[int] = None
    block_dicts: List[Dict[str, int]] = []
    cdf_hashes: Optional[List[str]] = [] if return_int_cdf_hashes else None

    for blk in blocks:
        s_off = blk.elem_offset
        s_end = s_off + blk.elem_len
        lower = build_gaussian_cdf_block(
            mean_1d=mean_1d[s_off:s_end],
            std_1d=std_1d[s_off:s_end],
            step_1d=step_1d[s_off:s_end],
            k_min=blk.k_min,
            k_max=blk.k_max,
            mean2_1d=(mean2_1d[s_off:s_end] if mean2_1d is not None else None),
            std2_1d=(std2_1d[s_off:s_end] if std2_1d is not None else None),
            weight1_1d=(weight1_1d[s_off:s_end] if weight1_1d is not None else None),
        )
        if cdf_hashes is not None:
            int_cdf = float_cdf_to_int16_cdf(lower)
            cdf_hashes.append(hashlib.sha256(int_cdf.cpu().numpy().tobytes()).hexdigest())
        else:
            # Verify integer CDF boundary & monotonicity even without hashing.
            _ = float_cdf_to_int16_cdf(lower)

        shifted = (syms_1d[s_off:s_end].to(torch.int64) - int(blk.k_min)).to(torch.int16).contiguous()
        eff_chunk = min(int(cuda_chunk_size), int(blk.elem_len))
        byte_stream_t, cnt_t = arithmetic.arithmetic_encode(
            shifted,
            lower,
            int(eff_chunk),
            int(blk.elem_len),
            int(lower.shape[1]),
        )

        cnt_np = cnt_t.detach().to(device="cpu", dtype=torch.int32).numpy()
        if int(cnt_np.min()) < 0:
            raise RuntimeError("CUDA arithmetic_encode produced negative chunk byte count.")
        payload_bytes = byte_stream_t.detach().to(device="cpu", dtype=torch.uint8).numpy().tobytes()
        if int(cnt_np.sum()) != len(payload_bytes):
            raise RuntimeError(
                f"CUDA arithmetic_encode count sum {int(cnt_np.sum())} != payload len {len(payload_bytes)}."
            )

        num_cuda_chunks = int(cnt_np.shape[0])
        cnt_raw = cnt_np.astype("<i4", copy=False).tobytes()
        blk_hdr = _BLOCK_HEADER_STRUCT.pack(
            int(blk.elem_offset),
            int(blk.elem_len),
            int(blk.k_min),
            int(blk.k_max),
            num_cuda_chunks,
            len(payload_bytes),
        )
        body_parts.append(blk_hdr)
        body_parts.append(cnt_raw)
        body_parts.append(payload_bytes)

        block_headers_bytes += len(blk_hdr)
        chunk_cnt_bytes += len(cnt_raw)
        raw_payload_bytes += len(payload_bytes)
        total_cuda_chunks += num_cuda_chunks
        max_block_span = max(max_block_span, blk.span)
        max_block_cdf_bytes = max(max_block_cdf_bytes, blk.cdf_bytes)
        k_min_global = blk.k_min if k_min_global is None else min(k_min_global, blk.k_min)
        k_max_global = blk.k_max if k_max_global is None else max(k_max_global, blk.k_max)
        block_dicts.append(
            {
                "elem_offset": int(blk.elem_offset),
                "elem_len": int(blk.elem_len),
                "k_min": int(blk.k_min),
                "k_max": int(blk.k_max),
                "span": int(blk.span),
                "num_cuda_chunks": int(num_cuda_chunks),
                "payload_bytes": int(len(payload_bytes)),
            }
        )

    body = b"".join(body_parts)
    header_no_crc = _GLOBAL_HEADER_STRUCT.pack(
        SMOLAC_MAGIC,
        SMOLAC_VERSION,
        0,  # flags
        num_rows,
        num_cols,
        int(cuda_chunk_size),
        len(blocks),
        0,  # placeholder crc32
    )
    crc_val = zlib.crc32(header_no_crc[:-4] + body) & 0xFFFFFFFF
    header = header_no_crc[:-4] + struct.pack("<I", crc_val)
    stream = header + body

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stats = AttributeCodecStats(
        num_rows=num_rows,
        num_cols=num_cols,
        num_elements=num_elements,
        total_bytes=len(stream),
        global_header_bytes=len(header),
        block_headers_bytes=block_headers_bytes,
        chunk_cnt_bytes=chunk_cnt_bytes,
        raw_payload_bytes=raw_payload_bytes,
        num_blocks=len(blocks),
        num_cuda_chunks=total_cuda_chunks,
        cuda_chunk_size=int(cuda_chunk_size),
        max_cdf_bytes=int(max_cdf_bytes),
        max_span=int(max_span),
        k_min_global=k_min_global,
        k_max_global=k_max_global,
        max_block_span=max_block_span,
        max_block_cdf_bytes=max_block_cdf_bytes,
        encode_time_ms=float(elapsed_ms),
        block_specs=block_dicts,
        int_cdf_hashes=cdf_hashes,
    )
    return stream, stats


@torch.no_grad()
def decode_attributes(
    payload: Union[bytes, bytearray, memoryview],
    mean: torch.Tensor,
    std: torch.Tensor,
    step: torch.Tensor,
    expected_shape: Tuple[int, int],
    max_cdf_bytes: int = DEFAULT_MAX_CDF_BYTES,
    return_int_cdf_hashes: bool = False,
    mean2: Optional[torch.Tensor] = None,
    std2: Optional[torch.Tensor] = None,
    weight1: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, AttributeDecodeStats]:
    """Strictly validate and decode a SMOLAC01 bitstream into (int32 symbols, dequantized float)."""
    t0 = time.perf_counter()
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}.")
    raw = bytes(payload)
    if len(raw) < _GLOBAL_HEADER_STRUCT.size:
        raise ValueError(
            f"Truncated SMOLAC01 payload: {len(raw)} bytes < header {_GLOBAL_HEADER_STRUCT.size}."
        )

    header_bytes = raw[: _GLOBAL_HEADER_STRUCT.size]
    (
        magic,
        version,
        flags,
        num_rows,
        num_cols,
        cuda_chunk_size,
        num_blocks,
        stored_crc,
    ) = _GLOBAL_HEADER_STRUCT.unpack(header_bytes)

    if magic != SMOLAC_MAGIC:
        raise ValueError(f"Invalid magic {magic!r}; expected {SMOLAC_MAGIC!r}.")
    if version != SMOLAC_VERSION:
        raise ValueError(f"Unsupported SMOLAC01 version {version}; expected {SMOLAC_VERSION}.")
    if flags != 0:
        raise ValueError(f"Unsupported non-zero flags {flags}.")
    if cuda_chunk_size < 1:
        raise ValueError(f"Invalid cuda_chunk_size {cuda_chunk_size}.")

    body = raw[_GLOBAL_HEADER_STRUCT.size :]
    computed_crc = zlib.crc32(header_bytes[:-4] + body) & 0xFFFFFFFF
    if computed_crc != stored_crc:
        raise ValueError(
            f"CRC32 checksum mismatch: expected 0x{stored_crc:08x}, computed 0x{computed_crc:08x}."
        )

    exp_rows, exp_cols = int(expected_shape[0]), int(expected_shape[1])
    if (int(num_rows), int(num_cols)) != (exp_rows, exp_cols):
        raise ValueError(
            f"Decoded shape ({num_rows}, {num_cols}) does not match expected {(exp_rows, exp_cols)}."
        )

    mean_1d, std_1d, step_1d = _prepare_1d_distribution_tensors(
        mean=mean,
        std=std,
        step=step,
        expected_shape=(exp_rows, exp_cols),
    )
    mean2_1d, std2_1d, weight1_1d = _prepare_1d_gmm2_tensors(
        mean2=mean2,
        std2=std2,
        weight1=weight1,
        expected_shape=(exp_rows, exp_cols),
        device=mean.device,
    )
    total_elements = exp_rows * exp_cols
    target_dev = mean.device

    # First pass: parse and verify every block header, chunk count, and payload slice BEFORE CUDA.
    parsed_blocks: List[Tuple[ArithmeticBlockSpec, np.ndarray, bytes]] = []
    cursor = 0
    expected_offset = 0
    total_cuda_chunks = 0

    for blk_idx in range(int(num_blocks)):
        if cursor + _BLOCK_HEADER_STRUCT.size > len(body):
            raise ValueError(f"Truncated block header at block {blk_idx}.")
        elem_offset, elem_len, k_min, k_max, num_chunks, payload_len = _BLOCK_HEADER_STRUCT.unpack_from(
            body, cursor
        )
        cursor += _BLOCK_HEADER_STRUCT.size

        if elem_offset != expected_offset:
            raise ValueError(
                f"Block {blk_idx} offset mismatch: expected {expected_offset}, got {elem_offset}."
            )
        if elem_len < 1 or elem_offset + elem_len > total_elements:
            raise ValueError(
                f"Block {blk_idx} length {elem_len} at offset {elem_offset} exceeds total={total_elements}."
            )
        if k_min > k_max:
            raise ValueError(f"Block {blk_idx} invalid bounds k_min={k_min} > k_max={k_max}.")
        if abs(k_min) > MAX_ABS_SYMBOL or abs(k_max) > MAX_ABS_SYMBOL:
            raise ValueError(
                f"Block {blk_idx} bounds [{k_min}, {k_max}] exceed MAX_ABS_SYMBOL={MAX_ABS_SYMBOL}."
            )
        span = int(k_max - k_min)
        if span > MAX_SYMBOL_SPAN:
            raise ValueError(
                f"Block {blk_idx} span {span} exceeds MAX_SYMBOL_SPAN={MAX_SYMBOL_SPAN}."
            )
        cdf_bytes = 4 * int(elem_len) * (span + 2)
        if cdf_bytes > int(max_cdf_bytes):
            raise ValueError(
                f"Block {blk_idx} CDF bytes {cdf_bytes} exceeds max_cdf_bytes={max_cdf_bytes}."
            )

        eff_chunk = min(int(cuda_chunk_size), int(elem_len))
        expected_chunks = int((int(elem_len) + eff_chunk - 1) // eff_chunk)
        if int(num_chunks) != expected_chunks:
            raise ValueError(
                f"Block {blk_idx} num_cuda_chunks {num_chunks} != expected {expected_chunks}."
            )

        cnt_bytes_len = 4 * int(num_chunks)
        if cursor + cnt_bytes_len > len(body):
            raise ValueError(f"Truncated chunk count table in block {blk_idx}.")
        cnt_np = np.frombuffer(body, dtype="<i4", count=int(num_chunks), offset=cursor).copy()
        cursor += cnt_bytes_len

        if int(cnt_np.min()) < 0:
            raise ValueError(f"Block {blk_idx} contains negative chunk byte count.")
        if int(cnt_np.sum()) != int(payload_len):
            raise ValueError(
                f"Block {blk_idx} sum(cnt)={int(cnt_np.sum())} != payload_len={payload_len}."
            )
        if cursor + int(payload_len) > len(body):
            raise ValueError(f"Truncated byte stream in block {blk_idx}.")
        block_payload = body[cursor : cursor + int(payload_len)]
        cursor += int(payload_len)

        parsed_blocks.append(
            (
                ArithmeticBlockSpec(
                    elem_offset=int(elem_offset),
                    elem_len=int(elem_len),
                    k_min=int(k_min),
                    k_max=int(k_max),
                ),
                cnt_np,
                block_payload,
            )
        )
        expected_offset += int(elem_len)
        total_cuda_chunks += int(num_chunks)

    if expected_offset != total_elements:
        raise ValueError(
            f"Block coverage {expected_offset} does not match total elements {total_elements}."
        )
    if cursor != len(body):
        raise ValueError(
            f"Trailing unparsed bytes in SMOLAC01 payload: cursor={cursor}, body={len(body)}."
        )

    if total_elements == 0:
        empty_syms = torch.empty((exp_rows, exp_cols), dtype=torch.int32, device=target_dev)
        empty_vals = torch.empty((exp_rows, exp_cols), dtype=torch.float32, device=target_dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return (
            empty_syms,
            empty_vals,
            AttributeDecodeStats(
                num_rows=exp_rows,
                num_cols=exp_cols,
                num_elements=0,
                total_bytes=len(raw),
                num_blocks=0,
                num_cuda_chunks=0,
                cuda_chunk_size=int(cuda_chunk_size),
                decode_time_ms=float(elapsed_ms),
                crc32_hex=f"0x{stored_crc:08x}",
                int_cdf_hashes=[] if return_int_cdf_hashes else None,
            ),
        )

    out_syms_1d = torch.empty((total_elements,), dtype=torch.int32, device=target_dev)
    cdf_hashes: Optional[List[str]] = [] if return_int_cdf_hashes else None

    for blk, cnt_np, block_payload in parsed_blocks:
        s_off = blk.elem_offset
        s_end = s_off + blk.elem_len
        lower = build_gaussian_cdf_block(
            mean_1d=mean_1d[s_off:s_end],
            std_1d=std_1d[s_off:s_end],
            step_1d=step_1d[s_off:s_end],
            k_min=blk.k_min,
            k_max=blk.k_max,
            mean2_1d=(mean2_1d[s_off:s_end] if mean2_1d is not None else None),
            std2_1d=(std2_1d[s_off:s_end] if std2_1d is not None else None),
            weight1_1d=(weight1_1d[s_off:s_end] if weight1_1d is not None else None),
        )
        if cdf_hashes is not None:
            int_cdf = float_cdf_to_int16_cdf(lower)
            cdf_hashes.append(hashlib.sha256(int_cdf.cpu().numpy().tobytes()).hexdigest())
        else:
            _ = float_cdf_to_int16_cdf(lower)

        cnt_t = torch.from_numpy(cnt_np).to(device=target_dev, dtype=torch.int32).contiguous()
        payload_np = np.frombuffer(block_payload, dtype=np.uint8).copy()
        payload_t = torch.from_numpy(payload_np).to(device=target_dev, dtype=torch.uint8).contiguous()

        eff_chunk = min(int(cuda_chunk_size), int(blk.elem_len))
        decoded_rel = arithmetic.arithmetic_decode(
            lower,
            payload_t,
            cnt_t,
            int(eff_chunk),
            int(blk.elem_len),
            int(lower.shape[1]),
        )
        out_syms_1d[s_off:s_end] = decoded_rel.to(torch.int32) + int(blk.k_min)

    symbols_2d = out_syms_1d.view(exp_rows, exp_cols)
    dequantized_2d = dequantization(symbols_2d, step, check_bounds=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stats = AttributeDecodeStats(
        num_rows=exp_rows,
        num_cols=exp_cols,
        num_elements=total_elements,
        total_bytes=len(raw),
        num_blocks=int(num_blocks),
        num_cuda_chunks=int(total_cuda_chunks),
        cuda_chunk_size=int(cuda_chunk_size),
        decode_time_ms=float(elapsed_ms),
        crc32_hex=f"0x{stored_crc:08x}",
        int_cdf_hashes=cdf_hashes,
    )
    return symbols_2d, dequantized_2d, stats


def serialize_mlp_h_weights(
    mlp_h: Union[SmolGlobalEntropyParams, SmolLocalPosGeomEntropyParams, SmolHierQKVGeomEntropyParams],
    mlp_dtype: str = "float32",
) -> bytes:
    """Serialize hash-free entropy parameters (SMOLGE01 global, SMOLGE02 Phase 1, or SMOLGE03 Phase 2)."""
    if mlp_dtype not in SUPPORTED_MLP_DTYPES:
        raise ValueError(
            f"Unsupported mlp_dtype {mlp_dtype!r}; expected one of {SUPPORTED_MLP_DTYPES}."
        )
    dtype_code = 1 if mlp_dtype == "float16" else 0
    np_dtype = np.dtype("<f2") if mlp_dtype == "float16" else np.dtype("<f4")
    torch_dtype = _MLP_DTYPE_MAP[mlp_dtype]

    if isinstance(mlp_h, SmolGlobalEntropyParams):
        cfg = mlp_h.config
        step_mode_code = 1 if cfg.scale_step_mode == "dual" else 0
        raw_np = (
            mlp_h.raw_logits.detach()
            .to(device="cpu", dtype=torch_dtype)
            .contiguous()
            .numpy()
            .astype(np_dtype, copy=False)
        )
        header = _SMOLGE_HEADER_STRUCT.pack(
            SMOLGE_MAGIC,
            int(SMOLGE_VERSION),
            int(dtype_code),
            int(cfg.feat_dim),
            int(cfg.rotation_dim),
            int(cfg.gmm_components),
            int(step_mode_code),
            int(raw_np.size),
            float(cfg.sigma_min),
            float(cfg.q_min),
            float(cfg.q_base_feature),
            float(cfg.q_base_scaling),
            float(cfg.q_base_rotation),
            float(cfg.effective_q_base_s1),
            float(cfg.effective_q_base_delta),
        )
        return header + raw_np.tobytes()

    if isinstance(mlp_h, SmolLocalPosGeomEntropyParams):
        cfg = mlp_h.config
        step_mode_code = 1 if cfg.scale_step_mode == "dual" else 0
        chunks: List[bytes] = []
        total_params = 0
        for _, tensor in mlp_h.ordered_serialized_tensors():
            arr = (
                tensor.detach()
                .to(device="cpu", dtype=torch_dtype)
                .contiguous()
                .reshape(-1)
                .numpy()
                .astype(np_dtype, copy=False)
            )
            chunks.append(arr.tobytes())
            total_params += int(arr.size)
        header = _SMOLGE02_HEADER_STRUCT.pack(
            SMOLGE02_MAGIC,
            int(SMOLGE02_VERSION),
            int(dtype_code),
            int(cfg.feat_dim),
            int(cfg.rotation_dim),
            int(cfg.gmm_components),
            int(step_mode_code),
            int(mlp_h.knn_k),
            int(mlp_h.pos_hidden_dim),
            int(mlp_h.morton_window),
            int(total_params),
            float(cfg.sigma_min),
            float(cfg.q_min),
            float(cfg.q_base_feature),
            float(cfg.q_base_scaling),
            float(cfg.q_base_rotation),
            float(cfg.effective_q_base_s1),
            float(cfg.effective_q_base_delta),
        )
        return header + b"".join(chunks)

    if isinstance(mlp_h, SmolHierQKVGeomEntropyParams):
        cfg = mlp_h.config
        step_mode_code = 1 if cfg.scale_step_mode == "dual" else 0
        attn_mode_code = 0 if str(mlp_h.cross_attn_mode) == "qkv" else 1
        chunks_h: List[bytes] = []
        total_params = 0
        for _, tensor in mlp_h.ordered_serialized_tensors():
            arr = (
                tensor.detach()
                .to(device="cpu", dtype=torch_dtype)
                .contiguous()
                .reshape(-1)
                .numpy()
                .astype(np_dtype, copy=False)
            )
            chunks_h.append(arr.tobytes())
            total_params += int(arr.size)
        if bool(mlp_h.enable_local_rot_frame):
            feat_flags = (
                (1 if bool(mlp_h.enable_feature_context) else 0)
                | (2 if bool(mlp_h.detach_ref_feat) else 0)
                | 4
            )
            header = _SMOLGE05_HEADER_STRUCT.pack(
                SMOLGE05_MAGIC,
                int(SMOLGE05_VERSION),
                int(dtype_code),
                int(cfg.feat_dim),
                int(cfg.rotation_dim),
                int(cfg.gmm_components),
                int(step_mode_code),
                int(mlp_h.knn_k),
                int(mlp_h.pos_hidden_dim),
                int(mlp_h.cross_k),
                int(attn_mode_code),
                int(feat_flags),
                int(mlp_h.morton_window),
                int(total_params),
                float(cfg.sigma_min),
                float(cfg.q_min),
                float(cfg.q_base_feature),
                float(cfg.q_base_scaling),
                float(cfg.q_base_rotation),
                float(cfg.effective_q_base_s1),
                float(cfg.effective_q_base_delta),
            )
        elif bool(mlp_h.enable_feature_context):
            feat_flags = 1 | (2 if bool(mlp_h.detach_ref_feat) else 0)
            header = _SMOLGE04_HEADER_STRUCT.pack(
                SMOLGE04_MAGIC,
                int(SMOLGE04_VERSION),
                int(dtype_code),
                int(cfg.feat_dim),
                int(cfg.rotation_dim),
                int(cfg.gmm_components),
                int(step_mode_code),
                int(mlp_h.knn_k),
                int(mlp_h.pos_hidden_dim),
                int(mlp_h.cross_k),
                int(attn_mode_code),
                int(feat_flags),
                int(mlp_h.morton_window),
                int(total_params),
                float(cfg.sigma_min),
                float(cfg.q_min),
                float(cfg.q_base_feature),
                float(cfg.q_base_scaling),
                float(cfg.q_base_rotation),
                float(cfg.effective_q_base_s1),
                float(cfg.effective_q_base_delta),
            )
        else:
            header = _SMOLGE03_HEADER_STRUCT.pack(
                SMOLGE03_MAGIC,
                int(SMOLGE03_VERSION),
                int(dtype_code),
                int(cfg.feat_dim),
                int(cfg.rotation_dim),
                int(cfg.gmm_components),
                int(step_mode_code),
                int(mlp_h.knn_k),
                int(mlp_h.pos_hidden_dim),
                int(mlp_h.cross_k),
                int(attn_mode_code),
                int(mlp_h.morton_window),
                int(total_params),
                float(cfg.sigma_min),
                float(cfg.q_min),
                float(cfg.q_base_feature),
                float(cfg.q_base_scaling),
                float(cfg.q_base_rotation),
                float(cfg.effective_q_base_s1),
                float(cfg.effective_q_base_delta),
            )
        return header + b"".join(chunks_h)

    raise TypeError(
        "Expected SmolGlobalEntropyParams, SmolLocalPosGeomEntropyParams, or "
        f"SmolHierQKVGeomEntropyParams, got {type(mlp_h).__name__}."
    )


def deserialize_mlp_h_weights(
    payload: Union[bytes, bytearray, memoryview],
    device: Union[str, torch.device] = "cuda",
) -> Tuple[
    Union[SmolGlobalEntropyParams, SmolLocalPosGeomEntropyParams, SmolHierQKVGeomEntropyParams],
    Dict[str, Any],
]:
    """Restore standalone SMOLGE01/02/03 entropy parameters into float32."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}.")
    raw_bytes = bytes(payload)
    target_dev = torch.device(device)

    if raw_bytes.startswith(SMOLGE05_MAGIC) or raw_bytes.startswith(SMOLGE04_MAGIC):
        is_v5 = raw_bytes.startswith(SMOLGE05_MAGIC)
        tag = "SMOLGE05" if is_v5 else "SMOLGE04"
        expected_magic = SMOLGE05_MAGIC if is_v5 else SMOLGE04_MAGIC
        expected_ver = SMOLGE05_VERSION if is_v5 else SMOLGE04_VERSION
        if len(raw_bytes) < _SMOLGE04_HEADER_STRUCT.size:
            raise ValueError(f"Truncated {tag} entropy parameter payload.")
        (
            magic,
            version,
            dtype_code,
            feat_dim,
            rotation_dim,
            gmm_components,
            step_mode_code,
            knn_k,
            pos_hidden_dim,
            cross_k,
            attn_mode_code,
            feat_flags,
            morton_window,
            total_params,
            sigma_min,
            q_min,
            q_base_feature,
            q_base_scaling,
            q_base_rotation,
            q_base_s1,
            q_base_delta,
        ) = _SMOLGE04_HEADER_STRUCT.unpack_from(raw_bytes, 0)
        if magic != expected_magic or int(version) != expected_ver:
            raise ValueError(f"Unsupported {tag} version {version!r}.")
        if int(dtype_code) == 1:
            mlp_dtype = "float16"
            np_dtype = np.dtype("<f2")
        elif int(dtype_code) == 0:
            mlp_dtype = "float32"
            np_dtype = np.dtype("<f4")
        else:
            raise ValueError(f"Unsupported {tag} dtype_code {dtype_code!r}.")
        if int(attn_mode_code) == 0:
            cross_attn_mode = "qkv"
        elif int(attn_mode_code) == 1:
            cross_attn_mode = "fixed_dist"
        else:
            raise ValueError(f"Unsupported {tag} attn_mode_code {attn_mode_code!r}.")
        enable_feat_ctx = bool(int(feat_flags) & 1)
        detach_ref_feat = bool(int(feat_flags) & 2)
        enable_local_rot = bool(int(feat_flags) & 4) if is_v5 else False
        scale_step_mode = "dual" if int(step_mode_code) == 1 else "shared"
        cfg = SmolProbabilityMLPConfig(
            feat_dim=int(feat_dim),
            sigma_min=float(sigma_min),
            q_min=float(q_min),
            q_base_feature=float(q_base_feature),
            q_base_scaling=float(q_base_scaling),
            scale_step_mode=scale_step_mode,
            q_base_s1=(float(q_base_s1) if scale_step_mode == "dual" else None),
            q_base_delta=(float(q_base_delta) if scale_step_mode == "dual" else None),
            rotation_dim=int(rotation_dim),
            q_base_rotation=float(q_base_rotation),
            gmm_components=int(gmm_components),
        )
        mod = SmolHierQKVGeomEntropyParams(
            config=cfg,
            pos_hidden_dim=int(pos_hidden_dim),
            knn_k=int(knn_k),
            cross_k=int(cross_k),
            morton_window=int(morton_window),
            cross_attn_mode=cross_attn_mode,
            enable_feature_context=enable_feat_ctx,
            detach_ref_feat=detach_ref_feat,
            enable_local_rot_frame=enable_local_rot,
        ).to(device=target_dev, dtype=torch.float32)
        tensors = mod.ordered_serialized_tensors()
        expected_params = sum(int(t.numel()) for _, t in tensors)
        if int(total_params) != expected_params:
            raise ValueError(
                f"{tag} param count mismatch: header={total_params}, expected={expected_params}."
            )
        body = raw_bytes[_SMOLGE04_HEADER_STRUCT.size :]
        expected_body_bytes = int(total_params) * int(np_dtype.itemsize)
        if len(body) != expected_body_bytes:
            raise ValueError(
                f"{tag} body length mismatch: got {len(body)}, expected {expected_body_bytes}."
            )
        flat_f32 = np.frombuffer(body, dtype=np_dtype).astype(np.float32, copy=True)
        offset = 0
        with torch.no_grad():
            for _, tensor in tensors:
                cnt = int(tensor.numel())
                sl = flat_f32[offset : offset + cnt].reshape(tuple(tensor.shape))
                tensor.copy_(torch.from_numpy(sl).to(device=target_dev, dtype=torch.float32))
                offset += cnt
        mod.eval()
        return mod, {
            "mlp_dtype": mlp_dtype,
            "context_mode": "hier_qkv_geom",
            "pos_hidden_dim": int(pos_hidden_dim),
            "knn_k": int(knn_k),
            "cross_k": int(cross_k),
            "cross_attn_mode": cross_attn_mode,
            "hier_feature_context": enable_feat_ctx,
            "hier_detach_ref_feat": detach_ref_feat,
            "hier_local_rot_frame": enable_local_rot,
            "morton_window": int(morton_window),
            "config": cfg.to_dict(),
        }

    if raw_bytes.startswith(SMOLGE03_MAGIC):
        if len(raw_bytes) < _SMOLGE03_HEADER_STRUCT.size:
            raise ValueError("Truncated SMOLGE03 entropy parameter payload.")
        (
            magic,
            version,
            dtype_code,
            feat_dim,
            rotation_dim,
            gmm_components,
            step_mode_code,
            knn_k,
            pos_hidden_dim,
            cross_k,
            attn_mode_code,
            morton_window,
            total_params,
            sigma_min,
            q_min,
            q_base_feature,
            q_base_scaling,
            q_base_rotation,
            q_base_s1,
            q_base_delta,
        ) = _SMOLGE03_HEADER_STRUCT.unpack_from(raw_bytes, 0)
        if magic != SMOLGE03_MAGIC or int(version) != SMOLGE03_VERSION:
            raise ValueError(f"Unsupported SMOLGE03 version {version!r}.")
        if int(dtype_code) == 1:
            mlp_dtype = "float16"
            np_dtype = np.dtype("<f2")
        elif int(dtype_code) == 0:
            mlp_dtype = "float32"
            np_dtype = np.dtype("<f4")
        else:
            raise ValueError(f"Unsupported SMOLGE03 dtype_code {dtype_code!r}.")
        if int(attn_mode_code) == 0:
            cross_attn_mode = "qkv"
        elif int(attn_mode_code) == 1:
            cross_attn_mode = "fixed_dist"
        else:
            raise ValueError(f"Unsupported SMOLGE03 attn_mode_code {attn_mode_code!r}.")
        scale_step_mode = "dual" if int(step_mode_code) == 1 else "shared"
        cfg = SmolProbabilityMLPConfig(
            feat_dim=int(feat_dim),
            sigma_min=float(sigma_min),
            q_min=float(q_min),
            q_base_feature=float(q_base_feature),
            q_base_scaling=float(q_base_scaling),
            scale_step_mode=scale_step_mode,
            q_base_s1=(float(q_base_s1) if scale_step_mode == "dual" else None),
            q_base_delta=(float(q_base_delta) if scale_step_mode == "dual" else None),
            rotation_dim=int(rotation_dim),
            q_base_rotation=float(q_base_rotation),
            gmm_components=int(gmm_components),
        )
        mod = SmolHierQKVGeomEntropyParams(
            config=cfg,
            pos_hidden_dim=int(pos_hidden_dim),
            knn_k=int(knn_k),
            cross_k=int(cross_k),
            morton_window=int(morton_window),
            cross_attn_mode=cross_attn_mode,
        ).to(device=target_dev, dtype=torch.float32)
        tensors = mod.ordered_serialized_tensors()
        expected_params = sum(int(t.numel()) for _, t in tensors)
        if int(total_params) != expected_params:
            raise ValueError(
                f"SMOLGE03 param count mismatch: header={total_params}, expected={expected_params}."
            )
        body = raw_bytes[_SMOLGE03_HEADER_STRUCT.size :]
        expected_body_bytes = int(total_params) * int(np_dtype.itemsize)
        if len(body) != expected_body_bytes:
            raise ValueError(
                f"SMOLGE03 body length mismatch: got {len(body)}, expected {expected_body_bytes}."
            )
        flat_f32 = np.frombuffer(body, dtype=np_dtype).astype(np.float32, copy=True)
        offset = 0
        with torch.no_grad():
            for _, tensor in tensors:
                cnt = int(tensor.numel())
                sl = flat_f32[offset : offset + cnt].reshape(tuple(tensor.shape))
                tensor.copy_(torch.from_numpy(sl).to(device=target_dev, dtype=torch.float32))
                offset += cnt
        mod.eval()
        return mod, {
            "mlp_dtype": mlp_dtype,
            "context_mode": "hier_qkv_geom",
            "pos_hidden_dim": int(pos_hidden_dim),
            "knn_k": int(knn_k),
            "cross_k": int(cross_k),
            "cross_attn_mode": cross_attn_mode,
            "hier_feature_context": False,
            "hier_detach_ref_feat": False,
            "hier_local_rot_frame": False,
            "morton_window": int(morton_window),
            "config": cfg.to_dict(),
        }

    if raw_bytes.startswith(SMOLGE02_MAGIC):
        if len(raw_bytes) < _SMOLGE02_HEADER_STRUCT.size:
            raise ValueError("Truncated SMOLGE02 entropy parameter payload.")
        (
            magic,
            version,
            dtype_code,
            feat_dim,
            rotation_dim,
            gmm_components,
            step_mode_code,
            knn_k,
            pos_hidden_dim,
            morton_window,
            total_params,
            sigma_min,
            q_min,
            q_base_feature,
            q_base_scaling,
            q_base_rotation,
            q_base_s1,
            q_base_delta,
        ) = _SMOLGE02_HEADER_STRUCT.unpack_from(raw_bytes, 0)
        if magic != SMOLGE02_MAGIC or int(version) != SMOLGE02_VERSION:
            raise ValueError(f"Unsupported SMOLGE02 version {version!r}.")
        if int(dtype_code) == 1:
            mlp_dtype = "float16"
            np_dtype = np.dtype("<f2")
        elif int(dtype_code) == 0:
            mlp_dtype = "float32"
            np_dtype = np.dtype("<f4")
        else:
            raise ValueError(f"Unsupported SMOLGE02 dtype_code {dtype_code!r}.")
        scale_step_mode = "dual" if int(step_mode_code) == 1 else "shared"
        cfg = SmolProbabilityMLPConfig(
            feat_dim=int(feat_dim),
            sigma_min=float(sigma_min),
            q_min=float(q_min),
            q_base_feature=float(q_base_feature),
            q_base_scaling=float(q_base_scaling),
            scale_step_mode=scale_step_mode,
            q_base_s1=(float(q_base_s1) if scale_step_mode == "dual" else None),
            q_base_delta=(float(q_base_delta) if scale_step_mode == "dual" else None),
            rotation_dim=int(rotation_dim),
            q_base_rotation=float(q_base_rotation),
            gmm_components=int(gmm_components),
        )
        mod = SmolLocalPosGeomEntropyParams(
            config=cfg,
            pos_hidden_dim=int(pos_hidden_dim),
            knn_k=int(knn_k),
            morton_window=int(morton_window),
        ).to(device=target_dev, dtype=torch.float32)
        tensors = mod.ordered_serialized_tensors()
        expected_params = sum(int(t.numel()) for _, t in tensors)
        if int(total_params) != expected_params:
            raise ValueError(
                f"SMOLGE02 param count mismatch: header={total_params}, expected={expected_params}."
            )
        body = raw_bytes[_SMOLGE02_HEADER_STRUCT.size :]
        expected_body_bytes = int(total_params) * int(np_dtype.itemsize)
        if len(body) != expected_body_bytes:
            raise ValueError(
                f"SMOLGE02 body length mismatch: got {len(body)}, expected {expected_body_bytes}."
            )
        flat_f32 = np.frombuffer(body, dtype=np_dtype).astype(np.float32, copy=True)
        offset = 0
        with torch.no_grad():
            for _, tensor in tensors:
                cnt = int(tensor.numel())
                sl = flat_f32[offset : offset + cnt].reshape(tuple(tensor.shape))
                tensor.copy_(torch.from_numpy(sl).to(device=target_dev, dtype=torch.float32))
                offset += cnt
        mod.eval()
        return mod, {
            "mlp_dtype": mlp_dtype,
            "context_mode": "local_pos_geom",
            "pos_hidden_dim": int(pos_hidden_dim),
            "knn_k": int(knn_k),
            "morton_window": int(morton_window),
            "config": cfg.to_dict(),
        }

    if not raw_bytes.startswith(SMOLGE_MAGIC) or len(raw_bytes) < _SMOLGE_HEADER_STRUCT.size:
        raise ValueError("Invalid or truncated SMOLGE01/SMOLGE02 entropy parameter payload.")
    (
        magic,
        version,
        dtype_code,
        feat_dim,
        rotation_dim,
        gmm_components,
        step_mode_code,
        num_params,
        sigma_min,
        q_min,
        q_base_feature,
        q_base_scaling,
        q_base_rotation,
        q_base_s1,
        q_base_delta,
    ) = _SMOLGE_HEADER_STRUCT.unpack_from(raw_bytes, 0)
    if magic != SMOLGE_MAGIC or int(version) != SMOLGE_VERSION:
        raise ValueError(f"Unsupported SMOLGE version {version!r}.")
    if int(dtype_code) == 1:
        mlp_dtype = "float16"
        np_dtype = np.dtype("<f2")
    elif int(dtype_code) == 0:
        mlp_dtype = "float32"
        np_dtype = np.dtype("<f4")
    else:
        raise ValueError(f"Unsupported SMOLGE dtype_code {dtype_code!r}.")
    scale_step_mode = "dual" if int(step_mode_code) == 1 else "shared"
    cfg = SmolProbabilityMLPConfig(
        feat_dim=int(feat_dim),
        sigma_min=float(sigma_min),
        q_min=float(q_min),
        q_base_feature=float(q_base_feature),
        q_base_scaling=float(q_base_scaling),
        scale_step_mode=scale_step_mode,
        q_base_s1=(float(q_base_s1) if scale_step_mode == "dual" else None),
        q_base_delta=(float(q_base_delta) if scale_step_mode == "dual" else None),
        rotation_dim=int(rotation_dim),
        q_base_rotation=float(q_base_rotation),
        gmm_components=int(gmm_components),
    )
    if int(num_params) != cfg.output_dim:
        raise ValueError(
            f"SMOLGE param count mismatch: header={num_params}, config.output_dim={cfg.output_dim}."
        )
    body = raw_bytes[_SMOLGE_HEADER_STRUCT.size :]
    expected_body_bytes = int(num_params) * int(np_dtype.itemsize)
    if len(body) != expected_body_bytes:
        raise ValueError(
            f"SMOLGE body length mismatch: got {len(body)}, expected {expected_body_bytes}."
        )
    arr_f32 = np.frombuffer(body, dtype=np_dtype).astype(np.float32, copy=True)
    mod = SmolGlobalEntropyParams(config=cfg).to(device=target_dev, dtype=torch.float32)
    with torch.no_grad():
        mod.raw_logits.copy_(torch.from_numpy(arr_f32).to(device=target_dev, dtype=torch.float32))
    mod.eval()
    return mod, {
        "mlp_dtype": mlp_dtype,
        "context_mode": "global_gmm",
        "config": cfg.to_dict(),
    }


def _build_entropy_context_from_serialized(
    hash_bytes: bytes,
    mlp_h_bytes: bytes,
    context_config: Optional[SmolEntropyContextConfig] = None,
    device: Union[str, torch.device] = "cuda",
) -> Tuple[SmolEntropyContextModel, Dict[str, Any]]:
    target_dev = torch.device(device)
    if len(hash_bytes) != 0:
        raise ValueError(f"Expected empty hash_bytes in hash-free mode, got {len(hash_bytes)} bytes.")
    restored_mlp, mlp_meta = deserialize_mlp_h_weights(mlp_h_bytes, device=target_dev)
    got_mc = restored_mlp.config
    got_mode = str(mlp_meta.get("context_mode", "global_gmm"))
    if context_config is None:
        resolved_cfg = SmolEntropyContextConfig(
            mlp_config=got_mc,
            context_mode=got_mode,
            pos_hidden_dim=int(mlp_meta.get("pos_hidden_dim", 16)),
            knn_k=int(mlp_meta.get("knn_k", 8)),
            morton_window=int(mlp_meta.get("morton_window", 32)),
            cross_k=int(mlp_meta.get("cross_k", 8)),
            cross_attn_mode=str(mlp_meta.get("cross_attn_mode", "qkv")),
            hier_feature_context=bool(mlp_meta.get("hier_feature_context", False)),
            hier_detach_ref_feat=bool(mlp_meta.get("hier_detach_ref_feat", False)),
            hier_local_rot_frame=bool(mlp_meta.get("hier_local_rot_frame", False)),
        )
    else:
        exp_mc = context_config.mlp_config
        if (
            exp_mc.feat_dim != got_mc.feat_dim
            or exp_mc.rotation_dim != got_mc.rotation_dim
            or exp_mc.gmm_components != got_mc.gmm_components
            or exp_mc.scale_step_mode != got_mc.scale_step_mode
            or str(context_config.context_mode) != got_mode
            or not math.isclose(exp_mc.sigma_min, got_mc.sigma_min, rel_tol=1e-6, abs_tol=1e-9)
            or not math.isclose(exp_mc.q_min, got_mc.q_min, rel_tol=1e-6, abs_tol=1e-9)
            or not math.isclose(exp_mc.q_base_feature, got_mc.q_base_feature, rel_tol=1e-6, abs_tol=1e-9)
            or not math.isclose(exp_mc.q_base_scaling, got_mc.q_base_scaling, rel_tol=1e-6, abs_tol=1e-9)
            or not math.isclose(exp_mc.q_base_rotation, got_mc.q_base_rotation, rel_tol=1e-6, abs_tol=1e-9)
        ):
            raise ValueError(
                f"Serialized entropy config mismatches context_config: mode={got_mode} vs {context_config.context_mode}, {got_mc} != {exp_mc}."
            )
        resolved_cfg = SmolEntropyContextConfig(
            mlp_config=got_mc,
            mlp_h_lr_init=context_config.mlp_h_lr_init,
            mlp_h_lr_final=context_config.mlp_h_lr_final,
            lr_horizon=context_config.lr_horizon,
            lr_start_step=context_config.lr_start_step,
            context_mode=got_mode,
            pos_hidden_dim=int(mlp_meta.get("pos_hidden_dim", context_config.pos_hidden_dim)),
            knn_k=int(mlp_meta.get("knn_k", context_config.knn_k)),
            morton_window=int(mlp_meta.get("morton_window", context_config.morton_window)),
            topology_refresh_interval=int(context_config.topology_refresh_interval),
            cross_k=int(mlp_meta.get("cross_k", context_config.cross_k)),
            cross_attn_mode=str(mlp_meta.get("cross_attn_mode", context_config.cross_attn_mode)),
            hier_feature_context=bool(
                mlp_meta.get("hier_feature_context", context_config.hier_feature_context)
            ),
            hier_detach_ref_feat=bool(
                mlp_meta.get("hier_detach_ref_feat", context_config.hier_detach_ref_feat)
            ),
            hier_local_rot_frame=bool(
                mlp_meta.get("hier_local_rot_frame", context_config.hier_local_rot_frame)
            ),
        )
    ctx = SmolEntropyContextModel(config=resolved_cfg, device=target_dev)
    ctx.mlp_h = restored_mlp
    ctx.eval()
    return ctx, {"hash_meta": None, "mlp_meta": mlp_meta}


def pack_hier_level_streams(b0: bytes, b1: bytes, b2: bytes) -> bytes:
    """Wrap 3 causal level SMOLAC01 payloads (L0, L1, L2) with a 20-byte SMOLHL01 header."""
    return _SMOLHL01_HEADER_STRUCT.pack(SMOLHL01_MAGIC, len(b0), len(b1), len(b2)) + b0 + b1 + b2


def unpack_hier_level_streams(payload: Union[bytes, bytearray, memoryview]) -> Tuple[bytes, bytes, bytes]:
    """Unpack 3 causal level SMOLAC01 payloads (L0, L1, L2) from a SMOLHL01 framed blob."""
    raw = bytes(payload)
    if len(raw) < _SMOLHL01_HEADER_STRUCT.size or not raw.startswith(SMOLHL01_MAGIC):
        raise ValueError("Invalid or truncated SMOLHL01 hierarchical stream container.")
    magic, n0, n1, n2 = _SMOLHL01_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != SMOLHL01_MAGIC:
        raise ValueError(f"Invalid SMOLHL01 magic {magic!r}.")
    off0 = _SMOLHL01_HEADER_STRUCT.size
    off1 = off0 + int(n0)
    off2 = off1 + int(n1)
    off3 = off2 + int(n2)
    if off3 != len(raw):
        raise ValueError(f"SMOLHL01 length mismatch: header sum={off3}, actual={len(raw)}.")
    return raw[off0:off1], raw[off1:off2], raw[off2:off3]


@torch.no_grad()
def encode_hier_geom_streams(
    ser_ctx: SmolEntropyContextModel,
    canonical_xyz: torch.Tensor,
    raw_log_scaling: torch.Tensor,
    raw_rotation: Optional[torch.Tensor],
    raw_feature: Optional[torch.Tensor] = None,
    aabb: Optional[Any] = None,
    morton_codes: Optional[torch.Tensor] = None,
    context_batch_size: int = DEFAULT_CONTEXT_BATCH_SIZE,
    cuda_chunk_size: int = DEFAULT_CUDA_CHUNK_SIZE,
    max_cdf_bytes: int = DEFAULT_MAX_CDF_BYTES,
    return_int_cdf_hashes: bool = False,
) -> Dict[str, Any]:
    """Strictly causal L0 -> L1 -> L2 hard-quantization and arithmetic encoding for hier_qkv_geom."""
    if not isinstance(ser_ctx.mlp_h, SmolHierQKVGeomEntropyParams):
        raise TypeError("encode_hier_geom_streams requires SmolHierQKVGeomEntropyParams.")
    mod = ser_ctx.mlp_h
    n = int(canonical_xyz.shape[0])
    dev = canonical_xyz.device
    has_rot = (raw_rotation is not None) and (int(mod.config.rotation_dim) > 0)
    hier_feat = bool(mod.enable_feature_context)
    local_rot = bool(mod.enable_local_rot_frame) and has_rot
    feat_dim = int(mod.config.feat_dim)
    if hier_feat and raw_feature is None:
        raise ValueError("raw_feature must be provided when enable_feature_context=True.")

    geom_cache = ser_ctx.resolve_hier_geometry_cache(
        xyz=canonical_xyz,
        mode="encode",
        aabb=aabb,
        morton_codes=morton_codes,
    )
    h_pos = mod.encode_all_positions(geom_cache=geom_cache, chunk_size=int(context_batch_size), mode="encode")

    def _enc_stream(sym: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, st: torch.Tensor):
        return encode_attributes(
            symbols=sym,
            mean=mu,
            std=sd,
            step=st,
            max_cdf_bytes=int(max_cdf_bytes),
            max_span=MAX_SYMBOL_SPAN,
            cuda_chunk_size=int(cuda_chunk_size),
            return_int_cdf_hashes=bool(return_int_cdf_hashes),
        )

    # --- Level 0 ---
    s_m0, s_s0, rqs0, s_st0, r_m0, r_s0, rqr0, r_st0 = mod.predict_level_l0(
        geom_cache=geom_cache, h_pos=h_pos, chunk_size=int(context_batch_size), mode="encode"
    )
    q_s0, sym_s0 = hard_quantization(raw_log_scaling[geom_cache.l0_idx], s_st0, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
    sb0, st_s0 = _enc_stream(sym_s0, s_m0, s_s0, s_st0)
    q_r0 = q_dr0 = sym_r0 = rb0 = st_r0 = None
    l0_coh_n_mean = 0.0
    l0_coh_t_mean = 0.0
    if has_rot:
        assert raw_rotation is not None
        if local_rot:
            pca_q_all, pca_cn_all, pca_ct_all = geom_cache.get_pca_local_frames()
            q_loc0 = pca_q_all[geom_cache.l0_idx]
            coh_n0 = pca_cn_all[geom_cache.l0_idx]
            coh_t0 = pca_ct_all[geom_cache.l0_idx]
            r_m0, r_s0, rqr0, r_st0 = mod.predict_level_local_rot(
                level_tag="l0",
                ctx_feat=h_pos[geom_cache.l0_idx],
                coh_n=coh_n0,
                coh_t=coh_t0,
                decoded_log_s=q_s0,
                chunk_size=int(context_batch_size),
                mode="encode",
            )
            raw_dr0 = global_v_rp_to_local_d2_v_rp(raw_rotation[geom_cache.l0_idx], q_loc0)
            q_dr0, sym_r0 = hard_quantization(raw_dr0, r_st0, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
            rb0, st_r0 = _enc_stream(sym_r0, r_m0, r_s0, r_st0)
            q_r0 = local_v_rp_to_global_d2_v_rp(q_dr0, q_loc0)
            if coh_n0.numel() > 0:
                l0_coh_n_mean = float(coh_n0.mean().item())
                l0_coh_t_mean = float(coh_t0.mean().item())
        else:
            assert r_m0 is not None and r_s0 is not None and r_st0 is not None
            q_r0, sym_r0 = hard_quantization(raw_rotation[geom_cache.l0_idx], r_st0, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
            q_dr0 = q_r0
            rb0, st_r0 = _enc_stream(sym_r0, r_m0, r_s0, r_st0)
    f_m0 = f_s0 = rqf0 = f_st0 = q_f0 = sym_f0 = fb0 = st_f0 = None
    if hier_feat:
        assert raw_feature is not None
        n0 = int(geom_cache.l0_idx.numel())
        f_m0, f_s0, rqf0, f_st0 = mod.predict_feature_global(n0)
        q_f0, sym_f0 = hard_quantization(raw_feature[geom_cache.l0_idx], f_st0, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
        fb0, st_f0 = _enc_stream(sym_f0, f_m0, f_s0, f_st0)

    # --- Level 1 (queries exact dequantized L0) ---
    s_m1, s_s1, rqs1, s_st1, r_m1, r_s1, rqr1, r_st1, f_m1, f_s1, rqf1, f_st1, lrot_aux1, diag1 = mod.predict_level_cross(
        level_idx=0,
        geom_cache=geom_cache,
        h_pos=h_pos,
        ref_log_s=q_s0,
        ref_v_rp=q_r0,
        ref_feat=q_f0,
        chunk_size=int(context_batch_size),
        mode="encode",
        return_attn_stats=True,
    )
    q_s1, sym_s1 = hard_quantization(raw_log_scaling[geom_cache.l1_idx], s_st1, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
    sb1, st_s1 = _enc_stream(sym_s1, s_m1, s_s1, s_st1)
    q_r1 = q_dr1 = sym_r1 = rb1 = st_r1 = None
    if has_rot:
        assert raw_rotation is not None
        if local_rot:
            assert lrot_aux1 is not None
            c1, q_loc1, coh_n1, coh_t1 = lrot_aux1
            r_m1, r_s1, rqr1, r_st1 = mod.predict_level_local_rot(
                level_tag="l1",
                ctx_feat=c1,
                coh_n=coh_n1,
                coh_t=coh_t1,
                decoded_log_s=q_s1,
                chunk_size=int(context_batch_size),
                mode="encode",
            )
            raw_dr1 = global_v_rp_to_local_d2_v_rp(raw_rotation[geom_cache.l1_idx], q_loc1)
            q_dr1, sym_r1 = hard_quantization(raw_dr1, r_st1, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
            rb1, st_r1 = _enc_stream(sym_r1, r_m1, r_s1, r_st1)
            q_r1 = local_v_rp_to_global_d2_v_rp(q_dr1, q_loc1)
        else:
            assert r_m1 is not None and r_s1 is not None and r_st1 is not None
            q_r1, sym_r1 = hard_quantization(raw_rotation[geom_cache.l1_idx], r_st1, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
            q_dr1 = q_r1
            rb1, st_r1 = _enc_stream(sym_r1, r_m1, r_s1, r_st1)
    q_f1 = sym_f1 = fb1 = st_f1 = None
    if hier_feat:
        assert raw_feature is not None and f_m1 is not None and f_s1 is not None and f_st1 is not None
        q_f1, sym_f1 = hard_quantization(raw_feature[geom_cache.l1_idx], f_st1, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
        fb1, st_f1 = _enc_stream(sym_f1, f_m1, f_s1, f_st1)

    # --- Level 2 (queries exact dequantized L0 U L1) ---
    q_s01 = torch.cat([q_s0, q_s1], dim=0)
    q_r01 = torch.cat([q_r0, q_r1], dim=0) if (has_rot and q_r0 is not None and q_r1 is not None) else None
    q_f01 = torch.cat([q_f0, q_f1], dim=0) if (hier_feat and q_f0 is not None and q_f1 is not None) else None
    s_m2, s_s2, rqs2, s_st2, r_m2, r_s2, rqr2, r_st2, f_m2, f_s2, rqf2, f_st2, lrot_aux2, diag2 = mod.predict_level_cross(
        level_idx=1,
        geom_cache=geom_cache,
        h_pos=h_pos,
        ref_log_s=q_s01,
        ref_v_rp=q_r01,
        ref_feat=q_f01,
        chunk_size=int(context_batch_size),
        mode="encode",
        return_attn_stats=True,
    )
    q_s2, sym_s2 = hard_quantization(raw_log_scaling[geom_cache.l2_idx], s_st2, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
    sb2, st_s2 = _enc_stream(sym_s2, s_m2, s_s2, s_st2)
    q_r2 = q_dr2 = sym_r2 = rb2 = st_r2 = None
    if has_rot:
        assert raw_rotation is not None
        if local_rot:
            assert lrot_aux2 is not None
            c2, q_loc2, coh_n2, coh_t2 = lrot_aux2
            r_m2, r_s2, rqr2, r_st2 = mod.predict_level_local_rot(
                level_tag="l2",
                ctx_feat=c2,
                coh_n=coh_n2,
                coh_t=coh_t2,
                decoded_log_s=q_s2,
                chunk_size=int(context_batch_size),
                mode="encode",
            )
            raw_dr2 = global_v_rp_to_local_d2_v_rp(raw_rotation[geom_cache.l2_idx], q_loc2)
            q_dr2, sym_r2 = hard_quantization(raw_dr2, r_st2, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
            rb2, st_r2 = _enc_stream(sym_r2, r_m2, r_s2, r_st2)
            q_r2 = local_v_rp_to_global_d2_v_rp(q_dr2, q_loc2)
        else:
            assert r_m2 is not None and r_s2 is not None and r_st2 is not None
            q_r2, sym_r2 = hard_quantization(raw_rotation[geom_cache.l2_idx], r_st2, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
            q_dr2 = q_r2
            rb2, st_r2 = _enc_stream(sym_r2, r_m2, r_s2, r_st2)
    q_f2 = sym_f2 = fb2 = st_f2 = None
    if hier_feat:
        assert raw_feature is not None and f_m2 is not None and f_s2 is not None and f_st2 is not None
        q_f2, sym_f2 = hard_quantization(raw_feature[geom_cache.l2_idx], f_st2, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
        fb2, st_f2 = _enc_stream(sym_f2, f_m2, f_s2, f_st2)

    scaling_bytes = pack_hier_level_streams(sb0, sb1, sb2)
    rotation_bytes = (
        pack_hier_level_streams(rb0, rb1, rb2)
        if (has_rot and rb0 is not None and rb1 is not None and rb2 is not None)
        else None
    )
    feature_bytes = (
        pack_hier_level_streams(fb0, fb1, fb2)
        if (hier_feat and fb0 is not None and fb1 is not None and fb2 is not None)
        else None
    )

    perm = torch.cat([geom_cache.l0_idx, geom_cache.l1_idx, geom_cache.l2_idx], dim=0)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(n, dtype=torch.int64, device=dev)

    def _asm(a0: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
        return torch.cat([a0, a1, a2], dim=0)[inv_perm]

    if hier_feat:
        assert f_m0 is not None and f_m1 is not None and f_m2 is not None
        assert f_s0 is not None and f_s1 is not None and f_s2 is not None
        assert rqf0 is not None and rqf1 is not None and rqf2 is not None
        assert f_st0 is not None and f_st1 is not None and f_st2 is not None
        f_mean = _asm(f_m0, f_m1, f_m2)
        f_std = _asm(f_s0, f_s1, f_s2)
        raw_q_f = _asm(rqf0, rqf1, rqf2)
        f_step = _asm(f_st0, f_st1, f_st2)
    else:
        f_mean, f_std, raw_q_f, f_step = mod.predict_feature_global(n)

    norm_stats: Dict[str, Any] = {
        "l0_ratio": float(geom_cache.l0_ratio),
        "l1_ratio": float(geom_cache.l1_ratio),
        "l2_ratio": float(geom_cache.l2_ratio),
        "l0_num_pts": int(geom_cache.l0_idx.numel()),
        "l1_num_pts": int(geom_cache.l1_idx.numel()),
        "l2_num_pts": int(geom_cache.l2_idx.numel()),
        "log_d_med": float(geom_cache.log_d_med),
        "voxel_step": float(geom_cache.voxel_step),
        "cross_k": int(mod.cross_k),
        "cross_attn_mode": str(mod.cross_attn_mode),
        "hier_feature_context": bool(hier_feat),
        "hier_detach_ref_feat": bool(mod.detach_ref_feat),
        "hier_local_rot_frame": bool(mod.enable_local_rot_frame),
        "l0_scaling_bytes": len(sb0),
        "l1_scaling_bytes": len(sb1),
        "l2_scaling_bytes": len(sb2),
    }
    if local_rot:
        norm_stats["l0_coh_n_mean"] = float(l0_coh_n_mean)
        norm_stats["l0_coh_t_mean"] = float(l0_coh_t_mean)
    if has_rot and rb0 is not None and rb1 is not None and rb2 is not None:
        norm_stats["l0_rotation_bytes"] = len(rb0)
        norm_stats["l1_rotation_bytes"] = len(rb1)
        norm_stats["l2_rotation_bytes"] = len(rb2)
    if hier_feat and fb0 is not None and fb1 is not None and fb2 is not None:
        norm_stats["l0_feature_bytes"] = len(fb0)
        norm_stats["l1_feature_bytes"] = len(fb1)
        norm_stats["l2_feature_bytes"] = len(fb2)
    for k_d, v_d in diag1.items():
        norm_stats[f"l1_{k_d}"] = float(v_d)
    for k_d, v_d in diag2.items():
        norm_stats[f"l2_{k_d}"] = float(v_d)

    ep = EntropyParameters(
        feature_mean=f_mean,
        feature_std=f_std,
        scaling_mean=_asm(s_m0, s_m1, s_m2),
        scaling_std=_asm(s_s0, s_s1, s_s2),
        feature_quant_adjustment=raw_q_f,
        scaling_quant_adjustment=_asm(rqs0, rqs1, rqs2),
        feature_step=f_step,
        scaling_step=_asm(s_st0, s_st1, s_st2),
        rotation_mean=(_asm(r_m0, r_m1, r_m2) if has_rot else None),
        rotation_std=(_asm(r_s0, r_s1, r_s2) if has_rot else None),
        rotation_quant_adjustment=(_asm(rqr0, rqr1, rqr2) if has_rot else None),
        rotation_step=(_asm(r_st0, r_st1, r_st2) if has_rot else None),
        norm_stats=norm_stats,
        mode="encode",
        scale_domain=mod.config.scale_domain,
        std_parameterization="standard_deviation",
        scale_step_mode=mod.config.scale_step_mode,
        gmm_components=int(mod.config.gmm_components),
    )

    def _merge_encode_stats(
        st_list: Sequence[AttributeCodecStats],
        framed_bytes: bytes,
        num_cols: int,
    ) -> AttributeCodecStats:
        k_mins = [s.k_min_global for s in st_list if s.k_min_global is not None]
        k_maxs = [s.k_max_global for s in st_list if s.k_max_global is not None]
        return AttributeCodecStats(
            num_rows=n,
            num_cols=int(num_cols),
            num_elements=n * int(num_cols),
            total_bytes=len(framed_bytes),
            global_header_bytes=_SMOLHL01_HEADER_STRUCT.size + sum(int(s.global_header_bytes) for s in st_list),
            block_headers_bytes=sum(int(s.block_headers_bytes) for s in st_list),
            chunk_cnt_bytes=sum(int(s.chunk_cnt_bytes) for s in st_list),
            raw_payload_bytes=sum(int(s.raw_payload_bytes) for s in st_list),
            num_blocks=sum(int(s.num_blocks) for s in st_list),
            num_cuda_chunks=sum(int(s.num_cuda_chunks) for s in st_list),
            cuda_chunk_size=int(cuda_chunk_size),
            max_cdf_bytes=int(max_cdf_bytes),
            max_span=int(MAX_SYMBOL_SPAN),
            k_min_global=(min(k_mins) if k_mins else None),
            k_max_global=(max(k_maxs) if k_maxs else None),
            max_block_span=max((int(s.max_block_span) for s in st_list), default=0),
            max_block_cdf_bytes=max((int(s.max_block_cdf_bytes) for s in st_list), default=0),
            encode_time_ms=sum(float(s.encode_time_ms) for s in st_list),
            block_specs=[b for s in st_list for b in s.block_specs],
            int_cdf_hashes=(
                [h for s in st_list for h in (s.int_cdf_hashes or [])]
                if return_int_cdf_hashes
                else None
            ),
        )

    scaling_stats = _merge_encode_stats([st_s0, st_s1, st_s2], scaling_bytes, 3)
    rotation_stats = None
    if has_rot and st_r0 is not None and st_r1 is not None and st_r2 is not None and rotation_bytes is not None:
        rotation_stats = _merge_encode_stats([st_r0, st_r1, st_r2], rotation_bytes, 3)
    feature_stats = None
    if hier_feat and st_f0 is not None and st_f1 is not None and st_f2 is not None and feature_bytes is not None:
        feature_stats = _merge_encode_stats([st_f0, st_f1, st_f2], feature_bytes, feat_dim)

    return {
        "geom_cache": geom_cache,
        "entropy_params": ep,
        "scaling_bytes": scaling_bytes,
        "scaling_symbols": _asm(sym_s0, sym_s1, sym_s2),
        "quantized_log_scaling": _asm(q_s0, q_s1, q_s2),
        "scaling_stats": scaling_stats,
        "rotation_bytes": rotation_bytes,
        "rotation_symbols": (_asm(sym_r0, sym_r1, sym_r2) if (has_rot and sym_r0 is not None and sym_r1 is not None and sym_r2 is not None) else None),
        "quantized_rotation": (_asm(q_r0, q_r1, q_r2) if (has_rot and q_r0 is not None and q_r1 is not None and q_r2 is not None) else None),
        "coded_rotation": (_asm(q_dr0, q_dr1, q_dr2) if (has_rot and q_dr0 is not None and q_dr1 is not None and q_dr2 is not None) else None),
        "rotation_stats": rotation_stats,
        "feature_bytes": feature_bytes,
        "feature_symbols": (_asm(sym_f0, sym_f1, sym_f2) if (hier_feat and sym_f0 is not None and sym_f1 is not None and sym_f2 is not None) else None),
        "quantized_feature": (_asm(q_f0, q_f1, q_f2) if (hier_feat and q_f0 is not None and q_f1 is not None and q_f2 is not None) else None),
        "feature_stats": feature_stats,
    }


@torch.no_grad()
def decode_hier_geom_streams(
    ser_ctx: SmolEntropyContextModel,
    canonical_xyz: torch.Tensor,
    scaling_bytes: Union[bytes, bytearray, memoryview],
    rotation_bytes: Optional[Union[bytes, bytearray, memoryview]] = None,
    feature_bytes: Optional[Union[bytes, bytearray, memoryview]] = None,
    aabb: Optional[Any] = None,
    morton_codes: Optional[torch.Tensor] = None,
    context_batch_size: int = DEFAULT_CONTEXT_BATCH_SIZE,
    max_cdf_bytes: int = DEFAULT_MAX_CDF_BYTES,
    return_int_cdf_hashes: bool = False,
) -> Dict[str, Any]:
    """Strictly causal L0 -> L1 -> L2 arithmetic decoding for hier_qkv_geom."""
    if not isinstance(ser_ctx.mlp_h, SmolHierQKVGeomEntropyParams):
        raise TypeError("decode_hier_geom_streams requires SmolHierQKVGeomEntropyParams.")
    mod = ser_ctx.mlp_h
    n = int(canonical_xyz.shape[0])
    dev = canonical_xyz.device
    has_rot = (rotation_bytes is not None) and (int(mod.config.rotation_dim) > 0)
    hier_feat = bool(mod.enable_feature_context)
    local_rot = bool(mod.enable_local_rot_frame) and has_rot
    feat_dim = int(mod.config.feat_dim)
    if hier_feat and feature_bytes is None:
        raise ValueError("feature_bytes must be provided when enable_feature_context=True.")

    sb0, sb1, sb2 = unpack_hier_level_streams(scaling_bytes)
    rb0 = rb1 = rb2 = None
    if has_rot:
        assert rotation_bytes is not None
        rb0, rb1, rb2 = unpack_hier_level_streams(rotation_bytes)
    fb0 = fb1 = fb2 = None
    if hier_feat:
        assert feature_bytes is not None
        fb0, fb1, fb2 = unpack_hier_level_streams(feature_bytes)

    geom_cache = ser_ctx.resolve_hier_geometry_cache(
        xyz=canonical_xyz,
        mode="decode",
        aabb=aabb,
        morton_codes=morton_codes,
    )
    h_pos = mod.encode_all_positions(geom_cache=geom_cache, chunk_size=int(context_batch_size), mode="decode")

    def _dec_stream(blob: bytes, mu: torch.Tensor, sd: torch.Tensor, st: torch.Tensor, rows: int, cols: int = 3):
        return decode_attributes(
            payload=blob,
            mean=mu,
            std=sd,
            step=st,
            expected_shape=(rows, int(cols)),
            max_cdf_bytes=int(max_cdf_bytes),
            return_int_cdf_hashes=bool(return_int_cdf_hashes),
        )

    n0 = int(geom_cache.l0_idx.numel())
    n1 = int(geom_cache.l1_idx.numel())
    n2 = int(geom_cache.l2_idx.numel())

    # --- Level 0 ---
    s_m0, s_s0, rqs0, s_st0, r_m0, r_s0, rqr0, r_st0 = mod.predict_level_l0(
        geom_cache=geom_cache, h_pos=h_pos, chunk_size=int(context_batch_size), mode="decode"
    )
    sym_s0, q_s0, st_s0 = _dec_stream(sb0, s_m0, s_s0, s_st0, n0, 3)
    sym_r0 = q_r0 = q_dr0 = st_r0 = None
    if has_rot:
        assert rb0 is not None
        if local_rot:
            pca_q_all, pca_cn_all, pca_ct_all = geom_cache.get_pca_local_frames()
            q_loc0 = pca_q_all[geom_cache.l0_idx]
            coh_n0 = pca_cn_all[geom_cache.l0_idx]
            coh_t0 = pca_ct_all[geom_cache.l0_idx]
            r_m0, r_s0, rqr0, r_st0 = mod.predict_level_local_rot(
                level_tag="l0",
                ctx_feat=h_pos[geom_cache.l0_idx],
                coh_n=coh_n0,
                coh_t=coh_t0,
                decoded_log_s=q_s0,
                chunk_size=int(context_batch_size),
                mode="decode",
            )
            sym_r0, q_dr0, st_r0 = _dec_stream(rb0, r_m0, r_s0, r_st0, n0, 3)
            q_r0 = local_v_rp_to_global_d2_v_rp(q_dr0, q_loc0)
        else:
            assert r_m0 is not None and r_s0 is not None and r_st0 is not None
            sym_r0, q_r0, st_r0 = _dec_stream(rb0, r_m0, r_s0, r_st0, n0, 3)
            q_dr0 = q_r0
    f_m0 = f_s0 = rqf0 = f_st0 = sym_f0 = q_f0 = st_f0 = None
    if hier_feat:
        assert fb0 is not None
        f_m0, f_s0, rqf0, f_st0 = mod.predict_feature_global(n0)
        sym_f0, q_f0, st_f0 = _dec_stream(fb0, f_m0, f_s0, f_st0, n0, feat_dim)

    # --- Level 1 ---
    s_m1, s_s1, rqs1, s_st1, r_m1, r_s1, rqr1, r_st1, f_m1, f_s1, rqf1, f_st1, lrot_aux1, _ = mod.predict_level_cross(
        level_idx=0,
        geom_cache=geom_cache,
        h_pos=h_pos,
        ref_log_s=q_s0,
        ref_v_rp=q_r0,
        ref_feat=q_f0,
        chunk_size=int(context_batch_size),
        mode="decode",
        return_attn_stats=False,
    )
    sym_s1, q_s1, st_s1 = _dec_stream(sb1, s_m1, s_s1, s_st1, n1, 3)
    sym_r1 = q_r1 = q_dr1 = st_r1 = None
    if has_rot:
        assert rb1 is not None
        if local_rot:
            assert lrot_aux1 is not None
            c1, q_loc1, coh_n1, coh_t1 = lrot_aux1
            r_m1, r_s1, rqr1, r_st1 = mod.predict_level_local_rot(
                level_tag="l1",
                ctx_feat=c1,
                coh_n=coh_n1,
                coh_t=coh_t1,
                decoded_log_s=q_s1,
                chunk_size=int(context_batch_size),
                mode="decode",
            )
            sym_r1, q_dr1, st_r1 = _dec_stream(rb1, r_m1, r_s1, r_st1, n1, 3)
            q_r1 = local_v_rp_to_global_d2_v_rp(q_dr1, q_loc1)
        else:
            assert r_m1 is not None and r_s1 is not None and r_st1 is not None
            sym_r1, q_r1, st_r1 = _dec_stream(rb1, r_m1, r_s1, r_st1, n1, 3)
            q_dr1 = q_r1
    sym_f1 = q_f1 = st_f1 = None
    if hier_feat:
        assert fb1 is not None and f_m1 is not None and f_s1 is not None and f_st1 is not None
        sym_f1, q_f1, st_f1 = _dec_stream(fb1, f_m1, f_s1, f_st1, n1, feat_dim)

    # --- Level 2 ---
    q_s01 = torch.cat([q_s0, q_s1], dim=0)
    q_r01 = torch.cat([q_r0, q_r1], dim=0) if (has_rot and q_r0 is not None and q_r1 is not None) else None
    q_f01 = torch.cat([q_f0, q_f1], dim=0) if (hier_feat and q_f0 is not None and q_f1 is not None) else None
    s_m2, s_s2, rqs2, s_st2, r_m2, r_s2, rqr2, r_st2, f_m2, f_s2, rqf2, f_st2, lrot_aux2, _ = mod.predict_level_cross(
        level_idx=1,
        geom_cache=geom_cache,
        h_pos=h_pos,
        ref_log_s=q_s01,
        ref_v_rp=q_r01,
        ref_feat=q_f01,
        chunk_size=int(context_batch_size),
        mode="decode",
        return_attn_stats=False,
    )
    sym_s2, q_s2, st_s2 = _dec_stream(sb2, s_m2, s_s2, s_st2, n2, 3)
    sym_r2 = q_r2 = q_dr2 = st_r2 = None
    if has_rot:
        assert rb2 is not None
        if local_rot:
            assert lrot_aux2 is not None
            c2, q_loc2, coh_n2, coh_t2 = lrot_aux2
            r_m2, r_s2, rqr2, r_st2 = mod.predict_level_local_rot(
                level_tag="l2",
                ctx_feat=c2,
                coh_n=coh_n2,
                coh_t=coh_t2,
                decoded_log_s=q_s2,
                chunk_size=int(context_batch_size),
                mode="decode",
            )
            sym_r2, q_dr2, st_r2 = _dec_stream(rb2, r_m2, r_s2, r_st2, n2, 3)
            q_r2 = local_v_rp_to_global_d2_v_rp(q_dr2, q_loc2)
        else:
            assert r_m2 is not None and r_s2 is not None and r_st2 is not None
            sym_r2, q_r2, st_r2 = _dec_stream(rb2, r_m2, r_s2, r_st2, n2, 3)
            q_dr2 = q_r2
    sym_f2 = q_f2 = st_f2 = None
    if hier_feat:
        assert fb2 is not None and f_m2 is not None and f_s2 is not None and f_st2 is not None
        sym_f2, q_f2, st_f2 = _dec_stream(fb2, f_m2, f_s2, f_st2, n2, feat_dim)

    perm = torch.cat([geom_cache.l0_idx, geom_cache.l1_idx, geom_cache.l2_idx], dim=0)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(n, dtype=torch.int64, device=dev)

    def _asm(a0: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
        return torch.cat([a0, a1, a2], dim=0)[inv_perm]

    if hier_feat:
        assert f_m0 is not None and f_m1 is not None and f_m2 is not None
        assert f_s0 is not None and f_s1 is not None and f_s2 is not None
        assert rqf0 is not None and rqf1 is not None and rqf2 is not None
        assert f_st0 is not None and f_st1 is not None and f_st2 is not None
        f_mean = _asm(f_m0, f_m1, f_m2)
        f_std = _asm(f_s0, f_s1, f_s2)
        raw_q_f = _asm(rqf0, rqf1, rqf2)
        f_step = _asm(f_st0, f_st1, f_st2)
    else:
        f_mean, f_std, raw_q_f, f_step = mod.predict_feature_global(n)

    ep = EntropyParameters(
        feature_mean=f_mean,
        feature_std=f_std,
        scaling_mean=_asm(s_m0, s_m1, s_m2),
        scaling_std=_asm(s_s0, s_s1, s_s2),
        feature_quant_adjustment=raw_q_f,
        scaling_quant_adjustment=_asm(rqs0, rqs1, rqs2),
        feature_step=f_step,
        scaling_step=_asm(s_st0, s_st1, s_st2),
        rotation_mean=(_asm(r_m0, r_m1, r_m2) if has_rot else None),
        rotation_std=(_asm(r_s0, r_s1, r_s2) if has_rot else None),
        rotation_quant_adjustment=(_asm(rqr0, rqr1, rqr2) if has_rot else None),
        rotation_step=(_asm(r_st0, r_st1, r_st2) if has_rot else None),
        mode="decode",
        scale_domain=mod.config.scale_domain,
        std_parameterization="standard_deviation",
        scale_step_mode=mod.config.scale_step_mode,
        gmm_components=int(mod.config.gmm_components),
    )

    def _merge_decode_stats(
        st0: AttributeDecodeStats,
        st1: AttributeDecodeStats,
        st2: AttributeDecodeStats,
        raw_blob: Union[bytes, bytearray, memoryview],
        num_cols: int,
    ) -> AttributeDecodeStats:
        b_raw = bytes(raw_blob)
        return AttributeDecodeStats(
            num_rows=n,
            num_cols=int(num_cols),
            num_elements=n * int(num_cols),
            total_bytes=len(b_raw),
            num_blocks=int(st0.num_blocks + st1.num_blocks + st2.num_blocks),
            num_cuda_chunks=int(st0.num_cuda_chunks + st1.num_cuda_chunks + st2.num_cuda_chunks),
            cuda_chunk_size=int(st0.cuda_chunk_size),
            decode_time_ms=float(st0.decode_time_ms + st1.decode_time_ms + st2.decode_time_ms),
            crc32_hex=f"0x{zlib.crc32(b_raw) & 0xFFFFFFFF:08x}",
            int_cdf_hashes=(
                (st0.int_cdf_hashes or []) + (st1.int_cdf_hashes or []) + (st2.int_cdf_hashes or [])
                if return_int_cdf_hashes
                else None
            ),
        )

    scaling_decode_stats = _merge_decode_stats(st_s0, st_s1, st_s2, scaling_bytes, 3)
    rotation_decode_stats = None
    if has_rot and st_r0 is not None and st_r1 is not None and st_r2 is not None and rotation_bytes is not None:
        rotation_decode_stats = _merge_decode_stats(st_r0, st_r1, st_r2, rotation_bytes, 3)
    feature_decode_stats = None
    if hier_feat and st_f0 is not None and st_f1 is not None and st_f2 is not None and feature_bytes is not None:
        feature_decode_stats = _merge_decode_stats(st_f0, st_f1, st_f2, feature_bytes, feat_dim)

    return {
        "geom_cache": geom_cache,
        "entropy_params": ep,
        "scaling_symbols": _asm(sym_s0, sym_s1, sym_s2),
        "quantized_log_scaling": _asm(q_s0, q_s1, q_s2),
        "scaling_decode_stats": scaling_decode_stats,
        "rotation_symbols": (_asm(sym_r0, sym_r1, sym_r2) if (has_rot and sym_r0 is not None and sym_r1 is not None and sym_r2 is not None) else None),
        "quantized_rotation": (_asm(q_r0, q_r1, q_r2) if (has_rot and q_r0 is not None and q_r1 is not None and q_r2 is not None) else None),
        "coded_rotation": (_asm(q_dr0, q_dr1, q_dr2) if (has_rot and q_dr0 is not None and q_dr1 is not None and q_dr2 is not None) else None),
        "rotation_decode_stats": rotation_decode_stats,
        "feature_symbols": (_asm(sym_f0, sym_f1, sym_f2) if (hier_feat and sym_f0 is not None and sym_f1 is not None and sym_f2 is not None) else None),
        "quantized_feature": (_asm(q_f0, q_f1, q_f2) if (hier_feat and q_f0 is not None and q_f1 is not None and q_f2 is not None) else None),
        "feature_decode_stats": feature_decode_stats,
    }


@torch.no_grad()
def encode_model_attributes_bundle(
    canonical_xyz: torch.Tensor,
    canonical_feature: torch.Tensor,
    canonical_log_scaling: torch.Tensor,
    entropy_context: SmolEntropyContextModel,
    order_mode: str = "morton_ascending",
    mlp_dtype: str = "float32",
    context_batch_size: int = DEFAULT_CONTEXT_BATCH_SIZE,
    cuda_chunk_size: int = DEFAULT_CUDA_CHUNK_SIZE,
    max_cdf_bytes: int = DEFAULT_MAX_CDF_BYTES,
    p_min: float = 1e-6,
    return_int_cdf_hashes: bool = False,
    scale_param_mode: str = DEFAULT_SCALE_PARAM_MODE,
) -> Dict[str, Any]:
    """Serialize Hash + MLP_h first, then predict CDFs from restored weights and encode attributes.

    Guarantees zero mismatch between encoder and decoder CDFs even when `mlp_dtype='float16'`.
    """
    t0 = time.perf_counter()
    resolved_scale_mode = validate_scale_param_mode(scale_param_mode)
    # 1. Serialize hash-free global entropy parameters (hash_bytes is strictly empty)
    hash_bytes = b""
    mlp_h_bytes = serialize_mlp_h_weights(entropy_context.mlp_h, mlp_dtype=mlp_dtype)

    # 2. Reload EXACT serialized representations before predicting encoding CDFs
    ser_ctx, ser_meta = _build_entropy_context_from_serialized(
        hash_bytes=hash_bytes,
        mlp_h_bytes=mlp_h_bytes,
        context_config=entropy_context.config,
        device=canonical_xyz.device,
    )

    # 3. Deterministic inference with TF32=False, autocast=False, fixed chunk_size
    ep: EntropyParameters = ser_ctx.predict_entropy_parameters(
        xyz=canonical_xyz,
        mode="encode",
        detach_coords=True,
        chunk_size=int(context_batch_size),
    )

    # 4. Hard quantization -> int32 symbols
    quantized_log_scaling, scaling_symbols = hard_quantization(
        raw=canonical_log_scaling,
        step=ep.scaling_step,
        max_abs_symbol=MAX_ABS_SYMBOL,
        check_bounds=True,
    )
    quantized_feature, feature_symbols = hard_quantization(
        raw=canonical_feature,
        step=ep.feature_step,
        max_abs_symbol=MAX_ABS_SYMBOL,
        check_bounds=True,
    )
    effective_scaling = activate_quantized_scaling_controller(
        quantized_log_scaling,
        check_finite=True,
        scale_param_mode=resolved_scale_mode,
        clamp_deltas_nonneg=True,
    )

    # 5. Exact non-overlapping Gaussian NLL rate estimate on hard-quantized symbols
    nll = compute_gaussian_nll_rate_loss(
        feature_values=quantized_feature,
        scaling_values=quantized_log_scaling,
        entropy_params=ep,
        p_min=float(p_min),
        include_eq7_diagnostic=True,
        compute_stats=True,
    )
    num_pts = int(canonical_xyz.shape[0])
    feature_nll_total_bits = float(nll["bits_f"].sum().item()) if num_pts > 0 else 0.0
    scaling_nll_total_bits = float(nll["bits_s"].sum().item()) if num_pts > 0 else 0.0

    # 6. Arithmetic encode feature_symbols & scaling_symbols independently
    feature_bytes, feature_stats = encode_attributes(
        symbols=feature_symbols,
        mean=ep.feature_mean,
        std=ep.feature_std,
        step=ep.feature_step,
        max_cdf_bytes=int(max_cdf_bytes),
        max_span=MAX_SYMBOL_SPAN,
        cuda_chunk_size=int(cuda_chunk_size),
        return_int_cdf_hashes=return_int_cdf_hashes,
        mean2=ep.feature_mean2,
        std2=ep.feature_std2,
        weight1=ep.feature_weight1,
    )
    scaling_bytes, scaling_stats = encode_attributes(
        symbols=scaling_symbols,
        mean=ep.scaling_mean,
        std=ep.scaling_std,
        step=ep.scaling_step,
        max_cdf_bytes=int(max_cdf_bytes),
        max_span=MAX_SYMBOL_SPAN,
        cuda_chunk_size=int(cuda_chunk_size),
        return_int_cdf_hashes=return_int_cdf_hashes,
        mean2=ep.scaling_mean2,
        std2=ep.scaling_std2,
        weight1=ep.scaling_weight1,
    )

    codec_meta = {
        "format_name": "smol_attribute_codec_meta",
        "format_version": 1,
        "num_gaussians": num_pts,
        "feat_dim": int(canonical_feature.shape[1]),
        "scaling_dim": 3,
        "scale_domain": "log",
        "order_mode": str(order_mode),
        "mlp_dtype": str(mlp_dtype),
        "context_batch_size": int(context_batch_size),
        "cuda_chunk_size": int(cuda_chunk_size),
        "max_cdf_bytes": int(max_cdf_bytes),
        "p_min": float(p_min),
        "context_config": ser_ctx.config.to_dict(),
        "hash_bytes_len": len(hash_bytes),
        "mlp_h_bytes_len": len(mlp_h_bytes),
        "features_bytes_len": len(feature_bytes),
        "scales_bytes_len": len(scaling_bytes),
    }
    if resolved_scale_mode != DEFAULT_SCALE_PARAM_MODE:
        codec_meta["scale_param_mode"] = resolved_scale_mode
    meta_bytes = (json.dumps(codec_meta, indent=2, sort_keys=True) + "\n").encode("utf-8")

    total_time_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "hash_bytes": hash_bytes,
        "mlp_h_bytes": mlp_h_bytes,
        "feature_bytes": feature_bytes,
        "scaling_bytes": scaling_bytes,
        "meta_bytes": meta_bytes,
        "codec_meta": codec_meta,
        "feature_symbols": feature_symbols,
        "scaling_symbols": scaling_symbols,
        "quantized_feature": quantized_feature,
        "quantized_log_scaling": quantized_log_scaling,
        "effective_scaling_controller": effective_scaling,
        "entropy_params": ep,
        "nll_summary": {
            "rate_loss_bits_per_splat": float(nll["rate_loss"].item()),
            "rate_f_bits_per_splat": float(nll["rate_f"].item()),
            "rate_s_bits_per_splat": float(nll["rate_s"].item()),
            "feature_nll_estimated_bits": feature_nll_total_bits,
            "scaling_nll_estimated_bits": scaling_nll_total_bits,
            "total_nll_estimated_bits": feature_nll_total_bits + scaling_nll_total_bits,
            "lower_bound_stats": nll["lower_bound_stats"],
            "eq7_diagnostic": nll["eq7_diagnostic"],
        },
        "feature_stats": feature_stats,
        "scaling_stats": scaling_stats,
        "serialize_meta": ser_meta,
        "total_encode_time_ms": float(total_time_ms),
    }


@torch.no_grad()
def decode_model_attributes_bundle(
    canonical_xyz: torch.Tensor,
    hash_bytes: Union[bytes, bytearray, memoryview],
    mlp_h_bytes: Union[bytes, bytearray, memoryview],
    feature_bytes: Union[bytes, bytearray, memoryview],
    scaling_bytes: Union[bytes, bytearray, memoryview],
    codec_meta: Union[Dict[str, Any], bytes, bytearray, str],
    device: Union[str, torch.device] = "cuda",
    return_int_cdf_hashes: bool = False,
) -> Dict[str, Any]:
    """Decode attributes independently from serialized coordinate, Hash, MLP_h, and .smolac streams."""
    t0 = time.perf_counter()
    if isinstance(codec_meta, (bytes, bytearray)):
        meta = json.loads(bytes(codec_meta).decode("utf-8"))
    elif isinstance(codec_meta, str):
        meta = json.loads(codec_meta)
    elif isinstance(codec_meta, dict):
        meta = dict(codec_meta)
    else:
        raise TypeError(f"Unsupported codec_meta type: {type(codec_meta).__name__}.")

    if meta.get("format_name") != "smol_attribute_codec_meta" or meta.get("format_version") != 1:
        raise ValueError(f"Invalid codec_meta header: {meta.get('format_name')!r}.")
    if meta.get("scale_domain") != "log":
        raise ValueError(f"Expected scale_domain='log', got {meta.get('scale_domain')!r}.")

    num_pts = int(meta["num_gaussians"])
    feat_dim = int(meta["feat_dim"])
    scaling_dim = int(meta.get("scaling_dim", 3))
    context_batch_size = int(meta["context_batch_size"])
    max_cdf_bytes = int(meta["max_cdf_bytes"])

    if canonical_xyz.ndim != 2 or tuple(canonical_xyz.shape) != (num_pts, 3):
        raise ValueError(
            f"canonical_xyz must have shape ({num_pts}, 3), got {tuple(canonical_xyz.shape)}."
        )

    target_dev = torch.device(device)
    xyz_dev = canonical_xyz.to(device=target_dev, dtype=torch.float32).contiguous()
    ctx_cfg = SmolEntropyContextConfig.from_dict(meta["context_config"])

    # 1. Restore Binary Hash Grid (writes {-1, +1} weights & hash_bound in place) & MLP_h
    ser_ctx, ser_meta = _build_entropy_context_from_serialized(
        hash_bytes=bytes(hash_bytes),
        mlp_h_bytes=bytes(mlp_h_bytes),
        context_config=ctx_cfg,
        device=target_dev,
    )

    # 2. Deterministic context prediction using the exact same mode/batch size/dtype settings
    decoded_scale_mode = validate_scale_param_mode(
        meta.get("scale_param_mode", DEFAULT_SCALE_PARAM_MODE)
    )
    ep: EntropyParameters = ser_ctx.predict_entropy_parameters(
        xyz=xyz_dev,
        mode="decode",
        detach_coords=True,
        chunk_size=context_batch_size,
    )

    # 3. Decode scaling stream and feature stream
    scaling_symbols, quantized_log_scaling, scaling_decode_stats = decode_attributes(
        payload=scaling_bytes,
        mean=ep.scaling_mean,
        std=ep.scaling_std,
        step=ep.scaling_step,
        expected_shape=(num_pts, scaling_dim),
        max_cdf_bytes=max_cdf_bytes,
        return_int_cdf_hashes=return_int_cdf_hashes,
        mean2=ep.scaling_mean2,
        std2=ep.scaling_std2,
        weight1=ep.scaling_weight1,
    )
    feature_symbols, quantized_feature, feature_decode_stats = decode_attributes(
        payload=feature_bytes,
        mean=ep.feature_mean,
        std=ep.feature_std,
        step=ep.feature_step,
        expected_shape=(num_pts, feat_dim),
        max_cdf_bytes=max_cdf_bytes,
        return_int_cdf_hashes=return_int_cdf_hashes,
        mean2=ep.feature_mean2,
        std2=ep.feature_std2,
        weight1=ep.feature_weight1,
    )

    # 4. Single exp() activation to recover physical-space scaling_controller
    effective_scaling = activate_quantized_scaling_controller(
        quantized_log_scaling,
        check_finite=True,
        scale_param_mode=decoded_scale_mode,
        clamp_deltas_nonneg=True,
    )
    total_time_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "xyz": xyz_dev,
        "feature_symbols": feature_symbols,
        "scaling_symbols": scaling_symbols,
        "quantized_feature": quantized_feature,
        "quantized_log_scaling": quantized_log_scaling,
        "effective_scaling_controller": effective_scaling,
        "entropy_params": ep,
        "entropy_context": ser_ctx,
        "feature_decode_stats": feature_decode_stats,
        "scaling_decode_stats": scaling_decode_stats,
        "serialize_meta": ser_meta,
        "total_decode_time_ms": float(total_time_ms),
    }


def save_attribute_bundle_dir(
    out_dir: str,
    bundle: Dict[str, Any],
    geometry_bytes: Optional[bytes] = None,
) -> Dict[str, str]:
    """Persist serialized bundle components into a standalone directory on disk."""
    os.makedirs(out_dir, exist_ok=True)
    paths: Dict[str, str] = {}
    entries = {
        "hash": ("hash.smolhash", bundle["hash_bytes"]),
        "mlp_h": ("mlp_h.pt", bundle["mlp_h_bytes"]),
        "features": ("features.smolac", bundle["feature_bytes"]),
        "scales": ("scales.smolac", bundle["scaling_bytes"]),
        "meta": ("codec_meta.json", bundle["meta_bytes"]),
    }
    if geometry_bytes is not None:
        entries["geometry"] = ("geometry.smolgeo", geometry_bytes)
    for key, (fname, data) in entries.items():
        fpath = os.path.join(out_dir, fname)
        with open(fpath, "wb") as handle:
            handle.write(data)
        paths[key] = fpath
    return paths


def decode_attribute_bundle_dir(
    bundle_dir: str,
    device: Union[str, torch.device] = "cuda",
    canonical_xyz: Optional[torch.Tensor] = None,
    return_int_cdf_hashes: bool = False,
) -> Dict[str, Any]:
    """Decode attributes cleanly in an isolated directory containing only serialized artifacts."""
    def _read_bytes(name: str) -> bytes:
        with open(os.path.join(bundle_dir, name), "rb") as handle:
            return handle.read()

    if canonical_xyz is None:
        geo_path = os.path.join(bundle_dir, "geometry.smolgeo")
        if os.path.isfile(geo_path):
            geo_res = decode_geometry_bytes(_read_bytes("geometry.smolgeo"), device=device)
            xyz_input = geo_res.quantized_xyz
        else:
            xyz_path = os.path.join(bundle_dir, "canonical_xyz.pt")
            if not os.path.isfile(xyz_path):
                raise FileNotFoundError(
                    f"Neither geometry.smolgeo nor canonical_xyz.pt found in {bundle_dir}."
                )
            xyz_input = torch.load(xyz_path, map_location="cpu").to(device=device)
    else:
        xyz_input = canonical_xyz.to(device=device)

    return decode_model_attributes_bundle(
        canonical_xyz=xyz_input,
        hash_bytes=_read_bytes("hash.smolhash"),
        mlp_h_bytes=_read_bytes("mlp_h.pt"),
        feature_bytes=_read_bytes("features.smolac"),
        scaling_bytes=_read_bytes("scales.smolac"),
        codec_meta=_read_bytes("codec_meta.json"),
        device=device,
        return_int_cdf_hashes=return_int_cdf_hashes,
    )


def _cli_main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Standalone independent-process Smol-GS attribute decoder."
    )
    parser.add_argument("--bundle-dir", required=True, help="Directory with serialized codec files.")
    parser.add_argument("--out-pt", required=True, help="Output .pt file for decoded tensors/stats.")
    parser.add_argument("--device", default="cuda", help="Target compute device (default: cuda).")
    parser.add_argument(
        "--return-int-cdf-hashes",
        action="store_true",
        help="Compute SHA-256 hashes of per-block 16-bit integer CDFs.",
    )
    args = parser.parse_args(argv)

    decoded = decode_attribute_bundle_dir(
        bundle_dir=args.bundle_dir,
        device=args.device,
        return_int_cdf_hashes=bool(args.return_int_cdf_hashes),
    )
    out_payload = {
        "xyz": decoded["xyz"].detach().cpu(),
        "feature_symbols": decoded["feature_symbols"].detach().cpu(),
        "scaling_symbols": decoded["scaling_symbols"].detach().cpu(),
        "quantized_feature": decoded["quantized_feature"].detach().cpu(),
        "quantized_log_scaling": decoded["quantized_log_scaling"].detach().cpu(),
        "effective_scaling_controller": decoded["effective_scaling_controller"].detach().cpu(),
        "feature_decode_stats": decoded["feature_decode_stats"].to_dict(),
        "scaling_decode_stats": decoded["scaling_decode_stats"].to_dict(),
        "total_decode_time_ms": float(decoded["total_decode_time_ms"]),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)
    torch.save(out_payload, args.out_pt)
    print(
        json.dumps(
            {
                "num_gaussians": int(decoded["xyz"].shape[0]),
                "feat_dim": int(decoded["quantized_feature"].shape[1]),
                "feature_decode_time_ms": float(decoded["feature_decode_stats"].decode_time_ms),
                "scaling_decode_time_ms": float(decoded["scaling_decode_stats"].decode_time_ms),
                "total_decode_time_ms": float(decoded["total_decode_time_ms"]),
            }
        )
    )


if __name__ == "__main__":
    _cli_main()
