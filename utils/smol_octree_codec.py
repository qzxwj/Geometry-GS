from __future__ import annotations

import heapq
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from utils.smol_dedup import SmolGeometrySnapshot
from utils.smol_geometry import (
    DEFAULT_OCTREE_DEPTH,
    SmolAABB,
    _validate_depth,
    dequantize_xyz,
    morton_decode,
    morton_to_binary,
    quantize_xyz,
)

SMOLGEO_MAGIC = b"SMOLGEO1"
SMOLGEO_VERSION = 1
SMOLGEO_CHILD_ORDER_4X2YZ = 0
SMOLGEO_HEADER_STRUCT = struct.Struct("<8sHHBB2s3f3fQQQQIH")
SMOLGEO_HEADER_SIZE = SMOLGEO_HEADER_STRUCT.size  # 78 bytes
SMOLGEO_SYMBOL_STRUCT = struct.Struct("<BB")

DEFAULT_MAX_LEAVES = 50_000_000
DEFAULT_MAX_OCC_BYTES = 200_000_000
MAX_HUFFMAN_CODE_LEN = 63
LUT_BITS = 10
LUT_SIZE = 1 << LUT_BITS
LUT_MASK = LUT_SIZE - 1

# Precomputed child occupancy tables for uint8 values 0..255 (bit c = child_id c)
_BYTE_VALUES = np.arange(256, dtype=np.uint8)[:, None]
_BIT_POSITIONS = np.arange(8, dtype=np.uint8)[None, :]
_OCC_CHILDREN_MASK = ((_BYTE_VALUES >> _BIT_POSITIONS) & 1).astype(bool)  # [256, 8]
_OCC_POPCOUNT = _OCC_CHILDREN_MASK.sum(axis=1).astype(np.int64)  # [256]


@dataclass(frozen=True)
class OccupancyOctree:
    """Sparse BFS occupancy representation of unique sorted Morton leaves."""

    depth: int
    num_leaves: int
    level_node_counts: Tuple[int, ...]
    bfs_bytes: bytes

    @property
    def num_internal_nodes(self) -> int:
        return len(self.bfs_bytes)

    def to_numpy(self) -> np.ndarray:
        return np.frombuffer(self.bfs_bytes, dtype=np.uint8).copy()

    def to_tensor(self, device: Optional[Union[str, torch.device]] = None) -> torch.Tensor:
        arr = np.frombuffer(self.bfs_bytes, dtype=np.uint8).copy()
        tensor = torch.from_numpy(arr)
        if device is not None:
            tensor = tensor.to(device=device)
        return tensor


@dataclass(frozen=True)
class HuffmanCodebook:
    """Deterministic Canonical Huffman codebook over uint8 symbols 0..255."""

    symbols: Tuple[int, ...]
    code_lengths: Tuple[int, ...]
    codes: Tuple[int, ...]
    max_code_len: int
    min_code_len: int
    sym_to_len_code: Dict[int, Tuple[int, int]]
    first_code: Tuple[int, ...]
    count_at_len: Tuple[int, ...]
    sym_start: Tuple[int, ...]
    lut_sym: Tuple[int, ...]
    lut_len: Tuple[int, ...]

    @property
    def num_symbols(self) -> int:
        return len(self.symbols)

    def serialize_table(self) -> bytes:
        buf = bytearray(len(self.symbols) * 2)
        for idx, (sym, ln) in enumerate(zip(self.symbols, self.code_lengths)):
            SMOLGEO_SYMBOL_STRUCT.pack_into(buf, idx * 2, sym, ln)
        return bytes(buf)

    @classmethod
    def from_table_bytes(cls, raw: Union[bytes, bytearray, memoryview], num_symbols: int) -> "HuffmanCodebook":
        if len(raw) != num_symbols * 2:
            raise ValueError(f"Expected {num_symbols * 2} codebook bytes, got {len(raw)}")
        pairs: List[Tuple[int, int]] = []
        for idx in range(num_symbols):
            sym, ln = SMOLGEO_SYMBOL_STRUCT.unpack_from(raw, idx * 2)
            pairs.append((sym, ln))
        return canonical_codebook_from_lengths(pairs)


@dataclass(frozen=True)
class HuffmanEncodedData:
    """Bit-packed Canonical Huffman payload with explicit valid bit length."""

    codebook: HuffmanCodebook
    payload: bytes
    num_raw_bytes: int
    num_valid_bits: int

    @property
    def payload_bytes(self) -> int:
        return len(self.payload)

    @property
    def codebook_bytes(self) -> int:
        return self.codebook.num_symbols * 2


@dataclass(frozen=True)
class GeometryBitrateStats:
    """Comprehensive geometry bitrate and compression accounting."""

    num_splats: int
    octree_depth: int
    raw_float32_xyz_bytes: int
    theoretical_3r_quant_bytes: int
    int64_morton_tensor_bytes: int
    raw_bfs_occupancy_bytes: int
    huffman_payload_bytes: int
    huffman_codebook_bytes: int
    header_and_aabb_bytes: int
    total_compressed_bytes: int

    @property
    def raw_float32_bits_per_splat(self) -> float:
        return (self.raw_float32_xyz_bytes * 8.0) / max(1, self.num_splats)

    @property
    def raw_bfs_bits_per_splat(self) -> float:
        return (self.raw_bfs_occupancy_bytes * 8.0) / max(1, self.num_splats)

    @property
    def payload_bits_per_splat(self) -> float:
        return (self.huffman_payload_bytes * 8.0) / max(1, self.num_splats)

    @property
    def total_bits_per_splat(self) -> float:
        return (self.total_compressed_bytes * 8.0) / max(1, self.num_splats)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_splats": self.num_splats,
            "octree_depth": self.octree_depth,
            "raw_float32_xyz_bytes": self.raw_float32_xyz_bytes,
            "theoretical_3r_quant_bytes": self.theoretical_3r_quant_bytes,
            "int64_morton_tensor_bytes": self.int64_morton_tensor_bytes,
            "raw_bfs_occupancy_bytes": self.raw_bfs_occupancy_bytes,
            "huffman_payload_bytes": self.huffman_payload_bytes,
            "huffman_codebook_bytes": self.huffman_codebook_bytes,
            "header_and_aabb_bytes": self.header_and_aabb_bytes,
            "total_compressed_bytes": self.total_compressed_bytes,
            "raw_float32_bits_per_splat": self.raw_float32_bits_per_splat,
            "raw_bfs_bits_per_splat": self.raw_bfs_bits_per_splat,
            "payload_bits_per_splat": self.payload_bits_per_splat,
            "total_bits_per_splat": self.total_bits_per_splat,
        }


@dataclass(frozen=True)
class EncodedGeometryResult:
    """In-memory encoded geometry bitstream and intermediate diagnostics."""

    aabb: SmolAABB
    depth: int
    morton_codes: torch.Tensor
    octree: OccupancyOctree
    huffman: HuffmanEncodedData
    bitstream: bytes
    stats: GeometryBitrateStats


@dataclass(frozen=True)
class DecodedGeometryResult:
    """Independently decoded geometry state from serialized bitstream/file."""

    aabb: SmolAABB
    depth: int
    num_splats: int
    level_node_counts: Tuple[int, ...]
    bfs_bytes: bytes
    morton_codes: torch.Tensor
    voxel_indices: torch.Tensor
    quantized_xyz: torch.Tensor
    octree_code: torch.Tensor
    huffman_num_symbols: int
    num_valid_bits: int


def _validate_sorted_unique_morton(morton_codes: torch.Tensor, depth: int) -> torch.Tensor:
    if not isinstance(morton_codes, torch.Tensor):
        raise TypeError(f"morton_codes must be torch.Tensor, got {type(morton_codes)}")
    if morton_codes.ndim != 1:
        raise ValueError(f"morton_codes must be 1D [N], got shape {tuple(morton_codes.shape)}")
    if morton_codes.dtype not in (torch.int64, torch.int32):
        raise TypeError(f"morton_codes must have integer dtype int64/int32, got {morton_codes.dtype}")
    if morton_codes.numel() == 0:
        raise ValueError("Cannot build occupancy octree from empty morton_codes")

    codes = morton_codes.to(torch.int64)
    max_code = (1 << (3 * depth)) - 1
    min_val = int(codes.min().item())
    max_val = int(codes.max().item())
    if min_val < 0 or max_val > max_code:
        raise ValueError(
            f"morton_codes values out of valid range [0, {max_code}] for depth={depth}: "
            f"[{min_val}, {max_val}]"
        )
    if codes.numel() > 1:
        if not bool((codes[1:] > codes[:-1]).all().item()):
            raise ValueError(
                "morton_codes must be strictly increasing (sorted and duplicate-free) "
                "before building occupancy octree"
            )
    return codes


def build_occupancy_octree(
    morton_codes: torch.Tensor,
    depth: int = DEFAULT_OCTREE_DEPTH,
    validate_inputs: bool = True,
    max_leaves: int = DEFAULT_MAX_LEAVES,
) -> OccupancyOctree:
    """
    Construct a sparse BFS Occupancy Octree from strictly increasing Morton codes.

    Bit convention:
        child_id = 4*x_bit + 2*y_bit + z_bit in [0..7]
        occupancy_byte = bitwise_or(1 << child_id) across non-empty children of a node.
    """
    depth = _validate_depth(depth)
    if validate_inputs:
        codes = _validate_sorted_unique_morton(morton_codes, depth)
    else:
        if not isinstance(morton_codes, torch.Tensor) or morton_codes.ndim != 1:
            raise ValueError("morton_codes must be a 1D torch.Tensor")
        codes = morton_codes.to(torch.int64)

    num_leaves = int(codes.numel())
    if num_leaves <= 0:
        raise ValueError("Cannot build occupancy octree from empty morton_codes")
    if num_leaves > max_leaves:
        raise ValueError(f"num_leaves={num_leaves} exceeds safety limit max_leaves={max_leaves}")

    device = codes.device
    bit_weights = (1 << torch.arange(8, device=device, dtype=torch.uint8)).view(1, 8)
    prefixes = codes
    level_bytes_bottom_up: List[torch.Tensor] = []
    level_counts_bottom_up: List[int] = []

    # Build sparse levels bottom-up from r=depth down to r=1 (parent depths depth-1 .. 0).
    for _ in range(depth):
        parents = prefixes >> 3
        child_ids = prefixes & 7
        unique_parents, inverse_idx = torch.unique_consecutive(parents, return_inverse=True)
        num_parents = int(unique_parents.numel())

        # Boolean assignment acts as an idempotent bitwise OR across children 0..7.
        has_child = torch.zeros((num_parents, 8), dtype=torch.bool, device=device)
        has_child[inverse_idx, child_ids] = True
        occ = (has_child.to(torch.uint8) * bit_weights).sum(dim=1, dtype=torch.uint8)

        level_bytes_bottom_up.append(occ)
        level_counts_bottom_up.append(num_parents)
        prefixes = unique_parents

    if int(prefixes.numel()) != 1 or int(prefixes[0].item()) != 0:
        raise RuntimeError(
            f"Internal octree invariant failed: expected single root prefix [0], got {prefixes.tolist()}"
        )

    level_bytes_top_down = list(reversed(level_bytes_bottom_up))
    level_counts_top_down = tuple(reversed(level_counts_bottom_up))
    bfs_tensor = torch.cat(level_bytes_top_down, dim=0).cpu().to(torch.uint8).contiguous()
    bfs_bytes = bfs_tensor.numpy().tobytes()

    return OccupancyOctree(
        depth=depth,
        num_leaves=num_leaves,
        level_node_counts=level_counts_top_down,
        bfs_bytes=bfs_bytes,
    )


def decode_occupancy_octree(
    bfs_bytes: Union[bytes, bytearray, memoryview, np.ndarray, torch.Tensor],
    depth: int = DEFAULT_OCTREE_DEPTH,
    expected_num_leaves: Optional[int] = None,
    max_leaves: int = DEFAULT_MAX_LEAVES,
    max_occ_bytes: int = DEFAULT_MAX_OCC_BYTES,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
    """
    Decode BFS occupancy byte stream independently back to Morton codes and voxel indices.

    Returns:
        morton_codes: int64 tensor [N] in canonical strictly increasing Morton order
        voxel_indices: int64 tensor [N, 3]
        level_node_counts: tuple[int, ...] of length depth
    """
    depth = _validate_depth(depth)
    if isinstance(bfs_bytes, torch.Tensor):
        if bfs_bytes.ndim != 1 or bfs_bytes.dtype != torch.uint8:
            raise ValueError("Tensor bfs_bytes must be 1D uint8")
        occ_arr = bfs_bytes.detach().cpu().numpy()
    elif isinstance(bfs_bytes, np.ndarray):
        if bfs_bytes.ndim != 1 or bfs_bytes.dtype != np.uint8:
            raise ValueError("NumPy bfs_bytes must be 1D uint8")
        occ_arr = np.ascontiguousarray(bfs_bytes)
    elif isinstance(bfs_bytes, (bytes, bytearray, memoryview)):
        occ_arr = np.frombuffer(bfs_bytes, dtype=np.uint8)
    else:
        raise TypeError(f"Unsupported bfs_bytes type: {type(bfs_bytes)}")

    total_bytes = int(occ_arr.shape[0])
    if total_bytes == 0:
        raise ValueError("Empty BFS occupancy byte stream")
    if total_bytes > max_occ_bytes:
        raise ValueError(f"Occupancy stream length {total_bytes} exceeds max_occ_bytes={max_occ_bytes}")

    prefixes = np.array([0], dtype=np.int64)
    cursor = 0
    level_counts: List[int] = []

    for level in range(depth):
        num_nodes = int(prefixes.shape[0])
        if num_nodes > max_leaves:
            raise ValueError(
                f"Decoded node count {num_nodes} at level {level} exceeds max_leaves={max_leaves}"
            )
        if cursor + num_nodes > total_bytes:
            raise ValueError(
                f"Truncated occupancy stream at level {level}/{depth}: "
                f"needed {num_nodes} bytes at offset {cursor}, total={total_bytes}"
            )

        level_bytes = occ_arr[cursor : cursor + num_nodes]
        if bool(np.any(level_bytes == 0)):
            bad_idx = int(np.argmax(level_bytes == 0))
            raise ValueError(
                f"Invalid zero occupancy byte at level {level}, node offset {bad_idx} "
                "(non-empty nodes must have at least one child)"
            )

        cursor += num_nodes
        level_counts.append(num_nodes)

        next_count = int(_OCC_POPCOUNT[level_bytes].sum())
        if next_count > max_leaves:
            raise ValueError(
                f"Expanded child count {next_count} at level {level + 1} exceeds max_leaves={max_leaves}"
            )

        children_mask = _OCC_CHILDREN_MASK[level_bytes]  # [num_nodes, 8]
        parent_idx, child_id = np.nonzero(children_mask)
        prefixes = (prefixes[parent_idx] << 3) | child_id.astype(np.int64)

    if cursor != total_bytes:
        raise ValueError(
            f"Trailing bytes in occupancy stream: consumed {cursor} bytes across depth={depth}, "
            f"but stream has {total_bytes} bytes"
        )

    num_leaves = int(prefixes.shape[0])
    if expected_num_leaves is not None and num_leaves != expected_num_leaves:
        raise ValueError(
            f"Decoded leaf count {num_leaves} does not match expected_num_leaves={expected_num_leaves}"
        )

    morton_codes = torch.from_numpy(prefixes.copy()).to(torch.int64)
    if device is not None:
        morton_codes = morton_codes.to(device=device)
    voxel_indices = morton_decode(morton_codes, depth=depth, validate_inputs=False)
    return morton_codes, voxel_indices, tuple(level_counts)


def canonical_codebook_from_lengths(
    symbol_lengths: Sequence[Tuple[int, int]],
) -> HuffmanCodebook:
    """
    Build a validated Canonical HuffmanCodebook from (symbol, code_length) pairs.

    Deterministic canonical tie-breaking sorts by (code_length, symbol) ascending.
    Handles single-symbol streams (S == 1, code_length == 1, code == 0).
    """
    if len(symbol_lengths) == 0:
        raise ValueError("Cannot construct Huffman codebook with zero symbols")

    seen = set()
    cleaned: List[Tuple[int, int]] = []
    for sym, ln in symbol_lengths:
        sym_i = int(sym)
        ln_i = int(ln)
        if not (0 <= sym_i <= 255):
            raise ValueError(f"Huffman symbol {sym_i} out of uint8 range [0, 255]")
        if not (1 <= ln_i <= MAX_HUFFMAN_CODE_LEN):
            raise ValueError(
                f"Huffman code length {ln_i} out of supported range [1, {MAX_HUFFMAN_CODE_LEN}]"
            )
        if sym_i in seen:
            raise ValueError(f"Duplicate symbol {sym_i} in Huffman codebook")
        seen.add(sym_i)
        cleaned.append((sym_i, ln_i))

    # Sort canonically by (code_length, symbol)
    cleaned.sort(key=lambda item: (item[1], item[0]))
    max_len = max(ln for _, ln in cleaned)
    min_len = min(ln for _, ln in cleaned)

    # Validate Kraft inequality: sum 2^(max_len - ln) <= 2^max_len
    kraft_budget = 1 << max_len
    kraft_used = sum(1 << (max_len - ln) for _, ln in cleaned)
    if kraft_used > kraft_budget:
        raise ValueError(
            f"Invalid Huffman codebook: violates Kraft inequality ({kraft_used} > {kraft_budget})"
        )

    symbols_sorted: List[int] = []
    lengths_sorted: List[int] = []
    codes_sorted: List[int] = []
    sym_to_len_code: Dict[int, Tuple[int, int]] = {}

    first_code = [0] * (max_len + 1)
    count_at_len = [0] * (max_len + 1)
    sym_start = [0] * (max_len + 1)

    lut_sym = [0] * LUT_SIZE
    lut_len = [0] * LUT_SIZE

    code = 0
    prev_len = cleaned[0][1]
    for idx, (sym, ln) in enumerate(cleaned):
        if ln > prev_len:
            code <<= ln - prev_len
        if count_at_len[ln] == 0:
            first_code[ln] = code
            sym_start[ln] = idx
        count_at_len[ln] += 1

        symbols_sorted.append(sym)
        lengths_sorted.append(ln)
        codes_sorted.append(code)
        sym_to_len_code[sym] = (ln, code)

        if ln <= LUT_BITS:
            shift = LUT_BITS - ln
            base = code << shift
            span = 1 << shift
            for entry in range(base, base + span):
                lut_sym[entry] = sym
                lut_len[entry] = ln

        code += 1
        prev_len = ln

    return HuffmanCodebook(
        symbols=tuple(symbols_sorted),
        code_lengths=tuple(lengths_sorted),
        codes=tuple(codes_sorted),
        max_code_len=max_len,
        min_code_len=min_len,
        sym_to_len_code=sym_to_len_code,
        first_code=tuple(first_code),
        count_at_len=tuple(count_at_len),
        sym_start=tuple(sym_start),
        lut_sym=tuple(lut_sym),
        lut_len=tuple(lut_len),
    )


def build_canonical_huffman_codebook(
    data: Union[bytes, bytearray, memoryview, np.ndarray],
) -> HuffmanCodebook:
    """Construct a deterministic Canonical HuffmanCodebook from raw uint8 bytes."""
    arr = np.frombuffer(data, dtype=np.uint8) if not isinstance(data, np.ndarray) else data
    if arr.ndim != 1 or arr.dtype != np.uint8:
        raise ValueError("Huffman input must be 1D uint8 byte data")
    if arr.shape[0] == 0:
        raise ValueError("Cannot build Huffman codebook from empty data")

    counts = np.bincount(arr, minlength=256)
    active_syms = np.flatnonzero(counts > 0).tolist()
    if len(active_syms) == 1:
        return canonical_codebook_from_lengths([(int(active_syms[0]), 1)])

    # Deterministic min-heap: (freq, min_symbol_in_subtree, tie_id, left, right, leaf_symbol)
    heap: List[Tuple[int, int, int, Any, Any, Optional[int]]] = []
    next_id = 0
    for sym in active_syms:
        heapq.heappush(heap, (int(counts[sym]), int(sym), next_id, None, None, int(sym)))
        next_id += 1

    while len(heap) > 1:
        f1, ms1, _, l1, r1, s1 = heapq.heappop(heap)
        f2, ms2, _, l2, r2, s2 = heapq.heappop(heap)
        merged_node = (f1, ms1, l1, r1, s1), (f2, ms2, l2, r2, s2)
        heapq.heappush(heap, (f1 + f2, min(ms1, ms2), next_id, merged_node[0], merged_node[1], None))
        next_id += 1

    root = heap[0]
    sym_lengths: List[Tuple[int, int]] = []
    # Traverse iterative stack to avoid recursion limits
    stack: List[Tuple[Any, int]] = [((root[3], root[4], root[5]), 0)]
    while stack:
        node, depth = stack.pop()
        left, right, leaf_sym = node
        if leaf_sym is not None:
            sym_lengths.append((leaf_sym, depth))
        else:
            stack.append(((left[2], left[3], left[4]), depth + 1))
            stack.append(((right[2], right[3], right[4]), depth + 1))

    return canonical_codebook_from_lengths(sym_lengths)


def huffman_encode_bytes(
    data: Union[bytes, bytearray, memoryview, np.ndarray],
    codebook: Optional[HuffmanCodebook] = None,
) -> HuffmanEncodedData:
    """
    Encode uint8 data using MSB-first Canonical Huffman bit packing.
    """
    arr = np.frombuffer(data, dtype=np.uint8) if not isinstance(data, np.ndarray) else np.ascontiguousarray(data)
    if arr.ndim != 1 or arr.dtype != np.uint8:
        raise ValueError("huffman_encode_bytes expects 1D uint8 data")
    num_raw = int(arr.shape[0])
    if num_raw == 0:
        raise ValueError("Cannot Huffman encode empty data")

    if codebook is None:
        codebook = build_canonical_huffman_codebook(arr)

    len_lut = [0] * 256
    code_lut = [0] * 256
    for sym, (ln, code) in codebook.sym_to_len_code.items():
        len_lut[sym] = ln
        code_lut[sym] = code

    missing = [int(s) for s in np.flatnonzero(np.bincount(arr, minlength=256) > 0) if len_lut[int(s)] == 0]
    if missing:
        raise ValueError(f"Input contains symbols missing from codebook: {missing}")

    out = bytearray()
    bit_buf = 0
    bit_cnt = 0
    total_bits = 0

    for b in arr.tolist():
        ln = len_lut[b]
        c = code_lut[b]
        bit_buf = (bit_buf << ln) | c
        bit_cnt += ln
        total_bits += ln
        while bit_cnt >= 8:
            bit_cnt -= 8
            out.append((bit_buf >> bit_cnt) & 0xFF)
            bit_buf &= (1 << bit_cnt) - 1

    if bit_cnt > 0:
        pad_bits = 8 - bit_cnt
        out.append((bit_buf << pad_bits) & 0xFF)

    return HuffmanEncodedData(
        codebook=codebook,
        payload=bytes(out),
        num_raw_bytes=num_raw,
        num_valid_bits=total_bits,
    )


def huffman_decode_bytes(
    payload: Union[bytes, bytearray, memoryview],
    codebook: HuffmanCodebook,
    num_raw_bytes: int,
    num_valid_bits: int,
) -> bytes:
    """
    Decode MSB-first Canonical Huffman bit payload back to exact raw bytes.
    """
    if num_raw_bytes < 0 or num_valid_bits < 0:
        raise ValueError("num_raw_bytes and num_valid_bits must be non-negative")
    if num_raw_bytes == 0:
        raise ValueError("Cannot decode empty Huffman stream")

    payload_bytes = bytes(payload)
    expected_payload_len = (num_valid_bits + 7) // 8
    if len(payload_bytes) != expected_payload_len:
        raise ValueError(
            f"Huffman payload length mismatch: got {len(payload_bytes)} bytes, "
            f"expected {expected_payload_len} for {num_valid_bits} valid bits"
        )

    pad_bits = (8 - (num_valid_bits % 8)) % 8
    if pad_bits > 0 and len(payload_bytes) > 0:
        trailing_mask = (1 << pad_bits) - 1
        if (payload_bytes[-1] & trailing_mask) != 0:
            raise ValueError("Invalid non-zero padding bits in final Huffman payload byte")

    lut_sym = codebook.lut_sym
    lut_len = codebook.lut_len
    first_code = codebook.first_code
    count_at_len = codebook.count_at_len
    sym_start = codebook.sym_start
    symbols_sorted = codebook.symbols
    max_len = codebook.max_code_len
    min_len = codebook.min_code_len

    out = bytearray()
    out_append = out.append
    byte_pos = 0
    bit_buf = 0
    bit_cnt = 0
    valid_bits_remaining = num_valid_bits
    payload_len = len(payload_bytes)

    for _ in range(num_raw_bytes):
        while bit_cnt < LUT_BITS and byte_pos < payload_len:
            bit_buf = (bit_buf << 8) | payload_bytes[byte_pos]
            byte_pos += 1
            bit_cnt += 8

        if bit_cnt == 0 or valid_bits_remaining == 0:
            raise ValueError("Truncated Huffman bitstream before decoding all expected symbols")

        if bit_cnt >= LUT_BITS:
            peek = (bit_buf >> (bit_cnt - LUT_BITS)) & LUT_MASK
        else:
            peek = (bit_buf << (LUT_BITS - bit_cnt)) & LUT_MASK

        ln = lut_len[peek]
        if ln > 0:
            if ln > valid_bits_remaining:
                raise ValueError("Truncated Huffman bitstream within symbol")
            out_append(lut_sym[peek])
            bit_cnt -= ln
            bit_buf &= (1 << bit_cnt) - 1
            valid_bits_remaining -= ln
        else:
            code = 0
            matched = False
            for length in range(1, max_len + 1):
                if valid_bits_remaining == 0:
                    raise ValueError("Truncated Huffman bitstream during long-code decode")
                if bit_cnt == 0:
                    bit_buf = payload_bytes[byte_pos]
                    byte_pos += 1
                    bit_cnt = 8
                bit_cnt -= 1
                bit = (bit_buf >> bit_cnt) & 1
                bit_buf &= (1 << bit_cnt) - 1
                valid_bits_remaining -= 1
                code = (code << 1) | bit
                if length >= min_len and count_at_len[length] > 0:
                    offset = code - first_code[length]
                    if 0 <= offset < count_at_len[length]:
                        out_append(symbols_sorted[sym_start[length] + offset])
                        matched = True
                        break
            if not matched:
                raise ValueError("Invalid Huffman prefix code encountered in payload")

    if valid_bits_remaining != 0:
        raise ValueError(
            f"Huffman bitstream has {valid_bits_remaining} leftover valid bits after decoding {num_raw_bytes} symbols"
        )

    return bytes(out)


def pack_smolgeo_bitstream(
    aabb: SmolAABB,
    octree: OccupancyOctree,
    huffman: HuffmanEncodedData,
    flags: int = 0,
) -> bytes:
    """Serialize geometry metadata, Huffman codebook, and occupancy payload into SMOLGEO1 bytes."""
    aabb_cpu = aabb.to(device="cpu", dtype=torch.float32)
    xyz_min = aabb_cpu.xyz_min.tolist()
    xyz_max = aabb_cpu.xyz_max.tolist()

    table_bytes = huffman.codebook.serialize_table()
    payload_bytes = huffman.payload

    header_zero_crc = SMOLGEO_HEADER_STRUCT.pack(
        SMOLGEO_MAGIC,
        SMOLGEO_VERSION,
        int(flags),
        int(octree.depth),
        SMOLGEO_CHILD_ORDER_4X2YZ,
        b"\x00\x00",
        float(xyz_min[0]),
        float(xyz_min[1]),
        float(xyz_min[2]),
        float(xyz_max[0]),
        float(xyz_max[1]),
        float(xyz_max[2]),
        int(octree.num_leaves),
        int(octree.num_internal_nodes),
        int(huffman.num_valid_bits),
        int(len(payload_bytes)),
        0,
        int(huffman.codebook.num_symbols),
    )

    body_after_crc = header_zero_crc[76:] + table_bytes + payload_bytes
    crc_val = zlib.crc32(header_zero_crc[:72] + body_after_crc) & 0xFFFFFFFF

    header_final = SMOLGEO_HEADER_STRUCT.pack(
        SMOLGEO_MAGIC,
        SMOLGEO_VERSION,
        int(flags),
        int(octree.depth),
        SMOLGEO_CHILD_ORDER_4X2YZ,
        b"\x00\x00",
        float(xyz_min[0]),
        float(xyz_min[1]),
        float(xyz_min[2]),
        float(xyz_max[0]),
        float(xyz_max[1]),
        float(xyz_max[2]),
        int(octree.num_leaves),
        int(octree.num_internal_nodes),
        int(huffman.num_valid_bits),
        int(len(payload_bytes)),
        crc_val,
        int(huffman.codebook.num_symbols),
    )
    return header_final + table_bytes + payload_bytes


def encode_morton_codes(
    morton_codes: torch.Tensor,
    aabb: SmolAABB,
    depth: int = DEFAULT_OCTREE_DEPTH,
    validate_inputs: bool = True,
    max_leaves: int = DEFAULT_MAX_LEAVES,
) -> EncodedGeometryResult:
    """
    Encode strictly increasing Morton codes and AABB into SMOLGEO1 geometry bitstream.
    """
    depth = _validate_depth(depth)
    if aabb.depth != depth:
        raise ValueError(f"AABB depth {aabb.depth} does not match requested depth {depth}")

    aabb_f32 = aabb.to(device="cpu", dtype=torch.float32)
    octree = build_occupancy_octree(
        morton_codes=morton_codes,
        depth=depth,
        validate_inputs=validate_inputs,
        max_leaves=max_leaves,
    )
    huffman = huffman_encode_bytes(octree.bfs_bytes)
    bitstream = pack_smolgeo_bitstream(aabb=aabb_f32, octree=octree, huffman=huffman)

    num_splats = octree.num_leaves
    stats = GeometryBitrateStats(
        num_splats=num_splats,
        octree_depth=depth,
        raw_float32_xyz_bytes=num_splats * 12,
        theoretical_3r_quant_bytes=(num_splats * 3 * depth + 7) // 8,
        int64_morton_tensor_bytes=num_splats * 8,
        raw_bfs_occupancy_bytes=octree.num_internal_nodes,
        huffman_payload_bytes=huffman.payload_bytes,
        huffman_codebook_bytes=huffman.codebook_bytes,
        header_and_aabb_bytes=SMOLGEO_HEADER_SIZE,
        total_compressed_bytes=len(bitstream),
    )

    return EncodedGeometryResult(
        aabb=aabb_f32,
        depth=depth,
        morton_codes=morton_codes.detach().cpu().to(torch.int64),
        octree=octree,
        huffman=huffman,
        bitstream=bitstream,
        stats=stats,
    )


def encode_geometry_snapshot(
    snapshot: SmolGeometrySnapshot,
    validate_inputs: bool = True,
    max_leaves: int = DEFAULT_MAX_LEAVES,
) -> EncodedGeometryResult:
    """Encode a deduplicated SmolGeometrySnapshot into SMOLGEO1 geometry bitstream."""
    if not isinstance(snapshot, SmolGeometrySnapshot):
        raise TypeError(f"Expected SmolGeometrySnapshot, got {type(snapshot)}")
    return encode_morton_codes(
        morton_codes=snapshot.morton_codes,
        aabb=snapshot.aabb,
        depth=snapshot.depth,
        validate_inputs=validate_inputs,
        max_leaves=max_leaves,
    )


def save_geometry_file(
    path: Union[str, Path],
    encoded: EncodedGeometryResult,
) -> Path:
    """Write SMOLGEO1 bitstream cleanly to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encoded.bitstream)
    return out_path


def decode_geometry_bytes(
    bitstream: Union[bytes, bytearray, memoryview],
    device: Union[str, torch.device] = "cpu",
    quantized_xyz_dtype: torch.dtype = torch.float32,
    octree_code_dtype: torch.dtype = torch.float32,
    max_leaves: int = DEFAULT_MAX_LEAVES,
    max_occ_bytes: int = DEFAULT_MAX_OCC_BYTES,
) -> DecodedGeometryResult:
    """
    Independently parse SMOLGEO1 bitstream, verify CRC32, decode Huffman and BFS Octree,
    and reconstruct AABB, voxel indices, quantized XYZ, and 3R-dim octree binary code.
    """
    raw = bytes(bitstream)
    if len(raw) < SMOLGEO_HEADER_SIZE:
        raise ValueError(
            f"Truncated SMOLGEO1 bitstream: {len(raw)} bytes < {SMOLGEO_HEADER_SIZE}-byte header"
        )

    (
        magic,
        version,
        _flags,
        depth_u8,
        child_order,
        _reserved,
        min_x,
        min_y,
        min_z,
        max_x,
        max_y,
        max_z,
        num_leaves,
        num_occ_bytes,
        num_valid_bits,
        payload_byte_len,
        crc_expected,
        num_huffman_symbols,
    ) = SMOLGEO_HEADER_STRUCT.unpack_from(raw, 0)

    if magic != SMOLGEO_MAGIC:
        raise ValueError(f"Invalid magic header: expected {SMOLGEO_MAGIC!r}, got {magic!r}")
    if version != SMOLGEO_VERSION:
        raise ValueError(f"Unsupported SMOLGEO version {version}, expected {SMOLGEO_VERSION}")
    if child_order != SMOLGEO_CHILD_ORDER_4X2YZ:
        raise ValueError(f"Unsupported child_order={child_order}")

    depth = _validate_depth(int(depth_u8))
    if num_leaves <= 0 or num_leaves > max_leaves:
        raise ValueError(f"Invalid num_leaves={num_leaves} (max_leaves={max_leaves})")
    if num_occ_bytes <= 0 or num_occ_bytes > max_occ_bytes:
        raise ValueError(f"Invalid num_occ_bytes={num_occ_bytes} (max_occ_bytes={max_occ_bytes})")
    if num_huffman_symbols <= 0 or num_huffman_symbols > 256:
        raise ValueError(f"Invalid num_huffman_symbols={num_huffman_symbols}")

    table_len = int(num_huffman_symbols) * 2
    expected_total_len = SMOLGEO_HEADER_SIZE + table_len + int(payload_byte_len)
    if len(raw) != expected_total_len:
        raise ValueError(
            f"SMOLGEO1 length mismatch: got {len(raw)} bytes, header implies {expected_total_len} bytes"
        )

    crc_computed = zlib.crc32(raw[:72] + raw[76:]) & 0xFFFFFFFF
    if crc_computed != crc_expected:
        raise ValueError(
            f"CRC32 checksum mismatch: header=0x{crc_expected:08X}, computed=0x{crc_computed:08X}"
        )

    table_start = SMOLGEO_HEADER_SIZE
    table_end = table_start + table_len
    table_bytes = raw[table_start:table_end]
    payload_bytes = raw[table_end:]

    codebook = HuffmanCodebook.from_table_bytes(table_bytes, int(num_huffman_symbols))
    bfs_bytes = huffman_decode_bytes(
        payload=payload_bytes,
        codebook=codebook,
        num_raw_bytes=int(num_occ_bytes),
        num_valid_bits=int(num_valid_bits),
    )

    morton_codes, voxel_indices, level_counts = decode_occupancy_octree(
        bfs_bytes=bfs_bytes,
        depth=depth,
        expected_num_leaves=int(num_leaves),
        max_leaves=max_leaves,
        max_occ_bytes=max_occ_bytes,
        device=device,
    )

    aabb = SmolAABB(
        xyz_min=torch.tensor([min_x, min_y, min_z], dtype=torch.float32, device=device),
        xyz_max=torch.tensor([max_x, max_y, max_z], dtype=torch.float32, device=device),
        depth=depth,
        is_frozen=True,
    )
    quantized_xyz = dequantize_xyz(
        voxel_indices,
        aabb=aabb,
        depth=depth,
        output_dtype=quantized_xyz_dtype,
        validate_inputs=False,
    )
    octree_code = morton_to_binary(
        morton_codes,
        depth=depth,
        dtype=octree_code_dtype,
        validate_inputs=False,
    )

    return DecodedGeometryResult(
        aabb=aabb,
        depth=depth,
        num_splats=int(num_leaves),
        level_node_counts=level_counts,
        bfs_bytes=bfs_bytes,
        morton_codes=morton_codes,
        voxel_indices=voxel_indices,
        quantized_xyz=quantized_xyz,
        octree_code=octree_code,
        huffman_num_symbols=int(num_huffman_symbols),
        num_valid_bits=int(num_valid_bits),
    )


def decode_geometry_file(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    quantized_xyz_dtype: torch.dtype = torch.float32,
    octree_code_dtype: torch.dtype = torch.float32,
    max_leaves: int = DEFAULT_MAX_LEAVES,
    max_occ_bytes: int = DEFAULT_MAX_OCC_BYTES,
) -> DecodedGeometryResult:
    """Load SMOLGEO1 file from disk and run full independent geometry decoding."""
    raw = Path(path).read_bytes()
    return decode_geometry_bytes(
        bitstream=raw,
        device=device,
        quantized_xyz_dtype=quantized_xyz_dtype,
        octree_code_dtype=octree_code_dtype,
        max_leaves=max_leaves,
        max_occ_bytes=max_occ_bytes,
    )


def verify_roundtrip_consistency(
    snapshot: SmolGeometrySnapshot,
    decoded: DecodedGeometryResult,
) -> Dict[str, Any]:
    """
    Verify lossless checks A-E between an encoded SmolGeometrySnapshot and DecodedGeometryResult.
    """
    if snapshot.depth != decoded.depth:
        raise AssertionError(f"Depth mismatch: {snapshot.depth} vs {decoded.depth}")

    aabb_src = snapshot.aabb.to(device="cpu", dtype=torch.float32)
    aabb_dec = decoded.aabb.to(device="cpu", dtype=torch.float32)
    aabb_exact = bool(
        torch.equal(aabb_src.xyz_min, aabb_dec.xyz_min)
        and torch.equal(aabb_src.xyz_max, aabb_dec.xyz_max)
    )

    morton_exact = bool(
        torch.equal(snapshot.morton_codes.cpu().to(torch.int64), decoded.morton_codes.cpu().to(torch.int64))
    )
    voxel_exact = bool(
        torch.equal(snapshot.voxel_indices.cpu().to(torch.int64), decoded.voxel_indices.cpu().to(torch.int64))
    )
    octree_code_exact = bool(
        torch.equal(snapshot.octree_code.cpu().to(decoded.octree_code.dtype), decoded.octree_code.cpu())
    )
    # Recompute quantized_xyz from float32 AABB so encoder/decoder float32 representation matches identically.
    expected_qxyz_from_f32_aabb = dequantize_xyz(
        snapshot.voxel_indices.cpu(),
        aabb=aabb_src,
        depth=snapshot.depth,
        output_dtype=decoded.quantized_xyz.dtype,
        validate_inputs=False,
    )
    qxyz_exact = bool(torch.equal(expected_qxyz_from_f32_aabb, decoded.quantized_xyz.cpu()))
    qxyz_max_diff_vs_snapshot = float(
        (snapshot.quantized_xyz.cpu().to(torch.float64) - decoded.quantized_xyz.cpu().to(torch.float64))
        .abs()
        .max()
        .item()
    )

    # Also verify re-quantizing decoded quantized_xyz gives identical voxel_indices
    requant_q = quantize_xyz(
        decoded.quantized_xyz.cpu(),
        aabb=aabb_dec,
        depth=decoded.depth,
        validate_inputs=False,
    )
    requant_exact = bool(torch.equal(requant_q, decoded.voxel_indices.cpu()))

    all_passed = bool(
        aabb_exact and morton_exact and voxel_exact and octree_code_exact and qxyz_exact and requant_exact
    )
    return {
        "all_passed": all_passed,
        "aabb_exact": aabb_exact,
        "morton_exact": morton_exact,
        "voxel_exact": voxel_exact,
        "octree_code_exact": octree_code_exact,
        "qxyz_exact": qxyz_exact,
        "requant_exact": requant_exact,
        "qxyz_max_diff_vs_snapshot": qxyz_max_diff_vs_snapshot,
    }
