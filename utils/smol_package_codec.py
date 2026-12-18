"""Complete Smol-GS Compressed Model Packaging, Standalone Decoding, & Verification (Step 6.9).

Packages a committed Stage 5 (35k) SmolGaussianModel into a single self-contained `.zip`
containing:
  - manifest.json      (versioned format, configs, network architecture, chunk & SHA-256 table)
  - geometry.smolgeo   (Step 4 SMOLGEO1 occupancy octree + canonical Huffman bitstream)
  - hash.smolhash      (Step 6.3 SMOLBH01 1-bit packed binary hash table + HashBound)
  - mlp_h.pt           (Step 6.4 entropy probability MLP weights + config + dtype)
  - decoder_mlps.pt    (Step 3.3 5 rendering MLPs weights + config + dtype)
  - features.smolac    (Step 6.6 SMOLAC01 arithmetic bitstream for [N, C] abstract features)
  - scales.smolac      (Step 6.6 SMOLAC01 arithmetic bitstream for [N, 3] log scaling controllers)

Decoding relies strictly on the `.zip` archive and fixed decoder software, with zero access to
training checkpoints, raw PLY files, continuous parameters, optimizer state, or external scene files.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import resource
import sys
import time
import zipfile
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gaussian_renderer.smol_renderer import decode_abstract_gaussians, render_smol
from scene.smol_attribute_decoder import SmolAttributeDecoder
from scene.smol_gaussian_model import SmolGaussianModel
from utils.image_utils import psnr as compute_psnr
from utils.loss_utils import ssim as compute_ssim
from utils.smol_attribute_codec import (
    DEFAULT_CONTEXT_BATCH_SIZE,
    DEFAULT_CUDA_CHUNK_SIZE,
    DEFAULT_MAX_CDF_BYTES,
    MAX_ABS_SYMBOL,
    MAX_SYMBOL_SPAN,
    SMOLAC_MAGIC,
    SMOLAC_VERSION,
    _build_entropy_context_from_serialized,
    decode_attributes,
    decode_hier_geom_streams,
    encode_attributes,
    encode_hier_geom_streams,
    serialize_mlp_h_weights,
)
from utils.smol_entropy_model import EntropyParameters, SmolEntropyContextModel
from utils.smol_geometry import (
    dequantize_xyz,
    morton_encode,
    quantize_xyz,
)
from utils.smol_hash_grid import (
    BINARY_HASH_MAGIC,
    BINARY_HASH_VERSION,
    export_binary_hash,
)
from utils.smol_octree_codec import (
    SMOLGEO_MAGIC,
    SMOLGEO_VERSION,
    decode_geometry_bytes,
    encode_morton_codes,
)
from utils.smol_quantization import (
    DEFAULT_SCALE_PARAM_MODE,
    activate_quantized_scaling_controller,
    compute_gaussian_nll_rate_loss,
    hard_quantization,
    validate_scale_param_mode,
)

SMOL_PACKAGE_FORMAT_NAME = "smol_gs_compressed_model"
SMOL_PACKAGE_FORMAT_VERSION = 1
SUPPORTED_PACKAGE_MLP_DTYPES = ("float32", "float16")
_MLP_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
}

ARCHIVE_PAYLOAD_FILES = (
    "geometry.smolgeo",
    "hash.smolhash",
    "mlp_h.pt",
    "decoder_mlps.pt",
    "features.smolac",
    "scales.smolac",
)
OPTIONAL_ARCHIVE_PAYLOAD_FILES = ("rotations.smolac",)
ALL_ARCHIVE_FILES = ("manifest.json",) + ARCHIVE_PAYLOAD_FILES


def _sync_if_cuda(device: Union[str, torch.device]) -> None:
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _crc32_hex(data: bytes) -> str:
    return f"0x{(zlib.crc32(data) & 0xFFFFFFFF):08x}"


def _bytes_size_dict(num_bytes: int) -> Dict[str, Any]:
    b = int(num_bytes)
    return {
        "bytes": b,
        "mb_decimal": float(b) / 1e6,
        "mib_binary": float(b) / float(1024 * 1024),
    }


def serialize_decoder_mlps(
    attribute_decoder: SmolAttributeDecoder,
    mlp_dtype: str = "float32",
) -> bytes:
    """Serialize all 5 SmolAttributeDecoder MLPs (mlp_opacity/color/rotation/scaling/oct)."""
    if not isinstance(attribute_decoder, SmolAttributeDecoder):
        raise TypeError(
            f"Expected SmolAttributeDecoder, got {type(attribute_decoder).__name__}."
        )
    if mlp_dtype not in SUPPORTED_PACKAGE_MLP_DTYPES:
        raise ValueError(
            f"Unsupported mlp_dtype {mlp_dtype!r}; expected one of {SUPPORTED_PACKAGE_MLP_DTYPES}."
        )
    target_dtype = _MLP_DTYPE_MAP[mlp_dtype]
    state_cpu = {
        k: v.detach().to(device="cpu", dtype=target_dtype).contiguous()
        for k, v in attribute_decoder.state_dict().items()
    }
    payload = {
        "format_name": "smol_decoder_mlps_weights",
        "format_version": 1,
        "mlp_dtype": str(mlp_dtype),
        "config": attribute_decoder.get_config(),
        "state_dict": state_cpu,
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def deserialize_decoder_mlps(
    payload: Union[bytes, bytearray, memoryview],
    device: Union[str, torch.device] = "cuda",
) -> Tuple[SmolAttributeDecoder, Dict[str, Any]]:
    """Deserialize all 5 rendering MLPs into a fresh float32 SmolAttributeDecoder on device."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}.")
    loaded = torch.load(io.BytesIO(bytes(payload)), map_location="cpu")
    if (
        not isinstance(loaded, dict)
        or loaded.get("format_name") != "smol_decoder_mlps_weights"
    ):
        raise ValueError("Invalid serialized decoder_mlps payload.")
    if loaded.get("format_version") != 1:
        raise ValueError(
            f"Unsupported decoder_mlps version {loaded.get('format_version')!r}."
        )
    mlp_dtype = str(loaded.get("mlp_dtype", "float32"))
    if mlp_dtype not in SUPPORTED_PACKAGE_MLP_DTYPES:
        raise ValueError(f"Unsupported stored mlp_dtype {mlp_dtype!r}.")

    cfg = dict(loaded["config"])
    target_dev = torch.device(device)
    decoder = SmolAttributeDecoder(
        feature_dim=int(cfg["feature_dim"]),
        octree_depth=int(cfg["octree_depth"]),
        octree_embedding_dim=int(cfg["octree_embedding_dim"]),
        attribute_hidden_dim=int(cfg["attribute_hidden_dim"]),
        octree_hidden_dim=int(cfg["octree_hidden_dim"]),
        mlp_num_layers=int(cfg["mlp_num_layers"]),
        view_eps=float(cfg.get("view_eps", 1e-6)),
        quat_eps=float(cfg.get("quat_eps", 1e-8)),
        octree_input_centered=bool(cfg.get("octree_input_centered", False)),
        mlp_oct_activation=str(cfg.get("mlp_oct_activation", "relu")),
        mlp_oct_leaky_slope=float(cfg.get("mlp_oct_leaky_slope", 0.01)),
        use_mlp_scaling=bool(cfg.get("use_mlp_scaling", True)),
        use_mlp_rotation=bool(cfg.get("use_mlp_rotation", True)),
        explicit_rotation_mode=str(cfg.get("explicit_rotation_mode", "quat")),
    ).to(device=target_dev, dtype=torch.float32)

    state_f32 = {
        k: v.detach().to(device="cpu", dtype=torch.float32)
        for k, v in loaded["state_dict"].items()
    }
    decoder.load_state_dict(state_f32, strict=True)
    decoder.to(device=target_dev, dtype=torch.float32)
    decoder.eval()
    return decoder, {"mlp_dtype": mlp_dtype, "config": decoder.get_config()}


@torch.no_grad()
def validate_final_encoding_snapshot(model: SmolGaussianModel) -> Dict[str, Any]:
    """Verify non-destructively that a Stage 5 model is cleanly committed and codec-ready."""
    if not isinstance(model, SmolGaussianModel):
        raise TypeError(f"Expected SmolGaussianModel, got {type(model).__name__}.")
    if not bool(getattr(model, "geometry_committed", False)):
        raise RuntimeError(
            "Model geometry is not committed (Stage 5 commit_coordinate_quantization must run first)."
        )
    if not bool(getattr(model, "xyz_frozen", False)):
        raise RuntimeError("Model _xyz is not frozen; refusing to export inconsistent state.")
    if model.aabb is None:
        raise RuntimeError("Model AABB is None.")
    if not model.has_entropy_context or model.entropy_context is None:
        raise RuntimeError("Model entropy_context is not initialized.")

    xyz = model._xyz.detach()
    feat = model._feature.detach()
    log_s = model._scaling_controller.detach()
    num_pts = int(xyz.shape[0])
    if num_pts < 1:
        raise ValueError("Cannot package an empty SmolGaussianModel (num_gaussians == 0).")
    if tuple(xyz.shape) != (num_pts, 3):
        raise ValueError(f"Invalid _xyz shape {tuple(xyz.shape)}.")
    if tuple(feat.shape) != (num_pts, int(model.feat_dim)):
        raise ValueError(f"Invalid _feature shape {tuple(feat.shape)}.")
    if tuple(log_s.shape) != (num_pts, 3):
        raise ValueError(f"Invalid _scaling_controller shape {tuple(log_s.shape)}.")

    for name, tensor in (("_xyz", xyz), ("_feature", feat), ("_scaling_controller", log_s)):
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"Model parameter {name} contains NaN or Inf.")
    if bool(getattr(model, "use_explicit_rotation", False)):
        if str(getattr(model, "rotation_param_mode", "quat")) != "rodrigues_rp":
            raise RuntimeError(
                "Explicit rotation model must be converted to rotation_param_mode='rodrigues_rp' "
                f"before final encoding, got {getattr(model, 'rotation_param_mode', None)!r}."
            )
        exp_rot = model._explicit_rotation
        if exp_rot is None:
            raise RuntimeError("Model _explicit_rotation is None when use_explicit_rotation=True.")
        rot_t = exp_rot.detach()
        if tuple(rot_t.shape) != (num_pts, 3):
            raise ValueError(
                f"Invalid _explicit_rotation shape {tuple(rot_t.shape)}; expected ({num_pts}, 3)."
            )
        if not bool(torch.isfinite(rot_t).all().item()):
            raise ValueError("Model parameter _explicit_rotation contains NaN or Inf.")
    if getattr(model, "scale_param_mode", DEFAULT_SCALE_PARAM_MODE) == "canonical_ordered":
        if not bool((log_s[:, 1:] >= 0.0).all().item()):
            raise ValueError(
                "Canonical ordered _scaling_controller deltas (d12, d23) must be non-negative."
            )

    # Verify _xyz lies strictly at quantized voxel centers & matches committed Morton codes
    recomputed_vox = quantize_xyz(
        xyz, aabb=model.aabb, depth=model.octree_depth, validate_inputs=True
    )
    recomputed_center = dequantize_xyz(
        recomputed_vox,
        aabb=model.aabb,
        depth=model.octree_depth,
        output_dtype=torch.float32,
        validate_inputs=False,
    )
    coord_center_max_abs = float((xyz.float() - recomputed_center).abs().max().item())
    if coord_center_max_abs > 1e-6:
        raise ValueError(
            f"_xyz does not sit on quantized voxel centers (max_abs={coord_center_max_abs})."
        )

    morton = model._committed_morton_codes
    vox = model._committed_voxel_indices
    if morton is None or vox is None:
        raise RuntimeError("Missing _committed_morton_codes or _committed_voxel_indices.")
    if tuple(morton.shape) != (num_pts,) or tuple(vox.shape) != (num_pts, 3):
        raise ValueError("Committed Morton/voxel buffer shapes do not match _xyz count.")
    if not torch.equal(recomputed_vox.to(vox.device), vox):
        raise ValueError("Re-quantized voxel indices do not match _committed_voxel_indices.")
    recomputed_morton = morton_encode(recomputed_vox, depth=model.octree_depth, validate_inputs=False)
    if not torch.equal(recomputed_morton.to(morton.device), morton):
        raise ValueError("Committed Morton codes do not match quantized voxel coordinates.")
    if morton.ndim != 1 or (morton.numel() > 1 and not bool(torch.all(morton[1:] > morton[:-1]).item())):
        raise ValueError("Committed Morton codes must be strictly unique and ascending.")

    num_binary_hash_params = 0
    for mlp_name in model.active_mlp_names:
        for pname, param in getattr(model.attribute_decoder, mlp_name).named_parameters():
            if not bool(torch.isfinite(param).all().item()):
                raise ValueError(f"Non-finite parameter {mlp_name}.{pname}.")
    for pname, param in model.entropy_context.mlp_h.named_parameters():
        if not bool(torch.isfinite(param).all().item()):
            raise ValueError(f"Non-finite parameter mlp_h.{pname}.")

    snapshot_summary = {
        "num_gaussians": num_pts,
        "feat_dim": int(model.feat_dim),
        "octree_depth": int(model.octree_depth),
        "pos_encoding_mode": str(model.pos_encoding_mode),
        "positional_encoding": str(model.positional_encoding),
        "coord_voxel_center_max_abs": coord_center_max_abs,
        "entropy_context_mode": str(model.entropy_context.context_mode),
        "num_binary_hash_params": num_binary_hash_params,
        "morton_min": int(morton[0].item()),
        "morton_max": int(morton[-1].item()),
    }
    if bool(getattr(model, "use_explicit_rotation", False)):
        snapshot_summary["use_explicit_rotation"] = True
        snapshot_summary["rotation_param_mode"] = str(model.rotation_param_mode)
    return snapshot_summary


@torch.no_grad()
def export_smol_package(
    model: SmolGaussianModel,
    zip_path: str,
    mlp_dtype: str = "float32",
    context_batch_size: int = DEFAULT_CONTEXT_BATCH_SIZE,
    cuda_chunk_size: int = DEFAULT_CUDA_CHUNK_SIZE,
    max_cdf_bytes: int = DEFAULT_MAX_CDF_BYTES,
    p_min: float = 1e-6,
    zip_compresslevel: int = 6,
    return_int_cdf_hashes: bool = True,
) -> Dict[str, Any]:
    """Export a complete, self-contained compressed Smol-GS `.zip` package without mutating `model`."""
    if mlp_dtype not in SUPPORTED_PACKAGE_MLP_DTYPES:
        raise ValueError(
            f"Unsupported mlp_dtype {mlp_dtype!r}; expected one of {SUPPORTED_PACKAGE_MLP_DTYPES}."
        )
    if context_batch_size < 1 or cuda_chunk_size < 1:
        raise ValueError("context_batch_size and cuda_chunk_size must be positive.")

    snapshot_info = validate_final_encoding_snapshot(model)
    device = model.device
    was_decoder_training = model.attribute_decoder.training
    was_ctx_training = model.entropy_context.training
    model.attribute_decoder.eval()
    model.entropy_context.eval()

    try:
        t_total0 = time.perf_counter()

        # 1. Encode canonical geometry bitstream (SMOLGEO1) & decode back canonical coordinates
        _sync_if_cuda(device)
        t_geo0 = time.perf_counter()
        geo_enc = encode_morton_codes(
            morton_codes=model._committed_morton_codes,
            aabb=model.aabb,
            depth=model.octree_depth,
            validate_inputs=True,
        )
        _sync_if_cuda(device)
        geometry_encode_ms = (time.perf_counter() - t_geo0) * 1000.0

        geometry_bytes = geo_enc.bitstream
        geo_dec = decode_geometry_bytes(geometry_bytes, device=device)
        canonical_xyz = geo_dec.quantized_xyz

        # 2. Export hash-free global entropy parameters & rendering MLP weights
        _sync_if_cuda(device)
        t_hm0 = time.perf_counter()
        hash_bytes = b""
        mlp_h_bytes = serialize_mlp_h_weights(model.entropy_context.mlp_h, mlp_dtype=mlp_dtype)
        decoder_mlps_bytes = serialize_decoder_mlps(model.attribute_decoder, mlp_dtype=mlp_dtype)
        _sync_if_cuda(device)
        hash_and_mlp_export_ms = (time.perf_counter() - t_hm0) * 1000.0

        # 3. Reload EXACT serialized Hash + MLP_h before predicting encoding CDFs
        #    and reload matched-dtype decoder MLPs for Step 6.9 Req 8 comparison baseline.
        _sync_if_cuda(device)
        t_ctx0 = time.perf_counter()
        ser_ctx, ser_meta = _build_entropy_context_from_serialized(
            hash_bytes=hash_bytes,
            mlp_h_bytes=mlp_h_bytes,
            context_config=model.entropy_context.config,
            device=device,
        )
        scale_param_mode = validate_scale_param_mode(
            getattr(model, "scale_param_mode", DEFAULT_SCALE_PARAM_MODE)
        )
        use_explicit_rotation = bool(getattr(model, "use_explicit_rotation", False))
        hier_enc_res: Optional[Dict[str, Any]] = None
        if ser_ctx.is_hierarchical_causal:
            raw_rot_in = model._explicit_rotation.detach() if use_explicit_rotation else None
            hier_enc_res = encode_hier_geom_streams(
                ser_ctx=ser_ctx,
                canonical_xyz=canonical_xyz,
                raw_log_scaling=model._scaling_controller.detach(),
                raw_rotation=raw_rot_in,
                raw_feature=model._feature.detach(),
                aabb=geo_dec.aabb,
                morton_codes=geo_dec.morton_codes,
                context_batch_size=int(context_batch_size),
                cuda_chunk_size=int(cuda_chunk_size),
                max_cdf_bytes=int(max_cdf_bytes),
                return_int_cdf_hashes=bool(return_int_cdf_hashes),
            )
            ep = hier_enc_res["entropy_params"]
            quantized_log_scaling = hier_enc_res["quantized_log_scaling"]
            scaling_symbols = hier_enc_res["scaling_symbols"]
            quantized_rotation = hier_enc_res["quantized_rotation"]
            rotation_symbols = hier_enc_res["rotation_symbols"]
            if hier_enc_res.get("quantized_feature") is not None:
                quantized_feature = hier_enc_res["quantized_feature"]
                feature_symbols = hier_enc_res["feature_symbols"]
            else:
                quantized_feature, feature_symbols = hard_quantization(
                    raw=model._feature.detach(),
                    step=ep.feature_step,
                    max_abs_symbol=MAX_ABS_SYMBOL,
                    check_bounds=True,
                )
        else:
            ep = ser_ctx.predict_entropy_parameters(
                xyz=canonical_xyz,
                mode="encode",
                detach_coords=True,
                chunk_size=int(context_batch_size),
                aabb=geo_dec.aabb,
                morton_codes=geo_dec.morton_codes,
            )
            quantized_log_scaling, scaling_symbols = hard_quantization(
                raw=model._scaling_controller.detach(),
                step=ep.scaling_step,
                max_abs_symbol=MAX_ABS_SYMBOL,
                check_bounds=True,
            )
            quantized_rotation = None
            rotation_symbols = None
            if use_explicit_rotation:
                if ep.rotation_step is None or ep.rotation_mean is None or ep.rotation_std is None:
                    raise RuntimeError(
                        "Entropy parameters missing rotation predictions when use_explicit_rotation=True."
                    )
                assert model._explicit_rotation is not None
                quantized_rotation, rotation_symbols = hard_quantization(
                    raw=model._explicit_rotation.detach(),
                    step=ep.rotation_step,
                    max_abs_symbol=MAX_ABS_SYMBOL,
                    check_bounds=True,
                )
            quantized_feature, feature_symbols = hard_quantization(
                raw=model._feature.detach(),
                step=ep.feature_step,
                max_abs_symbol=MAX_ABS_SYMBOL,
                check_bounds=True,
            )
        effective_scaling = activate_quantized_scaling_controller(
            quantized_log_scaling,
            check_finite=True,
            scale_param_mode=scale_param_mode,
            clamp_deltas_nonneg=True,
        )
        _sync_if_cuda(device)
        context_predict_ms = (time.perf_counter() - t_ctx0) * 1000.0

        restored_decoder_mlps, dec_mlp_meta = deserialize_decoder_mlps(
            decoder_mlps_bytes, device=device
        )

        # NLL estimation on exact hard-quantized symbols
        nll_rot_vals = (
            hier_enc_res.get("coded_rotation")
            if (hier_enc_res is not None and hier_enc_res.get("coded_rotation") is not None)
            else quantized_rotation
        )
        nll = compute_gaussian_nll_rate_loss(
            feature_values=quantized_feature,
            scaling_values=quantized_log_scaling,
            entropy_params=ep,
            p_min=float(p_min),
            include_eq7_diagnostic=True,
            compute_stats=True,
            rotation_values=nll_rot_vals,
        )
        num_pts = int(geo_dec.num_splats)
        feature_nll_total_bits = float(nll["bits_f"].sum().item())
        scaling_nll_total_bits = float(nll["bits_s"].sum().item())
        rotation_nll_total_bits = (
            float(nll["bits_r"].sum().item()) if nll.get("bits_r") is not None else 0.0
        )

        # 4. Arithmetic encode features, scaling controllers, and optional explicit rotations
        _sync_if_cuda(device)
        t_f0 = time.perf_counter()
        if hier_enc_res is not None and hier_enc_res.get("feature_bytes") is not None:
            feature_bytes = hier_enc_res["feature_bytes"]
            feature_stats = hier_enc_res["feature_stats"]
        else:
            feature_bytes, feature_stats = encode_attributes(
                symbols=feature_symbols,
                mean=ep.feature_mean,
                std=ep.feature_std,
                step=ep.feature_step,
                max_cdf_bytes=int(max_cdf_bytes),
                max_span=MAX_SYMBOL_SPAN,
                cuda_chunk_size=int(cuda_chunk_size),
                return_int_cdf_hashes=bool(return_int_cdf_hashes),
                mean2=ep.feature_mean2,
                std2=ep.feature_std2,
                weight1=ep.feature_weight1,
            )
        _sync_if_cuda(device)
        feature_encode_ms = (time.perf_counter() - t_f0) * 1000.0

        _sync_if_cuda(device)
        t_s0 = time.perf_counter()
        if hier_enc_res is not None:
            scaling_bytes = hier_enc_res["scaling_bytes"]
            scaling_stats = hier_enc_res["scaling_stats"]
        else:
            scaling_bytes, scaling_stats = encode_attributes(
                symbols=scaling_symbols,
                mean=ep.scaling_mean,
                std=ep.scaling_std,
                step=ep.scaling_step,
                max_cdf_bytes=int(max_cdf_bytes),
                max_span=MAX_SYMBOL_SPAN,
                cuda_chunk_size=int(cuda_chunk_size),
                return_int_cdf_hashes=bool(return_int_cdf_hashes),
                mean2=ep.scaling_mean2,
                std2=ep.scaling_std2,
                weight1=ep.scaling_weight1,
            )
        _sync_if_cuda(device)
        scaling_encode_ms = (time.perf_counter() - t_s0) * 1000.0

        rotation_bytes: Optional[bytes] = None
        rotation_stats: Optional[Any] = None
        rotation_encode_ms = 0.0
        if use_explicit_rotation:
            if hier_enc_res is not None:
                rotation_bytes = hier_enc_res["rotation_bytes"]
                rotation_stats = hier_enc_res["rotation_stats"]
            else:
                assert rotation_symbols is not None
                assert ep.rotation_mean is not None and ep.rotation_std is not None and ep.rotation_step is not None
                _sync_if_cuda(device)
                t_r0 = time.perf_counter()
                rotation_bytes, rotation_stats = encode_attributes(
                    symbols=rotation_symbols,
                    mean=ep.rotation_mean,
                    std=ep.rotation_std,
                    step=ep.rotation_step,
                    max_cdf_bytes=int(max_cdf_bytes),
                    max_span=MAX_SYMBOL_SPAN,
                    cuda_chunk_size=int(cuda_chunk_size),
                    return_int_cdf_hashes=bool(return_int_cdf_hashes),
                    mean2=ep.rotation_mean2,
                    std2=ep.rotation_std2,
                    weight1=ep.rotation_weight1,
                )
                _sync_if_cuda(device)
                rotation_encode_ms = (time.perf_counter() - t_r0) * 1000.0

        # 5. Build comprehensive versioned manifest.json
        payload_blobs: Dict[str, bytes] = {
            "geometry.smolgeo": geometry_bytes,
            "hash.smolhash": hash_bytes,
            "mlp_h.pt": mlp_h_bytes,
            "decoder_mlps.pt": decoder_mlps_bytes,
            "features.smolac": feature_bytes,
            "scales.smolac": scaling_bytes,
        }
        if rotation_bytes is not None:
            payload_blobs["rotations.smolac"] = rotation_bytes
        files_manifest: Dict[str, Dict[str, Any]] = {}
        for fname, blob in payload_blobs.items():
            files_manifest[fname] = {
                "filename": fname,
                "size_bytes": len(blob),
                "sha256": _sha256_hex(blob),
                "crc32_hex": _crc32_hex(blob),
            }

        manifest: Dict[str, Any] = {
            "format_name": SMOL_PACKAGE_FORMAT_NAME,
            "model_format_version": SMOL_PACKAGE_FORMAT_VERSION,
            "smol_model_format_version": int(model.FORMAT_VERSION),
            "decoder_version": str(model.DECODER_VERSION),
            "representation_name": str(model.REPRESENTATION_NAME),
            "byte_order": "little",
            "num_gaussians": num_pts,
            "feat_dim": int(model.feat_dim),
            "scaling_dim": 3,
            "scale_domain": "log",
            "octree_depth": int(model.octree_depth),
            "pos_encoding_mode": str(model.pos_encoding_mode),
            "positional_encoding": str(model.positional_encoding),
            "geometry_codec_version": {
                "format": SMOLGEO_MAGIC.decode("ascii"),
                "version": int(SMOLGEO_VERSION),
                "child_order": "4x2yz",
                "morton_bit_convention": "x_msb_y_mid_z_lsb_per_level",
            },
            "entropy_codec_version": {
                "format": SMOLAC_MAGIC.decode("ascii"),
                "version": int(SMOLAC_VERSION),
            },
            "hash_codec_version": {
                "format": BINARY_HASH_MAGIC.decode("ascii"),
                "version": int(BINARY_HASH_VERSION),
                "encoding_mode": "raw_bitpack",
                "bitorder": "little",
                "binary_convention": "{-1.0, +1.0}",
            },
            "geometry_metadata": {
                "aabb": geo_dec.aabb.to_dict(),
                "num_leaves": int(geo_dec.num_splats),
                "huffman_num_symbols": int(geo_dec.huffman_num_symbols),
                "num_valid_bits": int(geo_dec.num_valid_bits),
            },
            "probability_model_config": {
                "context_mode": str(ser_ctx.context_mode),
                "pos_hidden_dim": int(ser_ctx.config.pos_hidden_dim),
                "knn_k": int(ser_ctx.config.knn_k),
                "morton_window": int(ser_ctx.config.morton_window),
                **(
                    {
                        "cross_k": int(ser_ctx.config.cross_k),
                        "cross_attn_mode": str(ser_ctx.config.cross_attn_mode),
                        **(
                            {
                                "hier_feature_context": True,
                                "hier_detach_ref_feat": bool(ser_ctx.config.hier_detach_ref_feat),
                            }
                            if ser_ctx.config.hier_feature_context
                            else {}
                        ),
                        **(
                            {"hier_local_rot_frame": True}
                            if ser_ctx.config.hier_local_rot_frame
                            else {}
                        ),
                    }
                    if ser_ctx.is_hierarchical_causal
                    else {}
                ),
                "mlp_h": ser_ctx.config.mlp_config.to_dict(),
                "p_min": float(p_min),
                "mlp_dtype": str(mlp_dtype),
                "tail_cdf_domain": "discrete_clamped_[-1e-6]_normalized_interval_pm0.5Q",
            },
            "quantization_config": {
                "q_base_feature": float(ser_ctx.config.mlp_config.q_base_feature),
                "q_base_log_scale": float(ser_ctx.config.mlp_config.q_base_scaling),
                "q_min": float(ser_ctx.config.mlp_config.q_min),
                "sigma_min": float(ser_ctx.config.mlp_config.sigma_min),
                "max_abs_symbol": int(MAX_ABS_SYMBOL),
                "max_symbol_span": int(MAX_SYMBOL_SPAN),
                "rounding_mode": "torch_round_half_to_even",
                "scale_activation": (
                    "canonical_ordered_exp"
                    if scale_param_mode == "canonical_ordered"
                    else "exp"
                ),
                **(
                    {
                        "scale_step_mode": "dual",
                        "q_base_s1": float(ser_ctx.config.mlp_config.effective_q_base_s1),
                        "q_base_delta": float(ser_ctx.config.mlp_config.effective_q_base_delta),
                    }
                    if ser_ctx.config.mlp_config.scale_step_mode == "dual"
                    else {}
                ),
                **(
                    {
                        "q_base_rotation": float(ser_ctx.config.mlp_config.q_base_rotation),
                    }
                    if use_explicit_rotation
                    else {}
                ),
            },
            "hash_grid_config": {
                "expected_total_params": 0,
                "hash_bound": None,
            },
            "network_architecture": {
                "attribute_decoder": restored_decoder_mlps.get_config(),
                "mlp_h": ser_ctx.config.mlp_config.to_dict(),
            },
            "network_dtype": {
                "mlp_h": str(mlp_dtype),
                "mlp_opacity": str(mlp_dtype),
                "mlp_color": str(mlp_dtype),
                "mlp_rotation": (
                    str(mlp_dtype) if model.attribute_decoder.use_mlp_rotation else None
                ),
                "mlp_scaling": (str(mlp_dtype) if model.use_mlp_scaling else None),
                "mlp_oct": str(mlp_dtype),
                "hash_grid_storage": "1bit_packed",
                "hash_grid_runtime": "float32_binary_pm1",
            },
            "attribute_ordering": {
                "gaussian_order": "morton_ascending",
                "feature_layout": f"row_major_[{num_pts},{int(model.feat_dim)}]",
                "scaling_layout": f"row_major_[{num_pts},3]",
                **(
                    {"rotation_layout": f"row_major_[{num_pts},3]"}
                    if use_explicit_rotation
                    else {}
                ),
            },
            "chunk_info": {
                "context_batch_size": int(context_batch_size),
                "cuda_chunk_size": int(cuda_chunk_size),
                "max_cdf_bytes": int(max_cdf_bytes),
                "features_num_blocks": int(feature_stats.num_blocks),
                "features_num_cuda_chunks": int(feature_stats.num_cuda_chunks),
                "scales_num_blocks": int(scaling_stats.num_blocks),
                "scales_num_cuda_chunks": int(scaling_stats.num_cuda_chunks),
                **(
                    {
                        "rotations_num_blocks": int(rotation_stats.num_blocks),
                        "rotations_num_cuda_chunks": int(rotation_stats.num_cuda_chunks),
                    }
                    if rotation_stats is not None
                    else {}
                ),
            },
            "files": files_manifest,
        }
        if scale_param_mode != DEFAULT_SCALE_PARAM_MODE:
            manifest["scale_param_mode"] = scale_param_mode
        if use_explicit_rotation:
            manifest["rotation_dim"] = 3
            manifest["rotation_param_mode"] = str(model.rotation_param_mode)
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

        # 6. Write self-contained ZIP package cleanly & atomically
        t_zip0 = time.perf_counter()
        abs_zip = os.path.abspath(zip_path)
        os.makedirs(os.path.dirname(abs_zip), exist_ok=True)
        tmp_zip = abs_zip + ".tmp"
        fixed_dt = (2026, 1, 1, 0, 0, 0)
        archive_file_order = ("manifest.json",) + tuple(payload_blobs.keys())
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=int(zip_compresslevel),
        ) as zf:
            all_blobs = {"manifest.json": manifest_bytes, **payload_blobs}
            for fname in archive_file_order:
                zi = zipfile.ZipInfo(filename=fname, date_time=fixed_dt)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, all_blobs[fname], compress_type=zipfile.ZIP_DEFLATED, compresslevel=int(zip_compresslevel))
        os.replace(tmp_zip, abs_zip)
        zip_write_ms = (time.perf_counter() - t_zip0) * 1000.0
        total_encode_with_io_ms = (time.perf_counter() - t_total0) * 1000.0
        total_core_encode_ms = (
            geometry_encode_ms
            + hash_and_mlp_export_ms
            + context_predict_ms
            + feature_encode_ms
            + scaling_encode_ms
            + rotation_encode_ms
        )

        # Measure exact per-member raw & compressed sizes from written ZIP
        zip_file_bytes = os.path.getsize(abs_zip)
        zip_members: Dict[str, Dict[str, Any]] = {}
        with zipfile.ZipFile(abs_zip, mode="r") as zf:
            for info in zf.infolist():
                zip_members[info.filename] = {
                    "raw_bytes": int(info.file_size),
                    "zip_compressed_bytes": int(info.compress_size),
                }

        uncompressed_pkg_bytes = sum(m["raw_bytes"] for m in zip_members.values())
        raw_fp32_param_bytes = (
            int(model._xyz.numel()) * 4
            + int(model._feature.numel()) * 4
            + int(model._scaling_controller.numel()) * 4
            + (int(model._explicit_rotation.numel()) * 4 if model._explicit_rotation is not None else 0)
            + sum(int(p.numel()) * 4 for p in model.attribute_decoder.parameters())
            + int(snapshot_info["num_binary_hash_params"]) * 4
            + sum(int(p.numel()) * 4 for p in model.entropy_context.mlp_h.parameters())
        )

        size_breakdown = {
            "num_gaussians": num_pts,
            "mlp_dtype": str(mlp_dtype),
            "raw_fp32_inference_equiv": _bytes_size_dict(raw_fp32_param_bytes),
            "components_uncompressed": {
                "geometry_smolgeo": _bytes_size_dict(len(geometry_bytes)),
                "feature_smolac": _bytes_size_dict(len(feature_bytes)),
                "scaling_smolac": _bytes_size_dict(len(scaling_bytes)),
                **(
                    {"rotation_smolac": _bytes_size_dict(len(rotation_bytes))}
                    if rotation_bytes is not None
                    else {}
                ),
                "hash_smolhash": _bytes_size_dict(len(hash_bytes)),
                "mlp_h_pt": _bytes_size_dict(len(mlp_h_bytes)),
                "decoder_5_mlps_pt": _bytes_size_dict(len(decoder_mlps_bytes)),
                "manifest_json": _bytes_size_dict(len(manifest_bytes)),
                "all_mlps_pt_combined": _bytes_size_dict(len(mlp_h_bytes) + len(decoder_mlps_bytes)),
                "uncompressed_package_total": _bytes_size_dict(uncompressed_pkg_bytes),
            },
            "zip_members": zip_members,
            "final_zip": _bytes_size_dict(zip_file_bytes),
            "bits_per_splat": {
                "geometry": float(len(geometry_bytes) * 8) / float(num_pts),
                "feature": float(len(feature_bytes) * 8) / float(num_pts),
                "scaling": float(len(scaling_bytes) * 8) / float(num_pts),
                **(
                    {"rotation": float(len(rotation_bytes) * 8) / float(num_pts)}
                    if rotation_bytes is not None
                    else {}
                ),
                "hash": float(len(hash_bytes) * 8) / float(num_pts),
                "mlp_h": float(len(mlp_h_bytes) * 8) / float(num_pts),
                "decoder_mlps": float(len(decoder_mlps_bytes) * 8) / float(num_pts),
                "manifest": float(len(manifest_bytes) * 8) / float(num_pts),
                "uncompressed_total": float(uncompressed_pkg_bytes * 8) / float(num_pts),
                "final_zip_total": float(zip_file_bytes * 8) / float(num_pts),
            },
        }

        timings = {
            "geometry_encode_ms": float(geometry_encode_ms),
            "hash_and_mlp_export_ms": float(hash_and_mlp_export_ms),
            "context_predict_ms": float(context_predict_ms),
            "feature_encode_ms": float(feature_encode_ms),
            "scaling_encode_ms": float(scaling_encode_ms),
            **({"rotation_encode_ms": float(rotation_encode_ms)} if use_explicit_rotation else {}),
            "zip_write_ms": float(zip_write_ms),
            "total_core_encode_ms": float(total_core_encode_ms),
            "total_encode_with_io_ms": float(total_encode_with_io_ms),
        }

        export_result: Dict[str, Any] = {
            "zip_path": abs_zip,
            "mlp_dtype": str(mlp_dtype),
            "snapshot_info": snapshot_info,
            "manifest": manifest,
            "geometry_stats": geo_enc.stats.to_dict(),
            "feature_stats": feature_stats,
            "scaling_stats": scaling_stats,
            "nll_summary": {
                "rate_loss_bits_per_splat": float(nll["rate_loss"].item()),
                "rate_f_bits_per_splat": float(nll["rate_f"].item()),
                "rate_s_bits_per_splat": float(nll["rate_s"].item()),
                **(
                    {
                        "rate_r_bits_per_splat": float(nll["rate_r"].item()),
                        "rotation_nll_estimated_bits": rotation_nll_total_bits,
                    }
                    if nll.get("rate_r") is not None
                    else {}
                ),
                "feature_nll_estimated_bits": feature_nll_total_bits,
                "scaling_nll_estimated_bits": scaling_nll_total_bits,
                "total_nll_estimated_bits": (
                    feature_nll_total_bits + scaling_nll_total_bits + rotation_nll_total_bits
                ),
                "lower_bound_stats": nll["lower_bound_stats"],
                "eq7_diagnostic": nll["eq7_diagnostic"],
            },
            "size_breakdown": size_breakdown,
            "timings": timings,
            # Encoder references for lossless/precision Round-trip audit
            "voxel_indices": geo_dec.voxel_indices.detach(),
            "morton_codes": geo_dec.morton_codes.detach(),
            "xyz": canonical_xyz.detach(),
            "octree_code": geo_dec.octree_code.detach(),
            "aabb": geo_dec.aabb,
            "binary_hash_weights": torch.empty((0,), dtype=torch.float32, device=device),
            "feature_symbols": feature_symbols.detach(),
            "scaling_symbols": scaling_symbols.detach(),
            "quantized_feature": quantized_feature.detach(),
            "quantized_log_scaling": quantized_log_scaling.detach(),
            "effective_scaling_controller": effective_scaling.detach(),
            "entropy_params": ep,
            "restored_decoder_mlps": restored_decoder_mlps,
            "serialize_meta": {"entropy": ser_meta, "decoder_mlps": dec_mlp_meta},
        }
        if use_explicit_rotation:
            assert rotation_symbols is not None and quantized_rotation is not None
            export_result["rotation_stats"] = rotation_stats
            export_result["rotation_symbols"] = rotation_symbols.detach()
            export_result["quantized_rotation"] = quantized_rotation.detach()
        return export_result
    finally:
        model.attribute_decoder.train(was_decoder_training)
        model.entropy_context.train(was_ctx_training)


def build_inference_smol_model_from_decoded(
    geo_dec: Any,
    quantized_feature: torch.Tensor,
    quantized_log_scaling: torch.Tensor,
    restored_decoder_mlps: SmolAttributeDecoder,
    restored_entropy_context: SmolEntropyContextModel,
    device: Union[str, torch.device] = "cuda",
    positional_encoding: str = "octree",
    scale_param_mode: str = DEFAULT_SCALE_PARAM_MODE,
    quantized_rotation: Optional[torch.Tensor] = None,
) -> SmolGaussianModel:
    """Construct a standalone inference-only SmolGaussianModel strictly from decoded artifacts."""
    target_dev = torch.device(device)
    cfg = restored_decoder_mlps.get_config()
    resolved_scale_mode = validate_scale_param_mode(scale_param_mode)
    use_explicit_rotation = not bool(cfg.get("use_mlp_rotation", True))
    explicit_rotation_mode = str(cfg.get("explicit_rotation_mode", "quat"))
    model = SmolGaussianModel(
        feat_dim=int(cfg["feature_dim"]),
        octree_depth=int(cfg["octree_depth"]),
        octree_embedding_dim=int(cfg["octree_embedding_dim"]),
        mlp_hidden_dim=int(cfg["attribute_hidden_dim"]),
        octree_hidden_dim=int(cfg["octree_hidden_dim"]),
        mlp_num_layers=int(cfg["mlp_num_layers"]),
        positional_encoding=positional_encoding,
        aabb_update_mode="frozen",
        octree_input_centered=bool(cfg.get("octree_input_centered", False)),
        mlp_oct_activation=str(cfg.get("mlp_oct_activation", "relu")),
        mlp_oct_leaky_slope=float(cfg.get("mlp_oct_leaky_slope", 0.01)),
        use_mlp_scaling=bool(cfg.get("use_mlp_scaling", True)),
        use_explicit_rotation=use_explicit_rotation,
        rotation_param_mode=explicit_rotation_mode,
        scale_param_mode=resolved_scale_mode,
        device=str(target_dev),
    )
    model._xyz = torch.nn.Parameter(
        geo_dec.quantized_xyz.to(device=target_dev, dtype=torch.float32).contiguous(),
        requires_grad=False,
    )
    model._feature = torch.nn.Parameter(
        quantized_feature.to(device=target_dev, dtype=torch.float32).contiguous(),
        requires_grad=False,
    )
    model._scaling_controller = torch.nn.Parameter(
        quantized_log_scaling.to(device=target_dev, dtype=torch.float32).contiguous(),
        requires_grad=False,
    )
    if use_explicit_rotation:
        if quantized_rotation is None:
            raise ValueError(
                "quantized_rotation must be provided when decoder has use_mlp_rotation=False."
            )
        model._explicit_rotation = torch.nn.Parameter(
            quantized_rotation.to(device=target_dev, dtype=torch.float32).contiguous(),
            requires_grad=False,
        )
    else:
        model._explicit_rotation = None
    model._aabb = geo_dec.aabb.to(device=target_dev, dtype=torch.float32)
    model.attribute_decoder = restored_decoder_mlps.to(device=target_dev, dtype=torch.float32)
    model.attribute_decoder.eval()
    model.entropy_context = restored_entropy_context
    model.entropy_context.eval()
    model.geometry_committed = True
    model.xyz_frozen = True
    model._geometry_cache_valid = True
    model._committed_voxel_indices = geo_dec.voxel_indices.to(device=target_dev).contiguous()
    model._committed_morton_codes = geo_dec.morton_codes.to(device=target_dev).contiguous()
    model._committed_octree_code = geo_dec.octree_code.to(
        device=target_dev, dtype=torch.float32
    ).contiguous()
    model.init_adc_state(int(geo_dec.num_splats))
    model.eval()
    return model


@torch.no_grad()
def decode_smol_package(
    zip_path: str,
    device: Union[str, torch.device] = "cuda",
    verify_integrity: bool = True,
    return_int_cdf_hashes: bool = True,
) -> Dict[str, Any]:
    """Independently decode a `.zip` Smol-GS package following Step 6.9 Req 7 order (A -> J)."""
    target_dev = torch.device(device)
    t_all0 = time.perf_counter()

    # Step A: Open ZIP, parse manifest.json, validate members, lengths, and SHA-256 checksums
    t_zip0 = time.perf_counter()
    if not os.path.isfile(zip_path):
        raise FileNotFoundError(f"Package ZIP not found: {zip_path}")

    blobs: Dict[str, bytes] = {}
    allowed_files = set(ALL_ARCHIVE_FILES) | set(OPTIONAL_ARCHIVE_PAYLOAD_FILES)
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        names = set(zf.namelist())
        missing = [f for f in ALL_ARCHIVE_FILES if f not in names]
        if missing:
            raise ValueError(f"Package ZIP missing required files: {missing}.")
        extra = sorted(names - allowed_files)
        if extra:
            raise ValueError(f"Package ZIP contains unexpected extra files: {extra}.")
        for fname in sorted(names):
            blobs[fname] = zf.read(fname)

    manifest = json.loads(blobs["manifest.json"].decode("utf-8"))
    if manifest.get("format_name") != SMOL_PACKAGE_FORMAT_NAME:
        raise ValueError(f"Invalid manifest format_name: {manifest.get('format_name')!r}.")
    if int(manifest.get("model_format_version", -1)) != SMOL_PACKAGE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported model_format_version {manifest.get('model_format_version')!r}."
        )
    if manifest.get("scale_domain") != "log":
        raise ValueError(f"Expected scale_domain='log', got {manifest.get('scale_domain')!r}.")

    rot_dim = int(manifest.get("rotation_dim", 0))
    if rot_dim > 0 and "rotations.smolac" not in blobs:
        raise ValueError("Package manifest declares rotation_dim > 0 but 'rotations.smolac' is missing.")
    payload_files_expected = list(ARCHIVE_PAYLOAD_FILES) + (
        ["rotations.smolac"] if "rotations.smolac" in blobs else []
    )
    files_meta = manifest.get("files") or {}
    if verify_integrity:
        for fname in payload_files_expected:
            entry = files_meta.get(fname)
            if not isinstance(entry, dict):
                raise ValueError(f"Manifest missing integrity record for {fname}.")
            raw = blobs[fname]
            if len(raw) != int(entry["size_bytes"]):
                raise ValueError(
                    f"Size mismatch for {fname}: got {len(raw)}, expected {entry['size_bytes']}."
                )
            got_sha = _sha256_hex(raw)
            if got_sha != str(entry["sha256"]):
                raise ValueError(
                    f"SHA-256 mismatch for {fname}: got {got_sha}, expected {entry['sha256']}."
                )
    zip_read_and_verify_ms = (time.perf_counter() - t_zip0) * 1000.0

    num_pts = int(manifest["num_gaussians"])
    feat_dim = int(manifest["feat_dim"])
    scaling_dim = int(manifest.get("scaling_dim", 3))
    expected_depth = int(manifest["octree_depth"])
    chunk_info = manifest["chunk_info"]
    context_batch_size = int(chunk_info["context_batch_size"])
    max_cdf_bytes = int(chunk_info["max_cdf_bytes"])

    # Step B & C: Decode Geometry Bitstream -> voxel_indices, morton_codes, quantized_xyz, octree_code
    _sync_if_cuda(target_dev)
    t_geo0 = time.perf_counter()
    geo_dec = decode_geometry_bytes(blobs["geometry.smolgeo"], device=target_dev)
    if int(geo_dec.num_splats) != num_pts or int(geo_dec.depth) != expected_depth:
        raise ValueError(
            f"Geometry header mismatch: got N={geo_dec.num_splats}, R={geo_dec.depth}; "
            f"manifest says N={num_pts}, R={expected_depth}."
        )
    canonical_xyz = geo_dec.quantized_xyz.to(device=target_dev, dtype=torch.float32).contiguous()
    _sync_if_cuda(target_dev)
    geometry_decode_ms = (time.perf_counter() - t_geo0) * 1000.0

    # Step D, E, F: Restore Binary Hash Grid & MLP_h -> recompute Mean, Std, Step
    _sync_if_cuda(target_dev)
    t_ctx0 = time.perf_counter()
    from utils.smol_entropy_model import SmolEntropyContextConfig

    prob_cfg_raw = manifest["probability_model_config"]
    ctx_cfg_dict: Dict[str, Any] = {
        "mlp_config": prob_cfg_raw["mlp_h"],
    }
    if "context_mode" in prob_cfg_raw:
        ctx_cfg_dict["context_mode"] = str(prob_cfg_raw["context_mode"])
    if "pos_hidden_dim" in prob_cfg_raw:
        ctx_cfg_dict["pos_hidden_dim"] = int(prob_cfg_raw["pos_hidden_dim"])
    if "knn_k" in prob_cfg_raw:
        ctx_cfg_dict["knn_k"] = int(prob_cfg_raw["knn_k"])
    if "morton_window" in prob_cfg_raw:
        ctx_cfg_dict["morton_window"] = int(prob_cfg_raw["morton_window"])
    if "cross_k" in prob_cfg_raw:
        ctx_cfg_dict["cross_k"] = int(prob_cfg_raw["cross_k"])
    if "cross_attn_mode" in prob_cfg_raw:
        ctx_cfg_dict["cross_attn_mode"] = str(prob_cfg_raw["cross_attn_mode"])
    if "hier_feature_context" in prob_cfg_raw:
        ctx_cfg_dict["hier_feature_context"] = bool(prob_cfg_raw["hier_feature_context"])
    if "hier_detach_ref_feat" in prob_cfg_raw:
        ctx_cfg_dict["hier_detach_ref_feat"] = bool(prob_cfg_raw["hier_detach_ref_feat"])
    if "hier_local_rot_frame" in prob_cfg_raw:
        ctx_cfg_dict["hier_local_rot_frame"] = bool(prob_cfg_raw["hier_local_rot_frame"])
    ctx_cfg = SmolEntropyContextConfig.from_dict(ctx_cfg_dict)
    ser_ctx, ctx_ser_meta = _build_entropy_context_from_serialized(
        hash_bytes=blobs["hash.smolhash"],
        mlp_h_bytes=blobs["mlp_h.pt"],
        context_config=ctx_cfg,
        device=target_dev,
    )
    decoded_scale_mode = validate_scale_param_mode(
        manifest.get("scale_param_mode", DEFAULT_SCALE_PARAM_MODE)
    )
    if ser_ctx.is_hierarchical_causal:
        hier_dec_res = decode_hier_geom_streams(
            ser_ctx=ser_ctx,
            canonical_xyz=canonical_xyz,
            scaling_bytes=blobs["scales.smolac"],
            rotation_bytes=(blobs["rotations.smolac"] if rot_dim > 0 else None),
            feature_bytes=(blobs["features.smolac"] if ser_ctx.has_hierarchical_feature else None),
            aabb=geo_dec.aabb,
            morton_codes=geo_dec.morton_codes,
            context_batch_size=context_batch_size,
            max_cdf_bytes=max_cdf_bytes,
            return_int_cdf_hashes=bool(return_int_cdf_hashes),
        )
        ep = hier_dec_res["entropy_params"]
        _sync_if_cuda(target_dev)
        context_reconstruct_ms = (time.perf_counter() - t_ctx0) * 1000.0

        _sync_if_cuda(target_dev)
        t_attr0 = time.perf_counter()
        scaling_symbols = hier_dec_res["scaling_symbols"]
        quantized_log_scaling = hier_dec_res["quantized_log_scaling"]
        scaling_decode_stats = hier_dec_res["scaling_decode_stats"]
        rotation_symbols = hier_dec_res["rotation_symbols"]
        quantized_rotation = hier_dec_res["quantized_rotation"]
        rotation_decode_stats = hier_dec_res["rotation_decode_stats"]
        if hier_dec_res.get("quantized_feature") is not None:
            feature_symbols = hier_dec_res["feature_symbols"]
            quantized_feature = hier_dec_res["quantized_feature"]
            feature_decode_stats = hier_dec_res["feature_decode_stats"]
        else:
            feature_symbols, quantized_feature, feature_decode_stats = decode_attributes(
                payload=blobs["features.smolac"],
                mean=ep.feature_mean,
                std=ep.feature_std,
                step=ep.feature_step,
                expected_shape=(num_pts, feat_dim),
                max_cdf_bytes=max_cdf_bytes,
                return_int_cdf_hashes=bool(return_int_cdf_hashes),
                mean2=ep.feature_mean2,
                std2=ep.feature_std2,
                weight1=ep.feature_weight1,
            )
    else:
        ep = ser_ctx.predict_entropy_parameters(
            xyz=canonical_xyz,
            mode="decode",
            detach_coords=True,
            chunk_size=context_batch_size,
            aabb=geo_dec.aabb,
            morton_codes=geo_dec.morton_codes,
        )
        _sync_if_cuda(target_dev)
        context_reconstruct_ms = (time.perf_counter() - t_ctx0) * 1000.0

        # Step G & H: Decode scales, optional rotations, and features
        _sync_if_cuda(target_dev)
        t_attr0 = time.perf_counter()
        scaling_symbols, quantized_log_scaling, scaling_decode_stats = decode_attributes(
            payload=blobs["scales.smolac"],
            mean=ep.scaling_mean,
            std=ep.scaling_std,
            step=ep.scaling_step,
            expected_shape=(num_pts, scaling_dim),
            max_cdf_bytes=max_cdf_bytes,
            return_int_cdf_hashes=bool(return_int_cdf_hashes),
            mean2=ep.scaling_mean2,
            std2=ep.scaling_std2,
            weight1=ep.scaling_weight1,
        )
        rotation_symbols = None
        quantized_rotation = None
        rotation_decode_stats = None
        if rot_dim > 0:
            if ep.rotation_mean is None or ep.rotation_std is None or ep.rotation_step is None:
                raise RuntimeError("Decoded entropy context missing rotation predictions for rotations.smolac.")
            rotation_symbols, quantized_rotation, rotation_decode_stats = decode_attributes(
                payload=blobs["rotations.smolac"],
                mean=ep.rotation_mean,
                std=ep.rotation_std,
                step=ep.rotation_step,
                expected_shape=(num_pts, rot_dim),
                max_cdf_bytes=max_cdf_bytes,
                return_int_cdf_hashes=bool(return_int_cdf_hashes),
                mean2=ep.rotation_mean2,
                std2=ep.rotation_std2,
                weight1=ep.rotation_weight1,
            )
        feature_symbols, quantized_feature, feature_decode_stats = decode_attributes(
            payload=blobs["features.smolac"],
            mean=ep.feature_mean,
            std=ep.feature_std,
            step=ep.feature_step,
            expected_shape=(num_pts, feat_dim),
            max_cdf_bytes=max_cdf_bytes,
            return_int_cdf_hashes=bool(return_int_cdf_hashes),
            mean2=ep.feature_mean2,
            std2=ep.feature_std2,
            weight1=ep.feature_weight1,
        )
    effective_scaling = activate_quantized_scaling_controller(
        quantized_log_scaling,
        check_finite=True,
        scale_param_mode=decoded_scale_mode,
        clamp_deltas_nonneg=True,
    )
    _sync_if_cuda(target_dev)
    attribute_decode_ms = (time.perf_counter() - t_attr0) * 1000.0

    # Step I & J: Load rendering MLPs & build standalone inference SmolGaussianModel
    _sync_if_cuda(target_dev)
    t_load0 = time.perf_counter()
    restored_decoder_mlps, dec_mlp_meta = deserialize_decoder_mlps(
        blobs["decoder_mlps.pt"], device=target_dev
    )
    if restored_decoder_mlps.get_config() != manifest["network_architecture"]["attribute_decoder"]:
        raise ValueError("Deserialized attribute_decoder architecture mismatches manifest.")

    pe_mode = str(
        manifest.get("pos_encoding_mode", manifest.get("positional_encoding", "octree"))
    )
    model = build_inference_smol_model_from_decoded(
        geo_dec=geo_dec,
        quantized_feature=quantized_feature,
        quantized_log_scaling=quantized_log_scaling,
        restored_decoder_mlps=restored_decoder_mlps,
        restored_entropy_context=ser_ctx,
        device=target_dev,
        positional_encoding=pe_mode,
        scale_param_mode=decoded_scale_mode,
        quantized_rotation=quantized_rotation,
    )
    _sync_if_cuda(target_dev)
    model_load_ms = (time.perf_counter() - t_load0) * 1000.0
    total_decode_ms = (time.perf_counter() - t_all0) * 1000.0

    peak_cpu_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    peak_gpu_mem_bytes = (
        int(torch.cuda.max_memory_allocated(target_dev))
        if target_dev.type == "cuda" and torch.cuda.is_available()
        else 0
    )

    decode_result: Dict[str, Any] = {
        "zip_path": os.path.abspath(zip_path),
        "manifest": manifest,
        "model": model,
        "geometry": geo_dec,
        "voxel_indices": geo_dec.voxel_indices,
        "morton_codes": geo_dec.morton_codes,
        "xyz": canonical_xyz,
        "octree_code": geo_dec.octree_code,
        "binary_hash_weights": torch.empty((0,), dtype=torch.float32, device=target_dev),
        "feature_symbols": feature_symbols,
        "scaling_symbols": scaling_symbols,
        "quantized_feature": quantized_feature,
        "quantized_log_scaling": quantized_log_scaling,
        "effective_scaling_controller": effective_scaling,
        "entropy_params": ep,
        "feature_decode_stats": feature_decode_stats,
        "scaling_decode_stats": scaling_decode_stats,
        "serialize_meta": {"entropy": ctx_ser_meta, "decoder_mlps": dec_mlp_meta},
        "timings": {
            "zip_read_and_verify_ms": float(zip_read_and_verify_ms),
            "geometry_decode_ms": float(geometry_decode_ms),
            "context_reconstruct_ms": float(context_reconstruct_ms),
            "attribute_decode_ms": float(attribute_decode_ms),
            "model_load_ms": float(model_load_ms),
            "total_core_decode_ms": float(
                geometry_decode_ms + context_reconstruct_ms + attribute_decode_ms + model_load_ms
            ),
            "total_decode_ms": float(total_decode_ms),
        },
        "memory": {
            "process_peak_cpu_rss_mb": peak_cpu_rss_mb,
            "peak_gpu_allocated_bytes": peak_gpu_mem_bytes,
            "peak_gpu_allocated_mb": float(peak_gpu_mem_bytes) / (1024.0 * 1024.0),
        },
    }
    if rot_dim > 0:
        decode_result["rotation_symbols"] = rotation_symbols
        decode_result["quantized_rotation"] = quantized_rotation
        decode_result["rotation_decode_stats"] = rotation_decode_stats
    return decode_result


def _tensor_diff_summary(ref: torch.Tensor, got: torch.Tensor) -> Dict[str, Any]:
    diff = (got.detach().float() - ref.detach().float()).abs()
    return {
        "max_abs_diff": float(diff.max().item()) if diff.numel() > 0 else 0.0,
        "mae": float(diff.mean().item()) if diff.numel() > 0 else 0.0,
        "exact_match": bool(torch.equal(ref.detach(), got.detach())),
    }


@torch.no_grad()
def compare_encoder_snapshot_vs_decoded_model(
    enc_out: Dict[str, Any],
    dec_out: Dict[str, Any],
    test_cams: Sequence[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    use_prefilter: bool = True,
    max_render_views: Optional[int] = None,
) -> Dict[str, Any]:
    """Compare ALL 13 Req 8 Round-trip targets between encoder reference & decoded standalone model."""
    dec_model: SmolGaussianModel = dec_out["model"]

    # Build a lightweight encoder reference SmolGaussianModel using the matched-precision
    # decoder MLPs, quantized attributes, and encoded geometry so decode_abstract_gaussians
    # runs on the exact same camera sequence.
    enc_ref_model = build_inference_smol_model_from_decoded(
        geo_dec=type(
            "_GeoProxy",
            (),
            {
                "quantized_xyz": enc_out["xyz"],
                "aabb": enc_out["aabb"],
                "voxel_indices": enc_out["voxel_indices"],
                "morton_codes": enc_out["morton_codes"],
                "octree_code": enc_out["octree_code"],
                "num_splats": int(enc_out["xyz"].shape[0]),
            },
        )(),
        quantized_feature=enc_out["quantized_feature"],
        quantized_log_scaling=enc_out["quantized_log_scaling"],
        restored_decoder_mlps=enc_out["restored_decoder_mlps"],
        restored_entropy_context=dec_model.entropy_context,
        device=enc_out["xyz"].device,
        positional_encoding=dec_model.pos_encoding_mode,
        scale_param_mode=dec_model.scale_param_mode,
        quantized_rotation=enc_out.get("quantized_rotation"),
    )

    f_cdf_ok = (
        enc_out["feature_stats"].int_cdf_hashes
        == dec_out["feature_decode_stats"].int_cdf_hashes
    )
    s_cdf_ok = (
        enc_out["scaling_stats"].int_cdf_hashes
        == dec_out["scaling_decode_stats"].int_cdf_hashes
    )

    # Octree embedding over all canonical points (camera-independent)
    enc_oct_emb = enc_ref_model.attribute_decoder.encode_octree_code(enc_ref_model._committed_octree_code)
    dec_oct_emb = dec_model.attribute_decoder.encode_octree_code(dec_model._committed_octree_code)

    views = list(test_cams[:max_render_views]) if max_render_views is not None else list(test_cams)
    max_color_diff = 0.0
    max_opacity_diff = 0.0
    max_scale_diff = 0.0
    max_rot_diff = 0.0
    max_img_diff = 0.0
    mean_img_mae_acc = 0.0

    for cam in views:
        enc_dec_attrs = decode_abstract_gaussians(
            viewpoint_camera=cam,
            pc=enc_ref_model,
            validate_inputs=False,
        )
        dec_dec_attrs = decode_abstract_gaussians(
            viewpoint_camera=cam,
            pc=dec_model,
            validate_inputs=False,
        )
        max_color_diff = max(
            max_color_diff,
            float((enc_dec_attrs["colors"] - dec_dec_attrs["colors"]).abs().max().item()),
        )
        max_opacity_diff = max(
            max_opacity_diff,
            float((enc_dec_attrs["opacity"] - dec_dec_attrs["opacity"]).abs().max().item()),
        )
        max_scale_diff = max(
            max_scale_diff,
            float((enc_dec_attrs["scales"] - dec_dec_attrs["scales"]).abs().max().item()),
        )
        max_rot_diff = max(
            max_rot_diff,
            float((enc_dec_attrs["rotations"] - dec_dec_attrs["rotations"]).abs().max().item()),
        )

        enc_render = render_smol(
            viewpoint_camera=cam,
            pc=enc_ref_model,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
        )["render"]
        dec_render = render_smol(
            viewpoint_camera=cam,
            pc=dec_model,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
        )["render"]
        img_diff = (enc_render - dec_render).abs()
        max_img_diff = max(max_img_diff, float(img_diff.max().item()))
        mean_img_mae_acc += float(img_diff.mean().item())

    return {
        "matched_mlp_dtype": str(enc_out["mlp_dtype"]),
        "num_views_checked": len(views),
        "integer_voxel_coordinates_exact": bool(
            torch.equal(enc_out["voxel_indices"], dec_out["voxel_indices"])
        ),
        "morton_codes_exact": bool(
            torch.equal(enc_out["morton_codes"], dec_out["morton_codes"])
        ),
        "binary_hash_weights_exact": bool(
            torch.equal(enc_out["binary_hash_weights"], dec_out["binary_hash_weights"])
        ),
        "feature_symbols_exact": bool(
            torch.equal(enc_out["feature_symbols"], dec_out["feature_symbols"])
        ),
        "scaling_symbols_exact": bool(
            torch.equal(enc_out["scaling_symbols"], dec_out["scaling_symbols"])
        ),
        "feature_int_cdf_exact": bool(f_cdf_ok),
        "scaling_int_cdf_exact": bool(s_cdf_ok),
        "quantized_xyz": _tensor_diff_summary(enc_out["xyz"], dec_out["xyz"]),
        "quantized_feature": _tensor_diff_summary(
            enc_out["quantized_feature"], dec_out["quantized_feature"]
        ),
        "quantized_log_scaling": _tensor_diff_summary(
            enc_out["quantized_log_scaling"], dec_out["quantized_log_scaling"]
        ),
        "effective_scaling_controller": _tensor_diff_summary(
            enc_out["effective_scaling_controller"], dec_out["effective_scaling_controller"]
        ),
        "octree_embedding": _tensor_diff_summary(enc_oct_emb, dec_oct_emb),
        "predicted_color_max_abs_diff": max_color_diff,
        "predicted_opacity_max_abs_diff": max_opacity_diff,
        "predicted_scale_max_abs_diff": max_scale_diff,
        "predicted_rotation_max_abs_diff": max_rot_diff,
        "rendered_image_max_abs_diff": max_img_diff,
        "rendered_image_mean_mae": mean_img_mae_acc / float(max(1, len(views))),
        **(
            {
                "rotation_symbols_exact": bool(
                    torch.equal(enc_out["rotation_symbols"], dec_out["rotation_symbols"])
                ),
                "rotation_int_cdf_exact": bool(
                    enc_out["rotation_stats"].int_cdf_hashes
                    == dec_out["rotation_decode_stats"].int_cdf_hashes
                ),
                "quantized_rotation": _tensor_diff_summary(
                    enc_out["quantized_rotation"], dec_out["quantized_rotation"]
                ),
            }
            if dec_model.use_explicit_rotation
            else {}
        ),
    }


@torch.no_grad()
def evaluate_decoded_model_quality_and_fps(
    model: SmolGaussianModel,
    test_cams: Sequence[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    use_prefilter: bool = True,
    lpips_fn: Optional[Any] = None,
    fps_repeats: int = 3,
    save_renders_dir: Optional[str] = None,
    save_render_count: int = 0,
    eval_protocol: str = "both",
) -> Dict[str, Any]:
    """Evaluate a standalone decoded SmolGaussianModel on test views and benchmark CUDA FPS."""
    if eval_protocol not in ("float32", "png_uint8", "both"):
        raise ValueError(
            f"Unsupported eval_protocol {eval_protocol!r}; expected 'float32', 'png_uint8', or 'both'."
        )
    from utils.eval_metrics import compute_view_metrics

    num_views = len(test_cams)
    if num_views == 0:
        raise ValueError("test_cams cannot be empty.")

    if lpips_fn is None:
        import lpips as lpips_pkg

        lpips_fn = lpips_pkg.LPIPS(net="vgg").to(device=model.device).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)

    psnr_vals: List[float] = []
    ssim_vals: List[float] = []
    lpips_vals: List[float] = []
    png_psnr_vals: List[float] = []
    png_ssim_vals: List[float] = []
    png_lpips_vals: List[float] = []
    saved_images: List[Dict[str, Any]] = []

    if save_renders_dir is not None and save_render_count != 0:
        os.makedirs(save_renders_dir, exist_ok=True)
        if save_render_count < 0:
            save_indices = set(range(num_views))
        else:
            stride = max(1, num_views // int(save_render_count))
            save_indices = set(range(0, num_views, stride)[: int(save_render_count)])
    else:
        save_indices = set()

    for idx, cam in enumerate(test_cams):
        render_pkg = render_smol(
            viewpoint_camera=cam,
            pc=model,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
        )
        rendered = torch.clamp(render_pkg["render"], 0.0, 1.0)
        gt = torch.clamp(cam.original_image.to(device=rendered.device, dtype=torch.float32), 0.0, 1.0)

        if eval_protocol in ("float32", "both"):
            m_f32 = compute_view_metrics(rendered, gt, lpips_fn=lpips_fn, quantize_uint8=False)
        else:
            m_f32 = None

        if eval_protocol in ("png_uint8", "both"):
            m_u8 = compute_view_metrics(rendered, gt, lpips_fn=lpips_fn, quantize_uint8=True)
            png_psnr_vals.append(m_u8["psnr"])
            png_ssim_vals.append(m_u8["ssim"])
            png_lpips_vals.append(m_u8["lpips"])
        else:
            m_u8 = None

        primary = m_f32 if m_f32 is not None else m_u8
        assert primary is not None
        p_val = primary["psnr"]
        s_val = primary["ssim"]
        l_val = primary["lpips"]
        psnr_vals.append(p_val)
        ssim_vals.append(s_val)
        lpips_vals.append(l_val)

        if idx in save_indices and save_renders_dir is not None:
            cam_name = str(getattr(cam, "image_name", f"view_{idx:03d}")).replace("/", "_")
            pred_np = (rendered.permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            gt_np = (gt.permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            side_np = np.concatenate([gt_np, pred_np], axis=1)
            pred_path = os.path.join(save_renders_dir, f"view{idx:03d}_{cam_name}_pred.png")
            cmp_path = os.path.join(save_renders_dir, f"view{idx:03d}_{cam_name}_gt_vs_pred.png")
            Image.fromarray(pred_np).save(pred_path)
            Image.fromarray(side_np).save(cmp_path)
            saved_images.append(
                {
                    "view_index": int(idx),
                    "image_name": str(getattr(cam, "image_name", f"view_{idx:03d}")),
                    "psnr": p_val,
                    "ssim": s_val,
                    "lpips": l_val,
                    "height": int(pred_np.shape[0]),
                    "width": int(pred_np.shape[1]),
                    "pred_path": os.path.abspath(pred_path),
                    "gt_vs_pred_path": os.path.abspath(cmp_path),
                }
            )

    # Warmup & CUDA-synchronized FPS benchmark (pure forward render over test cameras)
    _ = render_smol(
        viewpoint_camera=test_cams[0],
        pc=model,
        pipe=pipe,
        bg_color=bg_color,
        use_prefilter=bool(use_prefilter),
    )
    _sync_if_cuda(model.device)
    t_fps0 = time.perf_counter()
    total_frames = 0
    for _ in range(max(1, int(fps_repeats))):
        for cam in test_cams:
            _ = render_smol(
                viewpoint_camera=cam,
                pc=model,
                pipe=pipe,
                bg_color=bg_color,
                use_prefilter=bool(use_prefilter),
            )
            total_frames += 1
    _sync_if_cuda(model.device)
    render_elapsed_s = time.perf_counter() - t_fps0
    fps = float(total_frames) / float(max(render_elapsed_s, 1e-12))

    res_dict: Dict[str, Any] = {
        "num_views": int(num_views),
        "num_gaussians": int(model.num_gaussians),
        "eval_protocol": str(eval_protocol),
        "psnr": float(sum(psnr_vals) / num_views),
        "ssim": float(sum(ssim_vals) / num_views),
        "lpips": float(sum(lpips_vals) / num_views),
        "rendering_fps": float(fps),
        "render_benchmark_frames": int(total_frames),
        "render_benchmark_seconds": float(render_elapsed_s),
        "per_view_metrics": [
            {
                "view_index": int(i),
                "image_name": str(getattr(test_cams[i], "image_name", f"view_{i:03d}")),
                "psnr": psnr_vals[i],
                "ssim": ssim_vals[i],
                "lpips": lpips_vals[i],
            }
            for i in range(num_views)
        ],
        "saved_images": saved_images,
    }
    if png_psnr_vals:
        res_dict["png_uint8_metrics"] = {
            "psnr": float(sum(png_psnr_vals) / num_views),
            "ssim": float(sum(png_ssim_vals) / num_views),
            "lpips": float(sum(png_lpips_vals) / num_views),
        }
    return res_dict


def _eval_zip_cli(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Standalone independent-process Smol-GS .zip exporter, decoder & test-set evaluator."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-zip", help="Export a Stage 5 .pth checkpoint to a standalone .zip.")
    p_exp.add_argument("--ckpt", required=True, help="Path to Stage 5 committed .pth checkpoint.")
    p_exp.add_argument("--out-zip", required=True, help="Destination .zip archive path.")
    p_exp.add_argument("--mlp-dtype", choices=list(SUPPORTED_PACKAGE_MLP_DTYPES), default="float16")
    p_exp.add_argument("--context-batch-size", type=int, default=DEFAULT_CONTEXT_BATCH_SIZE)
    p_exp.add_argument("--cuda-chunk-size", type=int, default=DEFAULT_CUDA_CHUNK_SIZE)
    p_exp.add_argument("--max-cdf-bytes", type=int, default=DEFAULT_MAX_CDF_BYTES)
    p_exp.add_argument("--out-json", default=None, help="Optional JSON summary output path.")
    p_exp.add_argument("--device", default="cuda")

    p_eval = sub.add_parser("eval-zip", help="Decode a .zip package and evaluate on test views.")
    p_eval.add_argument("--zip-path", required=True, help="Path to compressed Smol-GS .zip archive.")
    p_eval.add_argument("--source-path", required=True, help="Dataset path (for test cameras & GT).")
    p_eval.add_argument("--resolution", type=int, default=-1, help="Dataset resolution scale.")
    p_eval.add_argument("--images", type=str, default="images", help="Images directory name.")
    p_eval.add_argument("--lod", type=int, default=0, help="LOD level.")
    p_eval.add_argument("--white_background", "--white-background", dest="white_background", action="store_true", default=False)
    p_eval.add_argument("--eval", dest="eval", action="store_true", default=True, help="Use dataset train/test split.")
    p_eval.add_argument("--no_eval", "--no-eval", dest="eval", action="store_false", help="Disable dataset train/test split.")
    p_eval.add_argument("--eval-protocol", choices=["float32", "png_uint8", "both"], default="both")
    p_eval.add_argument("--out-json", required=True, help="Output JSON report path.")
    p_eval.add_argument("--save-renders-dir", default=None, help="Directory to save decoded PNGs.")
    p_eval.add_argument("--save-render-count", type=int, default=4, help="Number of views to save (<0 saves all).")
    p_eval.add_argument("--fps-repeats", type=int, default=3, help="Repeats over test set for FPS.")
    p_eval.add_argument("--disable-prefilter", action="store_true")
    p_eval.add_argument("--device", default="cuda")

    p_dec = sub.add_parser("decode-only", help="Decode .zip in complete isolation (no dataset needed).")
    p_dec.add_argument("--zip-path", required=True)
    p_dec.add_argument("--out-json", required=True)
    p_dec.add_argument("--device", default="cuda")

    args = parser.parse_args(argv)
    dev = torch.device(args.device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    if args.cmd == "export-zip":
        ckpt_payload = torch.load(args.ckpt, map_location="cpu")
        if isinstance(ckpt_payload, dict) and ckpt_payload.get("format_name") == "smol_gs_stage_checkpoint":
            model_state = ckpt_payload["model_state"]
        else:
            model_state = ckpt_payload
        model = SmolGaussianModel(device=str(dev))
        model.restore(model_state, training_args=None)
        enc_out = export_smol_package(
            model=model,
            zip_path=args.out_zip,
            mlp_dtype=args.mlp_dtype,
            context_batch_size=int(args.context_batch_size),
            cuda_chunk_size=int(args.cuda_chunk_size),
            max_cdf_bytes=int(args.max_cdf_bytes),
            return_int_cdf_hashes=True,
        )
        summary = {
            "cmd": "export-zip",
            "ckpt": os.path.abspath(args.ckpt),
            "zip_path": enc_out["zip_path"],
            "mlp_dtype": enc_out["mlp_dtype"],
            "num_gaussians": int(enc_out["snapshot_info"]["num_gaussians"]),
            "size_breakdown": enc_out["size_breakdown"],
            "nll_summary": enc_out["nll_summary"],
            "timings": enc_out["timings"],
        }
        if args.out_json:
            out_dir = os.path.dirname(os.path.abspath(args.out_json))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, sort_keys=True)
                handle.write("\n")
        print(
            json.dumps(
                {
                    "cmd": "export-zip",
                    "zip_path": enc_out["zip_path"],
                    "final_zip_bytes": enc_out["size_breakdown"]["final_zip"]["bytes"],
                    "num_gaussians": int(enc_out["snapshot_info"]["num_gaussians"]),
                }
            )
        )
        return

    dec_out = decode_smol_package(
        zip_path=args.zip_path,
        device=dev,
        verify_integrity=True,
        return_int_cdf_hashes=True,
    )

    if args.cmd == "decode-only":
        payload = {
            "zip_path": dec_out["zip_path"],
            "manifest": dec_out["manifest"],
            "timings": dec_out["timings"],
            "memory": dec_out["memory"],
            "num_gaussians": int(dec_out["model"].num_gaussians),
            "feature_int_cdf_hashes": dec_out["feature_decode_stats"].int_cdf_hashes,
            "scaling_int_cdf_hashes": dec_out["scaling_decode_stats"].int_cdf_hashes,
            "xyz_checksum": _sha256_hex(dec_out["xyz"].cpu().numpy().tobytes()),
            "feature_symbols_checksum": _sha256_hex(dec_out["feature_symbols"].cpu().numpy().tobytes()),
            "scaling_symbols_checksum": _sha256_hex(dec_out["scaling_symbols"].cpu().numpy().tobytes()),
        }
    else:
        from arguments import ModelParams, PipelineParams
        from utils.camera_utils import cameraList_from_camInfos
        from utils.smol_stage_entry import _load_scene_info

        mp_parser = argparse.ArgumentParser()
        mp = ModelParams(mp_parser)
        pp = PipelineParams(mp_parser)
        raw_ds = [
            "--source_path",
            args.source_path,
            "--model_path",
            os.path.dirname(os.path.abspath(args.out_json)),
            "--resolution",
            str(int(args.resolution)),
            "--images",
            str(args.images),
            "--lod",
            str(int(args.lod)),
        ]
        if args.white_background:
            raw_ds.append("--white_background")
        if args.eval:
            raw_ds.append("--eval")
        else:
            raw_ds.append("--no_eval")
        parsed_ds = mp_parser.parse_args(raw_ds)
        dataset = mp.extract(parsed_ds)
        pipe = pp.extract(parsed_ds)
        scene_info = _load_scene_info(dataset)
        test_cams = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)
        bg = (1.0, 1.0, 1.0) if bool(dataset.white_background) else (0.0, 0.0, 0.0)
        bg_tensor = torch.tensor(bg, dtype=torch.float32, device=dev)

        eval_res = evaluate_decoded_model_quality_and_fps(
            model=dec_out["model"],
            test_cams=test_cams,
            pipe=pipe,
            bg_color=bg_tensor,
            use_prefilter=not bool(args.disable_prefilter),
            fps_repeats=int(args.fps_repeats),
            save_renders_dir=args.save_renders_dir,
            save_render_count=int(args.save_render_count),
            eval_protocol=str(args.eval_protocol),
        )
        peak_eval_gpu_bytes = (
            int(torch.cuda.max_memory_allocated(dev))
            if dev.type == "cuda" and torch.cuda.is_available()
            else 0
        )
        payload = {
            "zip_path": dec_out["zip_path"],
            "zip_bytes": int(os.path.getsize(args.zip_path)),
            "manifest": dec_out["manifest"],
            "decode_timings": dec_out["timings"],
            "decode_memory": dec_out["memory"],
            "peak_gpu_after_render_mb": float(peak_eval_gpu_bytes) / (1024.0 * 1024.0),
            "feature_int_cdf_hashes": dec_out["feature_decode_stats"].int_cdf_hashes,
            "scaling_int_cdf_hashes": dec_out["scaling_decode_stats"].int_cdf_hashes,
            "evaluation": eval_res,
        }

    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        json.dumps(
            {
                "cmd": args.cmd,
                "out_json": os.path.abspath(args.out_json),
                "total_decode_ms": float(dec_out["timings"]["total_decode_ms"]),
                "num_gaussians": int(dec_out["model"].num_gaussians),
            }
        )
    )


if __name__ == "__main__":
    _eval_zip_cli()
