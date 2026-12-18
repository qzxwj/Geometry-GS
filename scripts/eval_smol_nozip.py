"""Self-contained Smol-GS in-memory bitstream size & float16/hard-quantized evaluator (no .zip export).

Evaluates a committed Stage 5 Smol-GS checkpoint (`stage_ckpt_step35000.pth`) without writing
any `.zip` archive to disk:
  1. Encodes exact in-memory bitstreams: Octree+Huffman geometry, 1-bit binary hash grid,
     float16/float32 MLP_h, float16/float32 5 decoder MLPs, and arithmetic-coded quantized
     abstract features & log-scaling controllers.
  2. Reconstructs the exact serialized + hard-quantized inference model in memory.
  3. Evaluates test-set PSNR (float32 & uint8), SSIM (float32 & uint8), dual-protocol LPIPS
     (`inria_lpips_vgg` with `normalize=False` matching Smol-GS v3 / Inria 3DGS, and
     `lpips_vgg_norm_true` with `normalize=True`), CUDA-synchronized rendering FPS, entropy
     step statistics, and decoder MLP activation health (`mlp_oct` etc.).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lpips as lpips_pkg
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arguments import ModelParams, OptimizationParams, PipelineParams  # noqa: E402
from gaussian_renderer.smol_renderer import render_smol  # noqa: E402
from scene.dataset_readers import sceneLoadTypeCallbacks  # noqa: E402
from scene.smol_gaussian_model import SmolGaussianModel  # noqa: E402
from utils.camera_utils import cameraList_from_camInfos  # noqa: E402
from utils.eval_metrics import quantize_image_uint8  # noqa: E402
from utils.image_utils import psnr as compute_psnr  # noqa: E402
from utils.loss_utils import ssim as compute_ssim  # noqa: E402
from utils.smol_attribute_codec import (  # noqa: E402
    DEFAULT_CONTEXT_BATCH_SIZE,
    DEFAULT_CUDA_CHUNK_SIZE,
    DEFAULT_MAX_CDF_BYTES,
    MAX_ABS_SYMBOL,
    MAX_SYMBOL_SPAN,
    decode_attributes,
    decode_hier_geom_streams,
    encode_attributes,
    encode_hier_geom_streams,
    export_binary_hash,
    serialize_mlp_h_weights,
)
from utils.smol_octree_codec import decode_geometry_bytes, encode_morton_codes  # noqa: E402
from utils.smol_package_codec import (  # noqa: E402
    _build_entropy_context_from_serialized,
    build_inference_smol_model_from_decoded,
    deserialize_decoder_mlps,
    serialize_decoder_mlps,
    validate_final_encoding_snapshot,
)
from utils.smol_quantization import (  # noqa: E402
    activate_quantized_scaling_controller,
    compute_gaussian_nll_rate_loss,
    hard_quantization,
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _default_pipe() -> Any:
    parser = argparse.ArgumentParser(add_help=False)
    _ = ModelParams(parser)
    _ = OptimizationParams(parser)
    pp = PipelineParams(parser)
    return pp.extract(parser.parse_args([]))


def _load_test_cameras(
    source_path: str,
    images: str,
    resolution: int = 1,
    white_background: bool = False,
    lod: int = 0,
) -> List[Any]:
    parser = argparse.ArgumentParser(add_help=False)
    mp = ModelParams(parser)
    _ = OptimizationParams(parser)
    _ = PipelineParams(parser)
    cli = [
        "-s",
        os.path.abspath(source_path),
        "--images",
        str(images),
        "-r",
        str(int(resolution)),
        "--lod",
        str(int(lod)),
        "--eval",
    ]
    if white_background:
        cli.append("--white_background")
    dataset = mp.extract(parser.parse_args(cli))
    if os.path.exists(os.path.join(dataset.source_path, "sparse")):
        scene_info = sceneLoadTypeCallbacks["Colmap"](
            dataset.source_path, dataset.images, dataset.eval, dataset.lod
        )
    elif os.path.exists(os.path.join(dataset.source_path, "transforms_train.json")):
        scene_info = sceneLoadTypeCallbacks["Blender"](
            dataset.source_path, dataset.white_background, dataset.eval
        )
    else:
        raise FileNotFoundError(
            f"Unrecognized scene at {dataset.source_path}. Expected COLMAP sparse/ or transforms_train.json."
        )
    return list(cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset))


def _load_model_from_stage_ckpt(
    ckpt_path: str,
    device: str = "cuda",
) -> Tuple[SmolGaussianModel, Dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location="cpu")
    ms = payload["model_state"]
    cfg = ms.get("config", {})
    model = SmolGaussianModel(
        feat_dim=int(cfg.get("feat_dim", 8)),
        feat_init_std=float(cfg.get("feat_init_std", 0.01)),
        scale_xyz_lr_by_extent=bool(cfg.get("scale_xyz_lr_by_extent", False)),
        octree_depth=int(cfg.get("octree_depth", 16)),
        octree_embedding_dim=int(cfg.get("octree_embedding_dim", 8)),
        mlp_hidden_dim=int(cfg.get("mlp_hidden_dim", 128)),
        octree_hidden_dim=int(cfg.get("octree_hidden_dim", 64)),
        mlp_num_layers=int(cfg.get("mlp_num_layers", 3)),
        positional_encoding=str(cfg.get("positional_encoding", "octree")),
        aabb_update_mode=str(cfg.get("aabb_update_mode", "dynamic")),
        aabb_oob_policy=str(cfg.get("aabb_oob_policy", "raise")),
        octree_input_centered=bool(cfg.get("octree_input_centered", False)),
        mlp_oct_activation=str(cfg.get("mlp_oct_activation", "relu")),
        mlp_oct_leaky_slope=float(cfg.get("mlp_oct_leaky_slope", 0.01)),
        use_mlp_scaling=bool(cfg.get("use_mlp_scaling", True)),
        use_explicit_rotation=bool(cfg.get("use_explicit_rotation", False)),
        rotation_param_mode=str(cfg.get("rotation_param_mode", "quat")),
        scale_param_mode=str(cfg.get("scale_param_mode", "unordered_log")),
        device=device,
    )
    model.restore(ms, training_args=None)
    model.eval()
    return model, payload


@torch.no_grad()
def _score_views(
    model: SmolGaussianModel,
    cams: Sequence[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    with_lpips: bool = True,
) -> Dict[str, float]:
    lp_fn = None
    if with_lpips:
        lp_fn = lpips_pkg.LPIPS(net="vgg").to(model.device).eval()
        for p in lp_fn.parameters():
            p.requires_grad_(False)

    psnr_f32: List[float] = []
    ssim_f32: List[float] = []
    lp_norm_f32: List[float] = []
    lp_inria_f32: List[float] = []
    psnr_u8: List[float] = []
    ssim_u8: List[float] = []
    lp_norm_u8: List[float] = []
    lp_inria_u8: List[float] = []

    for cam in cams:
        pkg = render_smol(
            viewpoint_camera=cam,
            pc=model,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=True,
            retain_grad=False,
        )
        pred = torch.clamp(pkg["render"], 0.0, 1.0).unsqueeze(0)
        gt = torch.clamp(cam.original_image.to(pred.device), 0.0, 1.0).unsqueeze(0)
        psnr_f32.append(float(compute_psnr(pred, gt).mean().item()))
        ssim_f32.append(float(compute_ssim(pred, gt).mean().item()))

        pred_u8 = quantize_image_uint8(pred)
        gt_u8 = quantize_image_uint8(gt)
        psnr_u8.append(float(compute_psnr(pred_u8, gt_u8).mean().item()))
        ssim_u8.append(float(compute_ssim(pred_u8, gt_u8).mean().item()))

        if lp_fn is not None:
            lp_norm_f32.append(float(lp_fn(pred, gt, normalize=True).mean().item()))
            lp_inria_f32.append(float(lp_fn(pred, gt, normalize=False).mean().item()))
            lp_norm_u8.append(float(lp_fn(pred_u8, gt_u8, normalize=True).mean().item()))
            lp_inria_u8.append(float(lp_fn(pred_u8, gt_u8, normalize=False).mean().item()))

    out: Dict[str, float] = {
        "num_views": float(len(cams)),
        "psnr_f32": float(np.mean(psnr_f32)),
        "ssim_f32": float(np.mean(ssim_f32)),
        "psnr_u8": float(np.mean(psnr_u8)),
        "ssim_u8": float(np.mean(ssim_u8)),
    }
    if lp_fn is not None:
        out["lpips_vgg_norm_true_f32"] = float(np.mean(lp_norm_f32))
        out["inria_lpips_vgg_f32"] = float(np.mean(lp_inria_f32))
        out["lpips_vgg_norm_true_u8"] = float(np.mean(lp_norm_u8))
        out["inria_lpips_vgg_u8"] = float(np.mean(lp_inria_u8))
    return out


@torch.no_grad()
def _inspect_mlp_activations(model: SmolGaussianModel) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if model.num_gaussians == 0:
        return out
    xyz = model.get_xyz.detach()
    oob_stats = {"oob_count": 0, "oob_fraction": 0.0}
    if model.aabb is not None:
        aabb = model.aabb
        below = (xyz < aabb.xyz_min.unsqueeze(0)).any(dim=-1)
        above = (xyz > aabb.xyz_max.unsqueeze(0)).any(dim=-1)
        oob = below | above
        oob_stats = {
            "oob_count": int(oob.sum().item()),
            "oob_fraction": float(oob.float().mean().item()),
        }
    oct_code = model.compute_octree_positional_code(validate_inputs=False)

    def _trace_mlp(mod: nn.Module, inp: torch.Tensor) -> Dict[str, Any]:
        h = inp
        layer_idx = 0
        stats: Dict[str, Any] = {}
        for m in mod:
            h = m(h)
            if isinstance(m, (nn.ReLU, nn.LeakyReLU)):
                layer_idx += 1
                pos_frac = (h > 0).float().mean(dim=0)
                alive = int((pos_frac > 1e-4).sum().item())
                stats[f"alive_h{layer_idx}"] = alive
                stats[f"total_h{layer_idx}"] = int(h.shape[1])
        out_std = h.std(dim=0)
        stats["out_std_mean"] = float(out_std.mean().item())
        stats["out_std_min"] = float(out_std.min().item())
        stats["out_std_max"] = float(out_std.max().item())
        stats["out_std_per_ch"] = [float(x) for x in out_std.tolist()]
        return stats

    oct_emb = model.attribute_decoder.encode_octree_code(oct_code)
    in_oct = oct_code * 2.0 - 1.0 if model.attribute_decoder.octree_input_centered else oct_code
    out["oob_stats"] = oob_stats
    out["mlp_oct"] = _trace_mlp(model.attribute_decoder.mlp_oct, in_oct)

    cam_pos = xyz.mean(dim=0) + torch.tensor([1.0, 0.0, 0.0], device=xyz.device)
    delta = cam_pos.unsqueeze(0) - xyz
    dist = torch.sqrt(torch.sum(delta * delta, dim=-1, keepdim=True) + 1e-12)
    direction = delta / dist
    f_aug = torch.cat([model.get_feature.detach(), direction, dist, oct_emb], dim=-1)
    for name in ("mlp_opacity", "mlp_color", "mlp_rotation", "mlp_scaling"):
        mod = getattr(model.attribute_decoder, name, None)
        if mod is not None:
            out[name] = _trace_mlp(mod, f_aug)
    return out


@torch.no_grad()
def benchmark_rendering_fps(
    model: Any,
    cams: List[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    use_prefilter: bool = True,
    fps_repeats: int = 3,
) -> float:
    if not cams:
        return 0.0
    device = model.device
    _ = render_smol(cams[0], model, pipe, bg_color, use_prefilter=use_prefilter, retain_grad=False)
    _sync_cuda(device)
    t0 = time.perf_counter()
    total_frames = 0
    for _ in range(max(1, int(fps_repeats))):
        for cam in cams:
            _ = render_smol(cam, model, pipe, bg_color, use_prefilter=use_prefilter, retain_grad=False)
            total_frames += 1
    _sync_cuda(device)
    elapsed = max(1e-9, time.perf_counter() - t0)
    return float(total_frames / elapsed)


@torch.no_grad()
def evaluate_ckpt_nozip(
    ckpt_path: str,
    source_path: str,
    images: str,
    resolution: int = 1,
    white_background: bool = False,
    lod: int = 0,
    mlp_dtype: str = "float16",
    device_str: str = "cuda",
    fps_repeats: int = 3,
    with_mlp_diag: bool = True,
) -> Dict[str, Any]:
    model, payload = _load_model_from_stage_ckpt(ckpt_path, device=device_str)
    validate_final_encoding_snapshot(model)
    device = model.device
    model.attribute_decoder.eval()
    model.entropy_context.eval()

    t_all0 = time.perf_counter()

    # 1. Real Octree + Huffman geometry bitstream in memory
    _sync_cuda(device)
    t0 = time.perf_counter()
    geo_enc = encode_morton_codes(
        morton_codes=model._committed_morton_codes,
        aabb=model.aabb,
        depth=model.octree_depth,
        validate_inputs=True,
    )
    geometry_bytes = geo_enc.bitstream
    geo_dec = decode_geometry_bytes(geometry_bytes, device=device)
    canonical_xyz = geo_dec.quantized_xyz
    _sync_cuda(device)
    geo_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Hash-free serialized global entropy parameters + serialized Decoder MLPs in memory
    _sync_cuda(device)
    t0 = time.perf_counter()
    hash_bytes = b""
    mlp_h_bytes = serialize_mlp_h_weights(model.entropy_context.mlp_h, mlp_dtype=mlp_dtype)
    decoder_mlps_bytes = serialize_decoder_mlps(model.attribute_decoder, mlp_dtype=mlp_dtype)
    _sync_cuda(device)
    hm_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Reload exact serialized Hash + MLP_h + Decoder MLPs & predict CDF params
    _sync_cuda(device)
    t0 = time.perf_counter()
    ser_ctx, _ = _build_entropy_context_from_serialized(
        hash_bytes=hash_bytes,
        mlp_h_bytes=mlp_h_bytes,
        context_config=model.entropy_context.config,
        device=device,
    )
    use_explicit_rotation = bool(model.use_explicit_rotation)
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
            context_batch_size=int(DEFAULT_CONTEXT_BATCH_SIZE),
            cuda_chunk_size=int(DEFAULT_CUDA_CHUNK_SIZE),
            max_cdf_bytes=int(DEFAULT_MAX_CDF_BYTES),
            return_int_cdf_hashes=False,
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
            chunk_size=int(DEFAULT_CONTEXT_BATCH_SIZE),
            aabb=geo_dec.aabb,
            morton_codes=geo_dec.morton_codes,
            return_stats=True,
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
    _ = activate_quantized_scaling_controller(
        quantized_log_scaling,
        check_finite=True,
        scale_param_mode=model.scale_param_mode,
        clamp_deltas_nonneg=True,
    )
    restored_decoder_mlps, _ = deserialize_decoder_mlps(decoder_mlps_bytes, device=device)
    _sync_cuda(device)
    ctx_ms = (time.perf_counter() - t0) * 1000.0

    # 4. NLL diagnostic + real arithmetic coding of features, scales, & optional rotations in memory
    coded_rotation = (
        hier_enc_res.get("coded_rotation")
        if (hier_enc_res is not None and hier_enc_res.get("coded_rotation") is not None)
        else quantized_rotation
    )
    nll = compute_gaussian_nll_rate_loss(
        feature_values=quantized_feature,
        scaling_values=quantized_log_scaling,
        entropy_params=ep,
        p_min=1e-6,
        include_eq7_diagnostic=True,
        compute_stats=True,
        rotation_values=coded_rotation,
    )
    _sync_cuda(device)
    t0 = time.perf_counter()
    if hier_enc_res is not None and hier_enc_res.get("feature_bytes") is not None:
        feature_bytes = hier_enc_res["feature_bytes"]
    else:
        feature_bytes, _ = encode_attributes(
            symbols=feature_symbols,
            mean=ep.feature_mean,
            std=ep.feature_std,
            step=ep.feature_step,
            max_cdf_bytes=int(DEFAULT_MAX_CDF_BYTES),
            max_span=MAX_SYMBOL_SPAN,
            cuda_chunk_size=int(DEFAULT_CUDA_CHUNK_SIZE),
            return_int_cdf_hashes=False,
            mean2=ep.feature_mean2,
            std2=ep.feature_std2,
            weight1=ep.feature_weight1,
        )
    hier_dec_ep: Optional[Any] = None
    if hier_enc_res is not None:
        scaling_bytes = hier_enc_res["scaling_bytes"]
        rotation_bytes = hier_enc_res["rotation_bytes"]
        hier_dec_res = decode_hier_geom_streams(
            ser_ctx=ser_ctx,
            canonical_xyz=canonical_xyz,
            scaling_bytes=scaling_bytes,
            rotation_bytes=rotation_bytes,
            feature_bytes=(feature_bytes if ser_ctx.has_hierarchical_feature else None),
            aabb=geo_dec.aabb,
            morton_codes=geo_dec.morton_codes,
            context_batch_size=int(DEFAULT_CONTEXT_BATCH_SIZE),
            max_cdf_bytes=int(DEFAULT_MAX_CDF_BYTES),
            return_int_cdf_hashes=False,
        )
        hier_dec_ep = hier_dec_res["entropy_params"]
        if not bool(torch.equal(hier_dec_res["scaling_symbols"], scaling_symbols)):
            raise RuntimeError("HierQKV scaling causal decode roundtrip mismatch!")
        if not bool(torch.equal(hier_dec_res["quantized_log_scaling"], quantized_log_scaling)):
            raise RuntimeError("HierQKV scaling dequantization mismatch!")
        quantized_log_scaling = hier_dec_res["quantized_log_scaling"]
        if use_explicit_rotation:
            assert rotation_symbols is not None and hier_dec_res["rotation_symbols"] is not None
            if not bool(torch.equal(hier_dec_res["rotation_symbols"], rotation_symbols)):
                raise RuntimeError("HierQKV rotation causal decode roundtrip mismatch!")
            if coded_rotation is not None and hier_dec_res.get("coded_rotation") is not None:
                if not bool(torch.equal(hier_dec_res["coded_rotation"], coded_rotation)):
                    raise RuntimeError("HierQKV coded_rotation dequantization mismatch!")
            if quantized_rotation is not None and hier_dec_res.get("quantized_rotation") is not None:
                if not bool(torch.equal(hier_dec_res["quantized_rotation"], quantized_rotation)):
                    raise RuntimeError("HierQKV global quantized_rotation reconstruction mismatch!")
            quantized_rotation = hier_dec_res["quantized_rotation"]
        if hier_dec_res.get("feature_symbols") is not None:
            dec_feat_syms = hier_dec_res["feature_symbols"]
            dec_quant_feat = hier_dec_res["quantized_feature"]
        else:
            dec_feat_syms, dec_quant_feat, _ = decode_attributes(
                payload=feature_bytes,
                mean=ep.feature_mean,
                std=ep.feature_std,
                step=ep.feature_step,
                expected_shape=tuple(feature_symbols.shape),
                max_cdf_bytes=int(DEFAULT_MAX_CDF_BYTES),
                return_int_cdf_hashes=False,
                mean2=ep.feature_mean2,
                std2=ep.feature_std2,
                weight1=ep.feature_weight1,
            )
        if not bool(torch.equal(dec_feat_syms, feature_symbols)):
            raise RuntimeError("Feature arithmetic decode roundtrip mismatch!")
        quantized_feature = dec_quant_feat
        use_gmm2 = False
        verify_all_streams_roundtrip = True
    else:
        scaling_bytes, _ = encode_attributes(
            symbols=scaling_symbols,
            mean=ep.scaling_mean,
            std=ep.scaling_std,
            step=ep.scaling_step,
            max_cdf_bytes=int(DEFAULT_MAX_CDF_BYTES),
            max_span=MAX_SYMBOL_SPAN,
            cuda_chunk_size=int(DEFAULT_CUDA_CHUNK_SIZE),
            return_int_cdf_hashes=False,
            mean2=ep.scaling_mean2,
            std2=ep.scaling_std2,
            weight1=ep.scaling_weight1,
        )
        rotation_bytes = None
        if use_explicit_rotation:
            assert rotation_symbols is not None
            assert ep.rotation_mean is not None and ep.rotation_std is not None and ep.rotation_step is not None
            rotation_bytes, _ = encode_attributes(
                symbols=rotation_symbols,
                mean=ep.rotation_mean,
                std=ep.rotation_std,
                step=ep.rotation_step,
                max_cdf_bytes=int(DEFAULT_MAX_CDF_BYTES),
                max_span=MAX_SYMBOL_SPAN,
                cuda_chunk_size=int(DEFAULT_CUDA_CHUNK_SIZE),
                return_int_cdf_hashes=False,
                mean2=ep.rotation_mean2,
                std2=ep.rotation_std2,
                weight1=ep.rotation_weight1,
            )
            dec_rot_syms, dec_quant_rot, _ = decode_attributes(
                payload=rotation_bytes,
                mean=ep.rotation_mean,
                std=ep.rotation_std,
                step=ep.rotation_step,
                expected_shape=tuple(rotation_symbols.shape),
                max_cdf_bytes=int(DEFAULT_MAX_CDF_BYTES),
                return_int_cdf_hashes=False,
                mean2=ep.rotation_mean2,
                std2=ep.rotation_std2,
                weight1=ep.rotation_weight1,
            )
            if not bool(torch.equal(dec_rot_syms, rotation_symbols)):
                raise RuntimeError("Explicit rotation arithmetic decode roundtrip mismatch!")
            quantized_rotation = dec_quant_rot
        use_gmm2 = int(ser_ctx.config.mlp_config.gmm_components) > 1
        verify_all_streams_roundtrip = use_gmm2 or (not ser_ctx.uses_hash_grid)
        if verify_all_streams_roundtrip:
            dec_scale_syms, dec_quant_scale, _ = decode_attributes(
                payload=scaling_bytes,
                mean=ep.scaling_mean,
                std=ep.scaling_std,
                step=ep.scaling_step,
                expected_shape=tuple(scaling_symbols.shape),
                max_cdf_bytes=int(DEFAULT_MAX_CDF_BYTES),
                return_int_cdf_hashes=False,
                mean2=ep.scaling_mean2,
                std2=ep.scaling_std2,
                weight1=ep.scaling_weight1,
            )
            if not bool(torch.equal(dec_scale_syms, scaling_symbols)):
                raise RuntimeError("Scaling arithmetic decode roundtrip mismatch!")
            quantized_log_scaling = dec_quant_scale
            dec_feat_syms, dec_quant_feat, _ = decode_attributes(
                payload=feature_bytes,
                mean=ep.feature_mean,
                std=ep.feature_std,
                step=ep.feature_step,
                expected_shape=tuple(feature_symbols.shape),
                max_cdf_bytes=int(DEFAULT_MAX_CDF_BYTES),
                return_int_cdf_hashes=False,
                mean2=ep.feature_mean2,
                std2=ep.feature_std2,
                weight1=ep.feature_weight1,
            )
            if not bool(torch.equal(dec_feat_syms, feature_symbols)):
                raise RuntimeError("Feature arithmetic decode roundtrip mismatch!")
            quantized_feature = dec_quant_feat
    _sync_cuda(device)
    ac_ms = (time.perf_counter() - t0) * 1000.0

    num_pts = int(geo_dec.num_splats)
    comp_bytes = {
        "geometry": len(geometry_bytes),
        "hash": len(hash_bytes),
        "mlp_h": len(mlp_h_bytes),
        "decoder_mlps": len(decoder_mlps_bytes),
        "feature": len(feature_bytes),
        "scaling": len(scaling_bytes),
    }
    if rotation_bytes is not None:
        comp_bytes["rotation"] = len(rotation_bytes)
    total_bytes = sum(comp_bytes.values())
    bps_breakdown = {k: (v * 8.0 / max(1, num_pts)) for k, v in comp_bytes.items()}
    bps_breakdown["raw_bitstream_total"] = total_bytes * 8.0 / max(1, num_pts)

    # 5. Build exact serialized + hard-quantized inference model in memory
    inf_model = build_inference_smol_model_from_decoded(
        geo_dec=geo_dec,
        quantized_feature=quantized_feature,
        quantized_log_scaling=quantized_log_scaling,
        restored_decoder_mlps=restored_decoder_mlps,
        restored_entropy_context=ser_ctx,
        device=device,
        positional_encoding=model.pos_encoding_mode,
        scale_param_mode=model.scale_param_mode,
        quantized_rotation=quantized_rotation,
    )

    del model
    torch.cuda.empty_cache()

    pipe = _default_pipe()
    cams = _load_test_cameras(
        source_path=source_path,
        images=images,
        resolution=resolution,
        white_background=white_background,
        lod=lod,
    )
    bg_vals = (1.0, 1.0, 1.0) if white_background else (0.0, 0.0, 0.0)
    bg = torch.tensor(bg_vals, dtype=torch.float32, device=device)

    metrics = _score_views(inf_model, cams, pipe, bg_color=bg, with_lpips=True)
    fps = benchmark_rendering_fps(
        inf_model, cams, pipe, bg, use_prefilter=True, fps_repeats=fps_repeats
    )
    metrics["rendering_fps"] = fps

    f_step = ep.feature_step.reshape(-1)
    s_step = ep.scaling_step.reshape(-1)
    s1_step = ep.scaling_step_s1.reshape(-1)
    delta_step = ep.scaling_step_delta.reshape(-1)
    entropy_diag = {
        "scale_step_mode": str(ser_ctx.mlp_h.config.scale_step_mode),
        "q_base_feature": float(ser_ctx.mlp_h.config.q_base_feature),
        "q_base_scaling": float(ser_ctx.mlp_h.config.q_base_scaling),
        "q_base_s1": float(ser_ctx.mlp_h.config.effective_q_base_s1),
        "q_base_delta": float(ser_ctx.mlp_h.config.effective_q_base_delta),
        "f_step_mean": float(f_step.mean().item()),
        "f_step_p50": float(f_step.quantile(0.5).item()),
        "s_step_mean": float(s_step.mean().item()),
        "s_step_p10": float(s_step.quantile(0.1).item()),
        "s_step_p50": float(s_step.quantile(0.5).item()),
        "s_step_p90": float(s_step.quantile(0.9).item()),
        "s1_step_mean": float(s1_step.mean().item()),
        "s1_step_p50": float(s1_step.quantile(0.5).item()),
        "delta_step_mean": float(delta_step.mean().item()),
        "delta_step_p50": float(delta_step.quantile(0.5).item()),
        "f_cond_std_mean": float(ep.feature_std.mean().item()),
        "f_raw_std_mean": float(quantized_feature.std(dim=0).mean().item()),
        "f_cond_raw_ratio": float(
            ep.feature_std.mean().item() / max(1e-9, float(quantized_feature.std(dim=0).mean().item()))
        ),
        "s_cond_std_mean": float(ep.scaling_std.mean().item()),
        "s_raw_std_mean": float(quantized_log_scaling.std(dim=0).mean().item()),
        "s_cond_raw_ratio": float(
            ep.scaling_std.mean().item()
            / max(1e-9, float(quantized_log_scaling.std(dim=0).mean().item()))
        ),
        "feature_nll_bps": float(nll["bits_f"].sum().item() / max(1, num_pts)),
        "scaling_nll_bps": float(nll["bits_s"].sum().item() / max(1, num_pts)),
    }
    entropy_diag["context_mode"] = str(ser_ctx.context_mode)
    entropy_diag["gmm_components"] = int(ser_ctx.mlp_h.config.gmm_components)
    if verify_all_streams_roundtrip:
        entropy_diag["all_streams_bitexact_roundtrip"] = True
    if use_gmm2:
        entropy_diag["gmm_bitexact_roundtrip"] = True
        for prefix, m1, s1, m2, s2, w1 in (
            ("f", ep.feature_mean, ep.feature_std, ep.feature_mean2, ep.feature_std2, ep.feature_weight1),
            ("s", ep.scaling_mean, ep.scaling_std, ep.scaling_mean2, ep.scaling_std2, ep.scaling_weight1),
            ("r", ep.rotation_mean, ep.rotation_std, ep.rotation_mean2, ep.rotation_std2, ep.rotation_weight1),
        ):
            if m1 is not None and s1 is not None and m2 is not None and s2 is not None and w1 is not None:
                entropy_diag[f"{prefix}_gmm_w1_mean"] = float(w1.mean().item())
                entropy_diag[f"{prefix}_gmm_std1_mean"] = float(s1.mean().item())
                entropy_diag[f"{prefix}_gmm_std2_mean"] = float(s2.mean().item())
                entropy_diag[f"{prefix}_gmm_mu_sep_mean"] = float((m1 - m2).abs().mean().item())
    if use_explicit_rotation and quantized_rotation is not None and ep.rotation_step is not None and ep.rotation_std is not None:
        r_step = ep.rotation_step.reshape(-1)
        r_coded_for_diag = coded_rotation if coded_rotation is not None else quantized_rotation
        r_raw_std = float(r_coded_for_diag.std(dim=0).mean().item())
        r_cond_std = float(ep.rotation_std.mean().item())
        r_diag_update: Dict[str, Any] = {
            "q_base_rotation": float(ser_ctx.mlp_h.config.q_base_rotation),
            "r_step_mean": float(r_step.mean().item()),
            "r_step_p10": float(r_step.quantile(0.1).item()),
            "r_step_p50": float(r_step.quantile(0.5).item()),
            "r_step_p90": float(r_step.quantile(0.9).item()),
            "r_cond_std_mean": r_cond_std,
            "r_raw_std_mean": r_raw_std,
            "r_cond_raw_ratio": float(r_cond_std / max(1e-9, r_raw_std)),
            "rotation_nll_bps": float(nll["bits_r"].sum().item() / max(1, num_pts)),
            "rotation_bitexact_roundtrip": True,
        }
        if ep.rotation_step.ndim == 2 and ep.rotation_step.shape[1] == 3:
            r_diag_update["r_step_axis_means"] = [float(x) for x in ep.rotation_step.mean(dim=0).tolist()]
            r_diag_update["r_cond_std_axis_means"] = [float(x) for x in ep.rotation_std.mean(dim=0).tolist()]
            r_diag_update["r_coded_std_axis_means"] = [float(x) for x in r_coded_for_diag.std(dim=0).tolist()]
        entropy_diag.update(r_diag_update)
    if ser_ctx.context_mode == "local_pos_geom":
        from utils.smol_geom_context import build_position_geometry_cache

        if isinstance(ep.norm_stats, dict):
            for k_stat in (
                "l0_ratio",
                "log_d_med",
                "voxel_step",
            ):
                if k_stat in ep.norm_stats:
                    entropy_diag[k_stat] = float(ep.norm_stats[k_stat])
        eval_cache = build_position_geometry_cache(
            xyz=canonical_xyz,
            aabb=geo_dec.aabb,
            morton_codes=geo_dec.morton_codes,
            depth=int(geo_dec.depth),
            k=int(ser_ctx.config.knn_k),
            window_each=int(ser_ctx.config.morton_window),
            is_frozen=True,
        )
        l0_mask = eval_cache.l0_mask
        l1_mask = ~l0_mask
        n0 = int(l0_mask.sum().item())
        n1 = int(l1_mask.sum().item())
        entropy_diag["l0_num_pts"] = n0
        entropy_diag["l1_num_pts"] = n1
        entropy_diag["l0_ratio"] = float(eval_cache.l0_ratio)
        if n0 > 0:
            entropy_diag["l0_scaling_nll_bps"] = float(nll["bits_s"][l0_mask].sum().item() / n0)
            if use_explicit_rotation and nll.get("bits_r") is not None:
                entropy_diag["l0_rotation_nll_bps"] = float(nll["bits_r"][l0_mask].sum().item() / n0)
        if n1 > 0:
            entropy_diag["l1_scaling_nll_bps"] = float(nll["bits_s"][l1_mask].sum().item() / n1)
            if use_explicit_rotation and nll.get("bits_r") is not None:
                entropy_diag["l1_rotation_nll_bps"] = float(nll["bits_r"][l1_mask].sum().item() / n1)
        # Also verify exact decode-mode context prediction bit-exactness against encode-mode
        ep_dec = ser_ctx.predict_entropy_parameters(
            xyz=canonical_xyz,
            mode="decode",
            detach_coords=True,
            chunk_size=int(DEFAULT_CONTEXT_BATCH_SIZE),
            aabb=geo_dec.aabb,
            morton_codes=geo_dec.morton_codes,
        )
        if not (
            bool(torch.equal(ep.scaling_mean, ep_dec.scaling_mean))
            and bool(torch.equal(ep.scaling_std, ep_dec.scaling_std))
            and bool(torch.equal(ep.scaling_step, ep_dec.scaling_step))
            and (
                (not use_explicit_rotation)
                or (
                    ep.rotation_mean is not None
                    and ep_dec.rotation_mean is not None
                    and bool(torch.equal(ep.rotation_mean, ep_dec.rotation_mean))
                    and bool(torch.equal(ep.rotation_std, ep_dec.rotation_std))
                    and bool(torch.equal(ep.rotation_step, ep_dec.rotation_step))
                )
            )
        ):
            raise RuntimeError("LocalPosGeom encode vs decode context prediction mismatch!")
        entropy_diag["context_encode_decode_bitexact"] = True
    elif ser_ctx.context_mode == "hier_qkv_geom" and hier_enc_res is not None:
        hcache = hier_enc_res["geom_cache"]
        if isinstance(ep.norm_stats, dict):
            for k_stat, v_stat in ep.norm_stats.items():
                entropy_diag[k_stat] = v_stat
        for lvl_name, mask_t in (
            ("l0", hcache.l0_mask),
            ("l1", hcache.l1_mask),
            ("l2", hcache.l2_mask),
        ):
            nl = int(mask_t.sum().item())
            if nl > 0:
                entropy_diag[f"{lvl_name}_scaling_nll_bps"] = float(nll["bits_s"][mask_t].sum().item() / nl)
                if f"{lvl_name}_scaling_bytes" in entropy_diag:
                    entropy_diag[f"{lvl_name}_scaling_actual_bps"] = float(
                        entropy_diag[f"{lvl_name}_scaling_bytes"] * 8.0 / nl
                    )
                if use_explicit_rotation and nll.get("bits_r") is not None:
                    entropy_diag[f"{lvl_name}_rotation_nll_bps"] = float(nll["bits_r"][mask_t].sum().item() / nl)
                    if f"{lvl_name}_rotation_bytes" in entropy_diag:
                        entropy_diag[f"{lvl_name}_rotation_actual_bps"] = float(
                            entropy_diag[f"{lvl_name}_rotation_bytes"] * 8.0 / nl
                        )
                if ser_ctx.has_hierarchical_feature and nll.get("bits_f") is not None:
                    entropy_diag[f"{lvl_name}_feature_nll_bps"] = float(nll["bits_f"][mask_t].sum().item() / nl)
                    if f"{lvl_name}_feature_bytes" in entropy_diag:
                        entropy_diag[f"{lvl_name}_feature_actual_bps"] = float(
                            entropy_diag[f"{lvl_name}_feature_bytes"] * 8.0 / nl
                        )
        assert hier_dec_ep is not None
        if not (
            bool(torch.equal(ep.scaling_mean, hier_dec_ep.scaling_mean))
            and bool(torch.equal(ep.scaling_std, hier_dec_ep.scaling_std))
            and bool(torch.equal(ep.scaling_step, hier_dec_ep.scaling_step))
            and bool(torch.equal(ep.feature_mean, hier_dec_ep.feature_mean))
            and bool(torch.equal(ep.feature_std, hier_dec_ep.feature_std))
            and bool(torch.equal(ep.feature_step, hier_dec_ep.feature_step))
            and (
                (not use_explicit_rotation)
                or (
                    ep.rotation_mean is not None
                    and hier_dec_ep.rotation_mean is not None
                    and bool(torch.equal(ep.rotation_mean, hier_dec_ep.rotation_mean))
                    and bool(torch.equal(ep.rotation_std, hier_dec_ep.rotation_std))
                    and bool(torch.equal(ep.rotation_step, hier_dec_ep.rotation_step))
                )
            )
        ):
            raise RuntimeError("HierQKV encode vs decode context prediction mismatch!")
        entropy_diag["context_encode_decode_bitexact"] = True
    mlp_diag = _inspect_mlp_activations(inf_model) if with_mlp_diag else None

    total_ms = (time.perf_counter() - t_all0) * 1000.0
    return {
        "eval_mode": "in_memory_bitstream_nozip",
        "ckpt_path": os.path.abspath(ckpt_path),
        "global_step": int(payload.get("global_step", 35000)),
        "mlp_dtype": str(mlp_dtype),
        "use_mlp_scaling": bool(inf_model.use_mlp_scaling),
        "use_explicit_rotation": bool(inf_model.use_explicit_rotation),
        "rotation_param_mode": str(inf_model.rotation_param_mode),
        "scale_param_mode": str(inf_model.scale_param_mode),
        "num_gaussians": num_pts,
        "size_accounting": {
            "total_bitstream_bytes": int(total_bytes),
            "size_mb_decimal": float(total_bytes) / 1e6,
            "size_mib_binary": float(total_bytes) / float(1024 * 1024),
            "components_bytes": comp_bytes,
            "bits_per_splat": bps_breakdown,
        },
        "metrics": metrics,
        "entropy_diagnostics": entropy_diag,
        "mlp_diagnostics": mlp_diag,
        "timings_ms": {
            "geometry_encode_decode_ms": geo_ms,
            "hash_mlp_serialize_ms": hm_ms,
            "context_quantize_ms": ctx_ms,
            "arithmetic_encode_ms": ac_ms,
            "total_eval_ms": total_ms,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="In-memory Smol-GS real bitstream size + float16/hard-quantized evaluator (no .zip)."
    )
    parser.add_argument("--ckpt-path", required=True, help="Path to Stage 5 stage_ckpt_step35000.pth.")
    parser.add_argument("--source-path", required=True, help="Scene dataset directory.")
    parser.add_argument("--images", default="images", help="Images folder name (e.g., images_4, images_2).")
    parser.add_argument("--resolution", type=int, default=1, help="Downsample factor (1 keeps images dir native size).")
    parser.add_argument("--lod", type=int, default=0, help="Dataset LoD split parameter.")
    parser.add_argument("--white-background", action="store_true", default=False)
    parser.add_argument("--mlp-dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--fps-repeats", type=int, default=3)
    parser.add_argument("--no-mlp-diag", action="store_true", default=False)
    parser.add_argument("--out-json", required=True, help="Output JSON path (e.g., metrics/nozip_rd_eval.json).")
    args = parser.parse_args()

    res = evaluate_ckpt_nozip(
        ckpt_path=args.ckpt_path,
        source_path=args.source_path,
        images=args.images,
        resolution=args.resolution,
        white_background=args.white_background,
        lod=args.lod,
        mlp_dtype=args.mlp_dtype,
        fps_repeats=args.fps_repeats,
        with_mlp_diag=not args.no_mlp_diag,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    tmp = args.out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(res, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, args.out_json)
    print(json.dumps(res["size_accounting"], indent=2, sort_keys=True))
    print(json.dumps(res["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
