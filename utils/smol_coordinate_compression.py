"""Smol-GS Stage 5 (30k-35k) Coordinate Compression Training Hooks & Verification (Step 6.8).

Implements the Step 6.2 frozen quantized-coordinate engineering baseline:
  - At global_step == 30000: single atomic coordinate quantization (Step 4 compute_aabb,
    quantize_xyz, dequantize_xyz, morton_encode), deterministic voxel deduplication
    ('first'), canonical Morton ascending reorder, synced Adam/buffer/ID migration, and
    _xyz frozen at exact voxel centers (NOT claimed as undisclosed paper official method).
  - Evaluates boundary conditions A, B1/B2, C1, D without mutating the 30k checkpoint.
  - Exports and verifies final decodable geometry.smolgeo + hash.smolhash + mlp_h.pt +
    features.smolac + scales.smolac bitstreams from committed Stage 5 state.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import torch
from torch import nn

from scene.smol_gaussian_model import SmolGaussianModel
from utils.smol_attribute_codec import (
    DEFAULT_CONTEXT_BATCH_SIZE,
    DEFAULT_CUDA_CHUNK_SIZE,
    decode_model_attributes_bundle,
    encode_model_attributes_bundle,
    save_attribute_bundle_dir,
)
from utils.smol_dedup import deduplicate_voxels
from utils.smol_feature_compression import (
    SmolFeatureCompressionConfig,
    SmolFeatureCompressionHooks,
    _render_and_score_views,
    evaluate_stage4_snapshot,
)
from utils.smol_geometry import (
    SmolAABB,
    compute_aabb,
    dequantize_xyz,
    morton_to_binary,
    quantize_xyz,
)
from utils.smol_octree_codec import decode_geometry_bytes, encode_morton_codes
from utils.smol_quantization import (
    CompressionForwardBatch,
    activate_quantized_scaling_controller,
    compute_gaussian_nll_rate_loss,
    hard_quantization,
    prepare_compression_batch,
)


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@dataclass
class SmolCoordinateCompressionConfig(SmolFeatureCompressionConfig):
    """Persisted Stage 5 coordinate quantization, deduplication, and entropy configuration."""

    octree_depth: int = 16
    dedup_policy: str = "first"
    freeze_xyz: bool = True

    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update(
            {
                "octree_depth": int(self.octree_depth),
                "dedup_policy": str(self.dedup_policy),
                "freeze_xyz": bool(self.freeze_xyz),
            }
        )
        return base

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolCoordinateCompressionConfig":
        base = SmolFeatureCompressionConfig.from_dict(data)
        return cls(
            quant_config=base.quant_config,
            entropy_context_config=base.entropy_context_config,
            chunk_size=base.chunk_size,
            detach_coords=base.detach_coords,
            feature_nll_start_step=base.feature_nll_start_step,
            rotation_canon_domain=base.rotation_canon_domain,
            entropy_update_interval=base.entropy_update_interval,
            entropy_stride_scale_lambda=base.entropy_stride_scale_lambda,
            entropy_step_recon_scale=base.entropy_step_recon_scale,
            entropy_scu_cached_rot_mode=base.entropy_scu_cached_rot_mode,
            entropy_dense_warmup_steps=base.entropy_dense_warmup_steps,
            entropy_stage5_start_step=base.entropy_stage5_start_step,
            entropy_target_steps=base.entropy_target_steps,
            octree_depth=int(data.get("octree_depth", 16)),
            dedup_policy=str(data.get("dedup_policy", "first")),
            freeze_xyz=bool(data.get("freeze_xyz", True)),
        )


class SmolCoordinateCompressionHooks(SmolFeatureCompressionHooks):
    """Stage 4 + Stage 5 hooks enabling atomic coordinate quantization & 30k-35k finetuning."""

    def __init__(self, config: Optional[SmolCoordinateCompressionConfig] = None) -> None:
        super().__init__(
            config=config if config is not None else SmolCoordinateCompressionConfig()
        )
        self.config: SmolCoordinateCompressionConfig
        self._coord_commit_info: Optional[Dict[str, Any]] = None

    def supports_feature_compression(self) -> bool:
        return True

    def supports_coordinate_compression(self) -> bool:
        return True

    def on_enter_coordinate_compression(
        self,
        model: SmolGaussianModel,
        global_step: int,
    ) -> Dict[str, Any]:
        """Idempotently commit coordinate quantization, voxel dedup, Morton sort, and xyz freeze."""
        if model.entropy_context is None:
            self.on_enter_feature_compression(model, global_step)

        if not model.geometry_committed:
            commit_res = model.commit_coordinate_quantization(
                depth=int(self.config.octree_depth),
                policy=str(self.config.dedup_policy),
                freeze_xyz=bool(self.config.freeze_xyz),
                out_of_bounds="raise",
            )
            o24_recanon_info: Optional[Dict[str, Any]] = None
            if (
                model.entropy_context is not None
                and model.entropy_context.uses_geom_cache
                and model.use_explicit_rotation
                and model.rotation_param_mode == "rodrigues_rp"
            ):
                o24_recanon_info = model.recanonicalize_rodrigues_o24(
                    canon_domain=self.config.rotation_canon_domain
                )
            newly_committed = True
            info = {
                "global_step": int(global_step),
                "newly_committed": True,
                "num_before": int(commit_res["num_before"]),
                "num_unique": int(commit_res["num_unique"]),
                "num_removed": int(commit_res["num_removed"]),
                "collision_ratio": float(commit_res["collision_ratio"]),
                "metadata": dict(commit_res["metadata"]),
                "o24_recanonicalization": o24_recanon_info,
            }
        else:
            if model.xyz_frozen != bool(self.config.freeze_xyz):
                raise RuntimeError(
                    f"Model xyz_frozen={model.xyz_frozen} disagrees with config freeze_xyz={self.config.freeze_xyz}."
                )
            model.verify_optimizer_registration()
            newly_committed = False
            meta = dict(model._geometry_commit_metadata or {})
            info = {
                "global_step": int(global_step),
                "newly_committed": newly_committed,
                "num_before": int(meta.get("num_before", model.num_gaussians)),
                "num_unique": int(model.num_gaussians),
                "num_removed": int(meta.get("num_removed", 0)),
                "collision_ratio": float(meta.get("collision_ratio", 0.0)),
                "metadata": meta,
            }

        if newly_committed:
            self.clear_strided_cache()
            self._stage5_enter_step = int(global_step)
        elif self._stage5_enter_step is None and self.config.entropy_stage5_start_step is not None:
            self._stage5_enter_step = int(self.config.entropy_stage5_start_step)

        if model.entropy_context is not None and model.entropy_context.uses_geom_cache:
            ec = model.entropy_context
            cache = ec.geom_cache
            need_frozen_cache = (
                newly_committed
                or cache is None
                or (not cache.is_frozen)
                or cache.num_pts != int(model.num_gaussians)
                or cache.pos_feats.device != model.get_xyz.device
            )
            if need_frozen_cache:
                self.clear_strided_cache()
                cache = ec.refresh_geometry_cache(
                    xyz=model.get_xyz.detach(),
                    aabb=model.aabb,
                    morton_codes=model._committed_morton_codes,
                    depth=int(self.config.octree_depth),
                    freeze=True,
                    step=int(global_step),
                )
            if cache is not None:
                info["frozen_l0_ratio"] = float(cache.l0_ratio)
                info["frozen_log_d_med"] = float(cache.log_d_med)
                info["frozen_voxel_step"] = float(cache.voxel_step)

        model.entropy_context.train()
        self._coord_commit_info = info
        return info

    def prepare_coordinate_compression_step(
        self,
        model: SmolGaussianModel,
        global_step: int,
        generator: Optional[torch.Generator] = None,
        compute_stats: bool = True,
    ) -> CompressionForwardBatch:
        if not model.geometry_committed:
            raise RuntimeError(
                "model.geometry_committed must be True before Stage 5 training step."
            )
        return self.prepare_feature_compression_step(
            model=model,
            global_step=global_step,
            generator=generator,
            compute_stats=compute_stats,
        )

    def compute_coordinate_rate_loss(
        self,
        model: SmolGaussianModel,
        render_pkg: Dict[str, Any],
        global_step: int,
        lambda_q: float,
        compression_batch: Optional[CompressionForwardBatch] = None,
    ) -> Dict[str, Any]:
        return self.compute_feature_rate_loss(
            model=model,
            render_pkg=render_pkg,
            global_step=global_step,
            lambda_q=lambda_q,
            compression_batch=compression_batch,
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format_name": "smol_coordinate_compression_hooks",
            "format_version": 1,
            "config": self.config.to_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise ValueError("Invalid compression hook state dict.")
        fmt = state.get("format_name")
        if fmt == "smol_feature_compression_hooks":
            # Upgrading cleanly from a Stage 4 30k checkpoint keeps Stage 4 quant/entropy config
            # while enabling Stage 5 defaults.
            base_cfg = SmolFeatureCompressionConfig.from_dict(state["config"])
            self.config = SmolCoordinateCompressionConfig(
                quant_config=base_cfg.quant_config,
                entropy_context_config=base_cfg.entropy_context_config,
                chunk_size=base_cfg.chunk_size,
                detach_coords=base_cfg.detach_coords,
                feature_nll_start_step=base_cfg.feature_nll_start_step,
                rotation_canon_domain=base_cfg.rotation_canon_domain,
                entropy_update_interval=base_cfg.entropy_update_interval,
                entropy_stride_scale_lambda=base_cfg.entropy_stride_scale_lambda,
                entropy_step_recon_scale=base_cfg.entropy_step_recon_scale,
                entropy_scu_cached_rot_mode=base_cfg.entropy_scu_cached_rot_mode,
                entropy_dense_warmup_steps=base_cfg.entropy_dense_warmup_steps,
                entropy_stage5_start_step=base_cfg.entropy_stage5_start_step,
                entropy_target_steps=base_cfg.entropy_target_steps,
                octree_depth=int(self.config.octree_depth),
                dedup_policy=str(self.config.dedup_policy),
                freeze_xyz=bool(self.config.freeze_xyz),
            )
            self.clear_strided_cache(reset_stage5_enter=True)
            return
        if fmt != "smol_coordinate_compression_hooks":
            raise ValueError(f"Unsupported coordinate compression hook format_name={fmt!r}.")
        if int(state.get("format_version", -1)) != 1:
            raise ValueError(
                f"Unsupported coordinate compression hook version={state.get('format_version')!r}."
            )
        self.config = SmolCoordinateCompressionConfig.from_dict(state["config"])
        self.clear_strided_cache(reset_stage5_enter=True)


def _build_eval_proxy_model(
    source_model: SmolGaussianModel,
    xyz: torch.Tensor,
    raw_feature: torch.Tensor,
    raw_log_scaling: torch.Tensor,
    frozen_aabb: SmolAABB,
    morton_codes: torch.Tensor,
    voxel_indices: torch.Tensor,
    octree_code: torch.Tensor,
) -> SmolGaussianModel:
    """Create a zero-copy-weights evaluation proxy sharing decoders & entropy context."""
    proxy = SmolGaussianModel(
        feat_dim=source_model.feat_dim,
        octree_depth=source_model.octree_depth,
        octree_embedding_dim=source_model.octree_embedding_dim,
        mlp_hidden_dim=source_model.mlp_hidden_dim,
        octree_hidden_dim=source_model.octree_hidden_dim,
        mlp_num_layers=source_model.mlp_num_layers,
        positional_encoding="octree",
        aabb_update_mode="frozen",
        octree_input_centered=source_model.octree_input_centered,
        mlp_oct_activation=source_model.mlp_oct_activation,
        mlp_oct_leaky_slope=source_model.mlp_oct_leaky_slope,
        use_mlp_scaling=source_model.use_mlp_scaling,
        use_explicit_rotation=source_model.use_explicit_rotation,
        rotation_param_mode=source_model.rotation_param_mode,
        scale_param_mode=source_model.scale_param_mode,
        device=source_model.device,
    )
    proxy.attribute_decoder = source_model.attribute_decoder
    proxy.entropy_context = source_model.entropy_context
    proxy._xyz = nn.Parameter(xyz.detach().clone(), requires_grad=False)
    proxy._feature = nn.Parameter(raw_feature.detach().clone(), requires_grad=False)
    proxy._scaling_controller = nn.Parameter(raw_log_scaling.detach().clone(), requires_grad=False)
    if source_model.use_explicit_rotation and source_model._explicit_rotation is not None:
        proxy._explicit_rotation = nn.Parameter(
            source_model._explicit_rotation.detach().clone(), requires_grad=False
        )
    proxy._aabb = frozen_aabb
    proxy.geometry_committed = True
    proxy.xyz_frozen = True
    proxy._committed_morton_codes = morton_codes.detach().clone()
    proxy._committed_voxel_indices = voxel_indices.detach().clone()
    proxy._committed_octree_code = octree_code.detach().clone()
    return proxy


@torch.no_grad()
def evaluate_stage5_boundary_abcd(
    model: SmolGaussianModel,
    test_cams: Sequence[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    lpips_fn: Optional[Any] = None,
    depth: int = 16,
    policy: str = "first",
    use_prefilter: bool = True,
) -> Dict[str, Any]:
    """Non-destructively evaluate boundary states A, B1, B2, C1, D on the 30k model.

    A : Original 30k continuous model (eval_hard).
    B1: Quantized XYZ (no dedup), old A hard attributes isolated for pure geometry error
        (diagnostic only; NOT a legal decodable bitstream).
    B2: Quantized XYZ (no dedup) + re-queried Hash+MLP_h + re-quantized hard attributes.
    C1: Quantized + deduplicated XYZ (Morton order), old A hard attributes sliced by kept idx
        (diagnostic only; NOT a legal decodable bitstream).
    D : Full legal Stage 5 boundary: quantized + deduped XYZ, Morton order, re-queried
        Hash+MLP_h, re-quantized hard attributes, legal NLL & Hash context shift stats.
    """
    if model.entropy_context is None:
        raise RuntimeError("entropy_context must be attached for boundary A/B/C/D evaluation.")

    was_training = model.entropy_context.training
    model.entropy_context.eval()
    try:
        # State A: Original 30k model
        a_snap = evaluate_stage4_snapshot(
            model=model,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
            eval_unquantized=True,
            lpips_fn=lpips_fn,
        )
        a_batch = prepare_compression_batch(
            model=model,
            mode="eval_hard",
            detach_coords=True,
            include_eq7_diagnostic=False,
            return_stats=False,
        )

        # Quantize coordinates without mutating model
        xyz_src = model._xyz.detach()
        frozen_aabb = compute_aabb(xyz_src, depth=int(depth), is_frozen=True)
        voxel_idx_all = quantize_xyz(
            xyz=xyz_src,
            aabb=frozen_aabb,
            depth=int(depth),
            out_of_bounds="raise",
            index_dtype=torch.int64,
            validate_inputs=True,
        )
        xyz_q_all = dequantize_xyz(
            voxel_idx_all,
            frozen_aabb,
            depth=int(depth),
            output_dtype=torch.float32,
            validate_inputs=False,
        )
        from utils.smol_geometry import morton_encode

        morton_all = morton_encode(voxel_idx_all, depth=int(depth), validate_inputs=False)
        oct_code_all = morton_to_binary(
            morton_all, depth=int(depth), dtype=model._feature.dtype, validate_inputs=False
        )
        coord_err = (xyz_q_all - xyz_src).float()
        coord_l2 = torch.linalg.norm(coord_err, dim=-1)

        proxy_all = _build_eval_proxy_model(
            source_model=model,
            xyz=xyz_q_all,
            raw_feature=model._feature,
            raw_log_scaling=model._scaling_controller,
            frozen_aabb=frozen_aabb,
            morton_codes=morton_all,
            voxel_indices=voxel_idx_all,
            octree_code=oct_code_all,
        )

        # B1: Quantized XYZ (no dedup), old A fixed hard-quantized attributes (isolation only)
        b1_metrics = _render_and_score_views(
            model=proxy_all,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
            override_feature=a_batch.quantized_feature,
            override_scaling_controller=a_batch.effective_scaling_controller,
            lpips_fn=lpips_fn,
        )

        # B2: Quantized XYZ (no dedup), re-queried Hash+MLP_h + re-quantized hard attributes
        b2_snap = evaluate_stage4_snapshot(
            model=proxy_all,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
            eval_unquantized=False,
            lpips_fn=lpips_fn,
        )

        # Dedup & Morton canonical order
        dedup = deduplicate_voxels(
            xyz=xyz_src,
            aabb=frozen_aabb,
            depth=int(depth),
            policy=str(policy),
            out_of_bounds="raise",
            validate_inputs=True,
        )
        idx = dedup.sorted_keep_indices.to(device=model.device, dtype=torch.long)
        xyz_final = dequantize_xyz(
            dedup.unique_voxel_indices,
            frozen_aabb,
            depth=int(depth),
            output_dtype=torch.float32,
            validate_inputs=False,
        )
        oct_code_final = morton_to_binary(
            dedup.unique_morton_codes,
            depth=int(depth),
            dtype=model._feature.dtype,
            validate_inputs=False,
        )
        proxy_dedup = _build_eval_proxy_model(
            source_model=model,
            xyz=xyz_final,
            raw_feature=model._feature[idx],
            raw_log_scaling=model._scaling_controller[idx],
            frozen_aabb=frozen_aabb,
            morton_codes=dedup.unique_morton_codes,
            voxel_indices=dedup.unique_voxel_indices,
            octree_code=oct_code_final,
        )

        # C1: Quantized + deduped XYZ, old A sliced hard-quantized attributes (isolation only)
        c1_metrics = _render_and_score_views(
            model=proxy_dedup,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
            override_feature=a_batch.quantized_feature[idx],
            override_scaling_controller=a_batch.effective_scaling_controller[idx],
            lpips_fn=lpips_fn,
        )

        # D: Quantized + deduped XYZ, re-queried Hash+MLP_h + re-quantized hard attributes (legal)
        d_snap = evaluate_stage4_snapshot(
            model=proxy_dedup,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
            eval_unquantized=True,
            lpips_fn=lpips_fn,
        )
        d_ep = proxy_dedup.predict_entropy_parameters(mode="eval", return_hash_feature=True)
        a_ep = a_batch.entropy_params
        # Recompute hash_feature for kept rows in state A to measure coordinate shift in context
        a_hash_feat_kept = model.entropy_context.hash_grid(
            xyz_src[idx], detach_coords=True
        )

        def _delta_summary(t_before: torch.Tensor, t_after: torch.Tensor) -> Dict[str, float]:
            diff = (t_after.detach() - t_before.detach()).float().abs()
            return {
                "mae": float(diff.mean().item()) if diff.numel() > 0 else 0.0,
                "max_abs": float(diff.max().item()) if diff.numel() > 0 else 0.0,
            }

        context_shift = {
            "hash_feature": _delta_summary(a_hash_feat_kept, d_ep.hash_feature),
            "feature_mean": _delta_summary(a_ep.feature_mean[idx], d_ep.feature_mean),
            "scaling_mean": _delta_summary(a_ep.scaling_mean[idx], d_ep.scaling_mean),
            "feature_std": _delta_summary(a_ep.feature_std[idx], d_ep.feature_std),
            "scaling_std": _delta_summary(a_ep.scaling_std[idx], d_ep.scaling_std),
            "feature_step": _delta_summary(a_ep.feature_step[idx], d_ep.feature_step),
            "scaling_step": _delta_summary(a_ep.scaling_step[idx], d_ep.scaling_step),
        }

        return {
            "coordinate_quantization": {
                "depth": int(depth),
                "aabb": frozen_aabb.to_dict(),
                "coord_l2_mae": float(coord_l2.mean().item()),
                "coord_l2_rmse": float(torch.sqrt((coord_l2 * coord_l2).mean()).item()),
                "coord_l2_max": float(coord_l2.max().item()),
            },
            "dedup_stats": {
                "num_original": int(dedup.stats.num_original),
                "num_unique": int(dedup.stats.num_unique_voxels),
                "num_removed": int(dedup.stats.num_duplicate_gaussians),
                "collision_ratio": float(dedup.stats.collision_ratio),
                "policy": str(policy),
            },
            "A_original_30k": a_snap,
            "B1_quant_xyz_no_dedup_old_attrs_diagnostic": {
                "is_legal_bitstream": False,
                "note": "Diagnostic isolation only: freezes old Stage 4 attributes on quantized xyz.",
                "num_gaussians": int(proxy_all.num_gaussians),
                "hard_quantized_metrics": b1_metrics,
                "rate_total_bits_per_splat": a_snap["rate_metrics"]["rate_total_bits_per_splat"],
            },
            "B2_quant_xyz_no_dedup_requeried": {
                "is_legal_bitstream": True,
                "note": "Re-queried Hash+MLP_h on quantized xyz (all N points before dedup).",
                **b2_snap,
            },
            "C1_quant_xyz_dedup_old_attrs_diagnostic": {
                "is_legal_bitstream": False,
                "note": "Diagnostic isolation only: slices old Stage 4 attributes by sorted_keep_indices.",
                "num_gaussians": int(proxy_dedup.num_gaussians),
                "hard_quantized_metrics": c1_metrics,
            },
            "D_quant_xyz_dedup_requeried_legal": {
                "is_legal_bitstream": True,
                "note": "Canonical Stage 5 start state: Morton-ordered deduped quantized xyz + fresh Hash+MLP_h + hard-quantized attributes.",
                **d_snap,
            },
            "hash_and_entropy_context_shift_A_to_D": context_shift,
        }
    finally:
        model.entropy_context.train(was_training)


@torch.no_grad()
def export_stage5_bitstreams(
    model: SmolGaussianModel,
    out_dir: str,
    context_batch_size: int = DEFAULT_CONTEXT_BATCH_SIZE,
    cuda_chunk_size: int = DEFAULT_CUDA_CHUNK_SIZE,
    mlp_dtype: str = "float32",
    verify_decode: bool = True,
    verify_subprocess: bool = True,
) -> Dict[str, Any]:
    """Export final decodable geometry.smolgeo + hash.smolhash + mlp_h.pt + features.smolac + scales.smolac.

    Requires model.geometry_committed == True and verifies lossless decoding from decoded geometry.
    """
    if not model.geometry_committed or model._committed_morton_codes is None or model.aabb is None:
        raise RuntimeError(
            "Model must have committed coordinate quantization (Stage 5) before final bitstream export."
        )
    if model.entropy_context is None:
        raise RuntimeError("entropy_context must be attached for final bitstream export.")

    os.makedirs(out_dir, exist_ok=True)
    was_training = model.entropy_context.training
    model.entropy_context.eval()
    try:
        # 1. Encode Occupancy Octree + Huffman Geometry from authoritative committed Morton codes
        geo_enc = encode_morton_codes(
            morton_codes=model._committed_morton_codes,
            aabb=model.aabb,
            depth=int(model.octree_depth),
            validate_inputs=True,
        )
        geo_path = os.path.join(out_dir, "geometry.smolgeo")
        with open(geo_path, "wb") as handle:
            handle.write(geo_enc.bitstream)

        # 2. Decode geometry cleanly and assert zero drift from committed _xyz / octree_code
        geo_dec = decode_geometry_bytes(geo_enc.bitstream, device=model.device)
        xyz_roundtrip_diff = float((geo_dec.quantized_xyz - model._xyz.detach()).abs().max().item())
        oct_roundtrip_diff = float(
            (geo_dec.octree_code - model._committed_octree_code).abs().max().item()
            if model._committed_octree_code is not None
            else 0.0
        )
        if xyz_roundtrip_diff != 0.0 or oct_roundtrip_diff != 0.0:
            raise RuntimeError(
                f"Decoded geometry.smolgeo disagrees with committed model state: "
                f"xyz_diff={xyz_roundtrip_diff}, oct_diff={oct_roundtrip_diff}."
            )

        # 3. Encode attributes using the ACTUAL DECODED quantized coordinates
        enc_bundle = encode_model_attributes_bundle(
            canonical_xyz=geo_dec.quantized_xyz,
            canonical_feature=model._feature.detach(),
            canonical_log_scaling=model._scaling_controller.detach(),
            entropy_context=model.entropy_context,
            order_mode="morton_ascending",
            mlp_dtype=str(mlp_dtype),
            context_batch_size=int(context_batch_size),
            cuda_chunk_size=int(cuda_chunk_size),
            return_int_cdf_hashes=bool(verify_decode),
            scale_param_mode=str(getattr(model, "scale_param_mode", "unordered_log")),
        )
        paths = save_attribute_bundle_dir(
            out_dir=out_dir,
            bundle=enc_bundle,
            geometry_bytes=geo_enc.bitstream,
        )

        dec_check: Optional[Dict[str, Any]] = None
        if verify_decode:
            dec_bundle = decode_model_attributes_bundle(
                canonical_xyz=geo_dec.quantized_xyz,
                hash_bytes=enc_bundle["hash_bytes"],
                mlp_h_bytes=enc_bundle["mlp_h_bytes"],
                feature_bytes=enc_bundle["feature_bytes"],
                scaling_bytes=enc_bundle["scaling_bytes"],
                codec_meta=enc_bundle["meta_bytes"],
                device=model.device,
                return_int_cdf_hashes=True,
            )
            f_sym_ok = bool(torch.equal(enc_bundle["feature_symbols"], dec_bundle["feature_symbols"]))
            s_sym_ok = bool(torch.equal(enc_bundle["scaling_symbols"], dec_bundle["scaling_symbols"]))
            f_cdf_ok = (
                enc_bundle["feature_stats"].int_cdf_hashes
                == dec_bundle["feature_decode_stats"].int_cdf_hashes
            )
            s_cdf_ok = (
                enc_bundle["scaling_stats"].int_cdf_hashes
                == dec_bundle["scaling_decode_stats"].int_cdf_hashes
            )
            if not (f_sym_ok and s_sym_ok and f_cdf_ok and s_cdf_ok):
                raise RuntimeError("Stage 5 final attribute decode verification failed.")
            dec_check = {
                "geometry_xyz_max_abs_diff": xyz_roundtrip_diff,
                "geometry_octree_code_max_abs_diff": oct_roundtrip_diff,
                "feature_symbols_exact_match": f_sym_ok,
                "scaling_symbols_exact_match": s_sym_ok,
                "feature_int_cdf_exact_match": f_cdf_ok,
                "scaling_int_cdf_exact_match": s_cdf_ok,
                "quantized_feature_max_abs_diff": float(
                    (enc_bundle["quantized_feature"] - dec_bundle["quantized_feature"]).abs().max().item()
                ),
                "effective_scaling_max_abs_diff": float(
                    (
                        enc_bundle["effective_scaling_controller"]
                        - dec_bundle["effective_scaling_controller"]
                    )
                    .abs()
                    .max()
                    .item()
                ),
            }

        subproc_check: Optional[Dict[str, Any]] = None
        if verify_subprocess:
            with tempfile.TemporaryDirectory() as tmp_out:
                out_pt = os.path.join(tmp_out, "subproc_decoded.pt")
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "utils.smol_attribute_codec",
                        "--bundle-dir",
                        out_dir,
                        "--out-pt",
                        out_pt,
                        "--device",
                        "cuda",
                        "--return-int-cdf-hashes",
                    ],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Subprocess Stage 5 decode failed:\n{proc.stderr}")
                sub_out = torch.load(out_pt, map_location="cpu")
                subproc_check = {
                    "returncode": int(proc.returncode),
                    "xyz_max_abs_diff": float(
                        (sub_out["xyz"] - geo_dec.quantized_xyz.cpu()).abs().max().item()
                    ),
                    "feature_symbols_exact_match": bool(
                        torch.equal(sub_out["feature_symbols"], enc_bundle["feature_symbols"].cpu())
                    ),
                    "scaling_symbols_exact_match": bool(
                        torch.equal(sub_out["scaling_symbols"], enc_bundle["scaling_symbols"].cpu())
                    ),
                    "quantized_feature_max_abs_diff": float(
                        (sub_out["quantized_feature"] - enc_bundle["quantized_feature"].cpu())
                        .abs()
                        .max()
                        .item()
                    ),
                    "effective_scaling_max_abs_diff": float(
                        (
                            sub_out["effective_scaling_controller"]
                            - enc_bundle["effective_scaling_controller"].cpu()
                        )
                        .abs()
                        .max()
                        .item()
                    ),
                }
                if not (
                    subproc_check["feature_symbols_exact_match"]
                    and subproc_check["scaling_symbols_exact_match"]
                ):
                    raise RuntimeError("Independent subprocess Stage 5 decode symbol mismatch.")

        num_splats = int(geo_dec.num_splats)
        geo_bytes = len(geo_enc.bitstream)
        f_stats = enc_bundle["feature_stats"]
        s_stats = enc_bundle["scaling_stats"]
        nll_sum = enc_bundle["nll_summary"]
        hash_bytes = len(enc_bundle["hash_bytes"])
        mlp_h_bytes = len(enc_bundle["mlp_h_bytes"])
        meta_bytes = len(enc_bundle["meta_bytes"])
        attr_bytes = int(f_stats.total_bytes) + int(s_stats.total_bytes)
        total_coded_excl_dec_mlps = geo_bytes + attr_bytes + hash_bytes + mlp_h_bytes + meta_bytes

        # Also measure 5 decoder MLPs FP32 state size for full context visibility (packaging done in final task)
        decoder_mlp_bytes = sum(
            int(p.numel()) * int(p.element_size()) for p in model.attribute_decoder.parameters()
        )

        return {
            "out_dir": os.path.abspath(out_dir),
            "paths": {k: os.path.abspath(v) for k, v in paths.items()},
            "num_unique_splats": num_splats,
            "mlp_dtype": str(mlp_dtype),
            "geometry_stats": geo_enc.stats.to_dict(),
            "byte_breakdown": {
                "geometry_smolgeo_bytes": geo_bytes,
                "feature_smolac_bytes": int(f_stats.total_bytes),
                "scaling_smolac_bytes": int(s_stats.total_bytes),
                "attributes_only_bytes": attr_bytes,
                "hash_smolhash_bytes": hash_bytes,
                "mlp_h_bytes": mlp_h_bytes,
                "codec_meta_bytes": meta_bytes,
                "total_coded_bytes_without_decoder_mlps": total_coded_excl_dec_mlps,
                "decoder_5_mlps_raw_fp32_param_bytes": decoder_mlp_bytes,
            },
            "bits_per_splat": {
                "geometry_actual": float(geo_bytes * 8) / float(num_splats),
                "feature_actual": float(int(f_stats.total_bytes) * 8) / float(num_splats),
                "scaling_actual": float(int(s_stats.total_bytes) * 8) / float(num_splats),
                "attributes_actual": float(attr_bytes * 8) / float(num_splats),
                "attributes_nll_estimated": float(nll_sum["rate_loss_bits_per_splat"]),
                "actual_to_nll_ratio": (
                    float(attr_bytes * 8) / float(nll_sum["total_nll_estimated_bits"])
                    if nll_sum["total_nll_estimated_bits"] > 0.0
                    else None
                ),
            },
            "decode_verification": dec_check,
            "subprocess_verification": subproc_check,
        }
    finally:
        model.entropy_context.train(was_training)
