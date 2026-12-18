"""Smol-GS Stage 4 (20k-30k) Feature Compression Training Hooks & Evaluators (Step 6.7).

Connects Step 6.3 Binary Hash Grid, Step 6.4 MLP_h, Step 6.5 Adaptive Quantization +
Gaussian NLL Rate Loss, and Step 6.6 Arithmetic Codec into SmolStageTrainer without
mutating Stage 1-3 behavior or prematurely triggering Stage 5 coordinate compression.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import warnings

import numpy as np
import torch

from gaussian_renderer.smol_renderer import render_smol
from scene.smol_gaussian_model import SmolGaussianModel
from utils.image_utils import psnr
from utils.loss_utils import ssim
from utils.smol_attribute_codec import (
    DEFAULT_CONTEXT_BATCH_SIZE,
    DEFAULT_CUDA_CHUNK_SIZE,
    canonicalize_continuous_attributes,
    decode_model_attributes_bundle,
    encode_model_attributes_bundle,
)
from utils.smol_entropy_model import (
    EntropyParameters,
    SmolEntropyContextConfig,
    SmolProbabilityMLPConfig,
)
from utils.smol_quantization import (
    CompressionForwardBatch,
    DEFAULT_ROTATION_CANON_DOMAIN,
    SmolQuantizationConfig,
    activate_quantized_scaling_controller,
    prepare_compression_batch,
    training_quantization,
    validate_rotation_canon_domain,
)
from utils.smol_scheduler import SmolCompressionHooks


def _tensor_dist_stats(tensor: torch.Tensor) -> Dict[str, Any]:
    arr = tensor.detach().float().reshape(-1).cpu().numpy()
    if arr.size == 0:
        return {"count": 0}
    q = np.quantile(arr, [0.0, 0.05, 0.5, 0.95, 1.0]).tolist()
    return {
        "shape": list(tensor.shape),
        "count": int(arr.size),
        "min": float(q[0]),
        "p05": float(q[1]),
        "median": float(q[2]),
        "p95": float(q[3]),
        "max": float(q[4]),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def _quant_error_stats(raw: torch.Tensor, quantized: torch.Tensor) -> Dict[str, float]:
    diff = (quantized.detach() - raw.detach()).float()
    abs_diff = diff.abs()
    return {
        "mae": float(abs_diff.mean().item()) if diff.numel() > 0 else 0.0,
        "rmse": float(torch.sqrt((diff * diff).mean()).item()) if diff.numel() > 0 else 0.0,
        "max_abs": float(abs_diff.max().item()) if diff.numel() > 0 else 0.0,
    }


@dataclass
class SmolFeatureCompressionConfig:
    """Persisted Stage 4 probability, quantization, and context forward configuration."""

    quant_config: SmolQuantizationConfig = field(default_factory=SmolQuantizationConfig)
    entropy_context_config: SmolEntropyContextConfig = field(
        default_factory=SmolEntropyContextConfig
    )
    chunk_size: Optional[int] = None
    detach_coords: bool = True
    feature_nll_start_step: Optional[int] = None
    rotation_canon_domain: str = DEFAULT_ROTATION_CANON_DOMAIN

    def __post_init__(self) -> None:
        if self.feature_nll_start_step is not None:
            if (
                isinstance(self.feature_nll_start_step, bool)
                or not isinstance(self.feature_nll_start_step, int)
                or self.feature_nll_start_step < 0
            ):
                raise ValueError(
                    "feature_nll_start_step must be None or an int >= 0, "
                    f"got {self.feature_nll_start_step!r}."
                )
        self.rotation_canon_domain = validate_rotation_canon_domain(self.rotation_canon_domain)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "quant_config": asdict(self.quant_config),
            "entropy_context_config": self.entropy_context_config.to_dict(),
            "chunk_size": None if self.chunk_size is None else int(self.chunk_size),
            "detach_coords": bool(self.detach_coords),
        }
        if self.feature_nll_start_step is not None:
            out["feature_nll_start_step"] = int(self.feature_nll_start_step)
        if self.rotation_canon_domain != DEFAULT_ROTATION_CANON_DOMAIN:
            out["rotation_canon_domain"] = str(self.rotation_canon_domain)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolFeatureCompressionConfig":
        q_raw = data.get("quant_config", {})
        raw_ref_ch = q_raw.get("rate_loss_ref_channels", None)
        quant_cfg = SmolQuantizationConfig(
            p_min=float(q_raw.get("p_min", 1e-6)),
            max_abs_symbol=int(q_raw.get("max_abs_symbol", (1 << 23) - 1)),
            step_min=float(q_raw.get("step_min", 1e-6)),
            std_min=float(q_raw.get("std_min", 1e-6)),
            log_base=float(q_raw.get("log_base", 2.0)),
            rate_loss_norm_mode=str(q_raw.get("rate_loss_norm_mode", "per_splat")),
            rate_loss_ref_channels=(None if raw_ref_ch is None else int(raw_ref_ch)),
        )
        ec_cfg = SmolEntropyContextConfig.from_dict(data["entropy_context_config"])
        raw_cs = data.get("chunk_size", None)
        raw_nll_start = data.get("feature_nll_start_step", None)
        return cls(
            quant_config=quant_cfg,
            entropy_context_config=ec_cfg,
            chunk_size=None if raw_cs is None else int(raw_cs),
            detach_coords=bool(data.get("detach_coords", True)),
            feature_nll_start_step=(None if raw_nll_start is None else int(raw_nll_start)),
            rotation_canon_domain=str(
                data.get("rotation_canon_domain", DEFAULT_ROTATION_CANON_DOMAIN)
            ),
        )


class SmolFeatureCompressionHooks(SmolCompressionHooks):
    """Stage 4 compression hooks connecting Hash Grid, MLP_h, Quantizer, and Gaussian NLL."""

    def __init__(self, config: Optional[SmolFeatureCompressionConfig] = None) -> None:
        self.config = config if config is not None else SmolFeatureCompressionConfig()
        self._entered_info: Optional[Dict[str, Any]] = None
        self._hash_bound_refreshed_after_warmup: bool = False

    def supports_feature_compression(self) -> bool:
        return True

    def supports_coordinate_compression(self) -> bool:
        return False

    def on_enter_feature_compression(
        self,
        model: SmolGaussianModel,
        global_step: int,
    ) -> Dict[str, Any]:
        """Attach Hash Grid + MLP_h if missing, without resetting existing Adam states.

        For explicit rotation (Scheme A), performs the one-shot exact Sigma-invariant transition
        quat [N, 4] -> Classical Rodrigues Parameters v_rp [N, 3] in [-1, 1]^3 before Stage 4 coding.
        """
        rot_conv_info: Optional[Dict[str, Any]] = None
        if model.use_explicit_rotation and model.rotation_param_mode == "quat":
            rot_conv_info = model.convert_explicit_rotation_to_rodrigues(
                canon_domain=self.config.rotation_canon_domain
            )
        expected_rot_dim = 3 if model.use_explicit_rotation else 0

        if model.entropy_context is None:
            ec_cfg = self.config.entropy_context_config
            if (
                ec_cfg.mlp_config.feat_dim != model.feat_dim
                or ec_cfg.mlp_config.rotation_dim != expected_rot_dim
            ):
                ec_cfg = SmolEntropyContextConfig(
                    mlp_config=SmolProbabilityMLPConfig(
                        input_dim=ec_cfg.mlp_config.input_dim,
                        hidden_dim=ec_cfg.mlp_config.hidden_dim,
                        num_layers=ec_cfg.mlp_config.num_layers,
                        feat_dim=model.feat_dim,
                        q_base_feature=ec_cfg.mlp_config.q_base_feature,
                        q_base_scaling=ec_cfg.mlp_config.q_base_scaling,
                        sigma_min=ec_cfg.mlp_config.sigma_min,
                        q_min=ec_cfg.mlp_config.q_min,
                        scale_step_mode=ec_cfg.mlp_config.scale_step_mode,
                        q_base_s1=ec_cfg.mlp_config.q_base_s1,
                        q_base_delta=ec_cfg.mlp_config.q_base_delta,
                        rotation_dim=expected_rot_dim,
                        q_base_rotation=ec_cfg.mlp_config.q_base_rotation,
                        gmm_components=ec_cfg.mlp_config.gmm_components,
                    ),
                    mlp_h_lr_init=ec_cfg.mlp_h_lr_init,
                    mlp_h_lr_final=ec_cfg.mlp_h_lr_final,
                    lr_horizon=ec_cfg.lr_horizon,
                    lr_start_step=ec_cfg.lr_start_step,
                    context_mode=ec_cfg.context_mode,
                    pos_hidden_dim=ec_cfg.pos_hidden_dim,
                    knn_k=ec_cfg.knn_k,
                    cross_k=ec_cfg.cross_k,
                    cross_attn_mode=ec_cfg.cross_attn_mode,
                    hier_feature_context=ec_cfg.hier_feature_context,
                    hier_detach_ref_feat=ec_cfg.hier_detach_ref_feat,
                    hier_local_rot_frame=ec_cfg.hier_local_rot_frame,
                    morton_window=ec_cfg.morton_window,
                    topology_refresh_interval=ec_cfg.topology_refresh_interval,
                )
                self.config.entropy_context_config = ec_cfg
            model.attach_entropy_context(
                config=ec_cfg,
                init_hash_bound=False,
                register_in_optimizer=True,
            )
            newly_attached = True
        else:
            model.verify_optimizer_registration()
            newly_attached = False

        model.entropy_context.train()
        info = {
            "global_step": int(global_step),
            "newly_attached": bool(newly_attached),
            "num_gaussians": int(model.num_gaussians),
            "context_mode": str(model.entropy_context.context_mode),
            "hash_bound": None,
            "rotation_conversion": rot_conv_info,
        }
        self._entered_info = info
        return info

    def prepare_feature_compression_step(
        self,
        model: SmolGaussianModel,
        global_step: int,
        generator: Optional[torch.Generator] = None,
        compute_stats: bool = True,
    ) -> CompressionForwardBatch:
        if model.entropy_context is None:
            raise RuntimeError(
                "entropy_context is not attached. Call on_enter_feature_compression() first."
            )
        if not model.entropy_context.training:
            model.entropy_context.train()

        nll_start = self.config.feature_nll_start_step
        if nll_start is not None and int(global_step) < int(nll_start):
            mlp_cfg = model.entropy_context.mlp_h.config
            raw_f = model.get_feature
            raw_s = model.get_scaling_controller_raw
            n_pts = int(raw_f.shape[0])
            c_dim = int(raw_f.shape[1])
            f_step = torch.full(
                (n_pts, 1),
                float(mlp_cfg.q_base_feature),
                dtype=raw_f.dtype,
                device=raw_f.device,
            )
            if mlp_cfg.scale_step_mode == "dual":
                s_step = torch.empty((n_pts, 3), dtype=raw_s.dtype, device=raw_s.device)
                s_step[:, 0] = float(mlp_cfg.effective_q_base_s1)
                s_step[:, 1:] = float(mlp_cfg.effective_q_base_delta)
                s_adj_zeros = torch.zeros((n_pts, 2), dtype=raw_s.dtype, device=raw_s.device)
            else:
                s_step = torch.full(
                    (n_pts, 1),
                    float(mlp_cfg.q_base_scaling),
                    dtype=raw_s.dtype,
                    device=raw_s.device,
                )
                s_adj_zeros = torch.zeros((n_pts, 1), dtype=raw_s.dtype, device=raw_s.device)
            quantized_feature = training_quantization(raw_f, f_step, generator=generator)
            quantized_log_scaling = training_quantization(raw_s, s_step, generator=generator)
            has_rot = bool(model.use_explicit_rotation) and int(mlp_cfg.rotation_dim) > 0
            quantized_rot: Optional[torch.Tensor] = None
            r_step: Optional[torch.Tensor] = None
            r_mean: Optional[torch.Tensor] = None
            r_std: Optional[torch.Tensor] = None
            r_adj: Optional[torch.Tensor] = None
            if has_rot:
                raw_r = model.get_rotation_raw
                assert raw_r is not None
                r_step = torch.full(
                    (n_pts, 1),
                    float(mlp_cfg.q_base_rotation),
                    dtype=raw_r.dtype,
                    device=raw_r.device,
                )
                quantized_rot = training_quantization(raw_r, r_step, generator=generator)
                r_mean = torch.zeros((n_pts, int(mlp_cfg.rotation_dim)), dtype=raw_r.dtype, device=raw_r.device)
                r_std = torch.ones((n_pts, int(mlp_cfg.rotation_dim)), dtype=raw_r.dtype, device=raw_r.device)
                r_adj = torch.zeros((n_pts, 1), dtype=raw_r.dtype, device=raw_r.device)
            effective_scaling = activate_quantized_scaling_controller(
                quantized_log_scaling,
                check_finite=bool(compute_stats),
                scale_param_mode=str(getattr(model, "scale_param_mode", "unordered_log")),
                clamp_deltas_nonneg=True,
            )
            ep = EntropyParameters(
                feature_mean=torch.zeros((n_pts, c_dim), dtype=raw_f.dtype, device=raw_f.device),
                feature_std=torch.ones((n_pts, c_dim), dtype=raw_f.dtype, device=raw_f.device),
                scaling_mean=torch.zeros((n_pts, 3), dtype=raw_s.dtype, device=raw_s.device),
                scaling_std=torch.ones((n_pts, 3), dtype=raw_s.dtype, device=raw_s.device),
                feature_quant_adjustment=torch.zeros((n_pts, 1), dtype=raw_f.dtype, device=raw_f.device),
                scaling_quant_adjustment=s_adj_zeros,
                feature_step=f_step,
                scaling_step=s_step,
                rotation_mean=r_mean,
                rotation_std=r_std,
                rotation_quant_adjustment=r_adj,
                rotation_step=r_step,
                mode="train",
                scale_step_mode=mlp_cfg.scale_step_mode,
            )
            zero = torch.zeros((), dtype=raw_f.dtype, device=raw_f.device)
            unit = (
                "bits/element"
                if self.config.quant_config.rate_loss_norm_mode == "per_element"
                else "bits/splat"
            )
            warmup_stats: Dict[str, Any] = {
                "nll_warmup": True,
                "p_min": float(self.config.quant_config.p_min),
                "q_base_feature": float(mlp_cfg.q_base_feature),
                "q_base_scaling": float(mlp_cfg.q_base_scaling),
            }
            if has_rot:
                warmup_stats["q_base_rotation"] = float(mlp_cfg.q_base_rotation)
            if mlp_cfg.scale_step_mode == "dual":
                warmup_stats["q_base_s1"] = float(mlp_cfg.effective_q_base_s1)
                warmup_stats["q_base_delta"] = float(mlp_cfg.effective_q_base_delta)
            return CompressionForwardBatch(
                mode="train",
                xyz=model.get_xyz,
                entropy_params=ep,
                quantized_feature=quantized_feature,
                quantized_log_scaling=quantized_log_scaling,
                effective_scaling_controller=effective_scaling,
                feature_symbols=None,
                scaling_symbols=None,
                rate_loss=zero,
                rate_f=zero,
                rate_s=zero,
                likelihood_f=torch.ones((0, c_dim), dtype=raw_f.dtype, device=raw_f.device),
                likelihood_s=torch.ones((0, 3), dtype=raw_s.dtype, device=raw_s.device),
                lower_bound_stats=warmup_stats,
                eq7_diagnostic=None,
                unit=unit,
                quantized_rotation=quantized_rot,
                rotation_symbols=None,
                rate_r=(zero if has_rot else None),
                likelihood_r=(
                    torch.ones((0, int(mlp_cfg.rotation_dim)), dtype=raw_f.dtype, device=raw_f.device)
                    if has_rot
                    else None
                ),
            )

        if model.entropy_context.uses_geom_cache:
            ec = model.entropy_context
            cache = ec.geom_cache
            if model.geometry_committed:
                if (
                    cache is None
                    or (not cache.is_frozen)
                    or cache.num_pts != int(model.num_gaussians)
                    or cache.pos_feats.device != model.get_xyz.device
                ):
                    ec.refresh_geometry_cache(
                        xyz=model.get_xyz.detach(),
                        aabb=model.aabb,
                        morton_codes=model._committed_morton_codes,
                        depth=int(model.octree_depth),
                        freeze=True,
                        step=int(global_step),
                    )
            else:
                refresh_iv = int(ec.config.topology_refresh_interval)
                need_refresh = (
                    cache is None
                    or cache.num_pts != int(model.num_gaussians)
                    or cache.pos_feats.device != model.get_xyz.device
                    or cache.built_step < 0
                    or (int(global_step) - int(cache.built_step)) >= refresh_iv
                )
                if need_refresh:
                    ec.refresh_geometry_cache(
                        xyz=model.get_xyz.detach(),
                        aabb=model.aabb,
                        morton_codes=None,
                        depth=int(model.octree_depth),
                        freeze=False,
                        step=int(global_step),
                    )

        batch = prepare_compression_batch(
            model=model,
            mode="train",
            generator=generator,
            chunk_size=self.config.chunk_size,
            detach_coords=self.config.detach_coords,
            p_min=self.config.quant_config.p_min,
            max_abs_symbol=self.config.quant_config.max_abs_symbol,
            include_eq7_diagnostic=False,
            check_finite_scaling=bool(compute_stats),
            check_symbol_bounds=False,
            compute_stats=bool(compute_stats),
            return_stats=False,
            rate_loss_norm_mode=self.config.quant_config.rate_loss_norm_mode,
            rate_loss_ref_channels=self.config.quant_config.rate_loss_ref_channels,
        )
        if compute_stats and model.num_gaussians > 0:
            with torch.no_grad():
                max_limit = int(self.config.quant_config.max_abs_symbol)
                f_step = batch.entropy_params.feature_step.detach()
                s_step = batch.entropy_params.scaling_step.detach()
                max_abs_f = int(torch.round(model.get_feature.detach() / f_step).abs().max().item())
                max_abs_s = int(torch.round(model.get_scaling_controller_raw.detach() / s_step).abs().max().item())
                batch.lower_bound_stats["feature_max_abs_symbol"] = max_abs_f
                batch.lower_bound_stats["scaling_max_abs_symbol"] = max_abs_s
                max_abs_r = 0
                if (
                    model.use_explicit_rotation
                    and model.get_rotation_raw is not None
                    and batch.entropy_params.rotation_step is not None
                ):
                    r_step = batch.entropy_params.rotation_step.detach()
                    r_val_for_bound = (
                        batch.coded_rotation.detach()
                        if batch.coded_rotation is not None
                        else model.get_rotation_raw.detach()
                    )
                    max_abs_r = int(torch.round(r_val_for_bound / r_step).abs().max().item())
                    batch.lower_bound_stats["rotation_max_abs_symbol"] = max_abs_r
                warn_thresh = int(0.8 * max_limit)
                if max_abs_f > warn_thresh or max_abs_s > warn_thresh or max_abs_r > warn_thresh:
                    warnings.warn(
                        f"Quantized symbol magnitude approaching/exceeding arithmetic limit {max_limit} "
                        f"at step {global_step}: feature_max_abs={max_abs_f}, scaling_max_abs={max_abs_s}, "
                        f"rotation_max_abs={max_abs_r}.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        return batch

    def compute_feature_rate_loss(
        self,
        model: SmolGaussianModel,
        render_pkg: Dict[str, Any],
        global_step: int,
        lambda_q: float,
        compression_batch: Optional[CompressionForwardBatch] = None,
    ) -> Dict[str, Any]:
        if compression_batch is None:
            raise ValueError(
                "compression_batch must be provided so Renderer and NLL share the exact same quantized proxy."
            )
        nll_start = self.config.feature_nll_start_step
        if nll_start is not None and int(global_step) < int(nll_start):
            weighted = compression_batch.rate_loss * 0.0
        else:
            weighted = float(lambda_q) * compression_batch.rate_loss
        return {
            "rate_f": compression_batch.rate_f,
            "rate_s": compression_batch.rate_s,
            "rate_r": compression_batch.rate_r,
            "rate_loss": compression_batch.rate_loss,
            "weighted_rate_loss": weighted,
            "lower_bound_stats": compression_batch.lower_bound_stats,
            "unit": compression_batch.unit,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format_name": "smol_feature_compression_hooks",
            "format_version": 1,
            "config": self.config.to_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("format_name") != "smol_feature_compression_hooks":
            raise ValueError(
                f"Invalid feature compression hook state: {state.get('format_name')!r}."
            )
        if int(state.get("format_version", -1)) != 1:
            raise ValueError(
                f"Unsupported feature compression hook version: {state.get('format_version')!r}."
            )
        self.config = SmolFeatureCompressionConfig.from_dict(state["config"])


@torch.no_grad()
def _render_and_score_views(
    model: SmolGaussianModel,
    test_cams: Sequence[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    use_prefilter: bool,
    override_feature: Optional[torch.Tensor] = None,
    override_scaling_controller: Optional[torch.Tensor] = None,
    override_rotation: Optional[torch.Tensor] = None,
    lpips_fn: Optional[Any] = None,
) -> Dict[str, float]:
    psnr_vals: List[float] = []
    ssim_vals: List[float] = []
    lpips_vals: List[float] = []
    for cam in test_cams:
        pkg = render_smol(
            viewpoint_camera=cam,
            pc=model,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
            override_feature=override_feature,
            override_scaling_controller=override_scaling_controller,
            override_rotation=override_rotation,
            retain_grad=False,
        )
        rendered = torch.clamp(pkg["render"], 0.0, 1.0)
        gt = torch.clamp(cam.original_image.to(rendered.device), 0.0, 1.0)
        psnr_vals.append(float(psnr(rendered.unsqueeze(0), gt.unsqueeze(0)).mean().item()))
        ssim_vals.append(float(ssim(rendered, gt).item()))
        if lpips_fn is not None:
            lp_val = lpips_fn(rendered.unsqueeze(0) * 2.0 - 1.0, gt.unsqueeze(0) * 2.0 - 1.0)
            lpips_vals.append(float(lp_val.mean().item()))

    res = {
        "num_views": int(len(test_cams)),
        "psnr": float(np.mean(psnr_vals)) if psnr_vals else 0.0,
        "ssim": float(np.mean(ssim_vals)) if ssim_vals else 0.0,
    }
    if lpips_fn is not None:
        res["lpips"] = float(np.mean(lpips_vals)) if lpips_vals else 0.0
    return res


@torch.no_grad()
def evaluate_stage4_snapshot(
    model: SmolGaussianModel,
    test_cams: Sequence[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    use_prefilter: bool = True,
    eval_unquantized: bool = False,
    lpips_fn: Optional[Any] = None,
    p_min: float = 1e-6,
) -> Dict[str, Any]:
    """Evaluate hard-quantized test quality, quantization error, NLL rate, and distributions."""
    if model.entropy_context is None:
        raise RuntimeError("entropy_context must be attached for Stage 4 evaluation.")

    was_training = model.entropy_context.training
    model.entropy_context.eval()
    try:
        if model.entropy_context.uses_geom_cache:
            ec = model.entropy_context
            cache = ec.geom_cache
            cur_step = int(getattr(model, "current_iteration", -1))
            if model.geometry_committed:
                if (
                    cache is None
                    or (not cache.is_frozen)
                    or cache.num_pts != int(model.num_gaussians)
                    or cache.pos_feats.device != model.get_xyz.device
                ):
                    ec.refresh_geometry_cache(
                        xyz=model.get_xyz.detach(),
                        aabb=model.aabb,
                        morton_codes=model._committed_morton_codes,
                        depth=int(model.octree_depth),
                        freeze=True,
                        step=cur_step,
                    )
            else:
                ec.refresh_geometry_cache(
                    xyz=model.get_xyz.detach(),
                    aabb=model.aabb,
                    morton_codes=None,
                    depth=int(model.octree_depth),
                    freeze=False,
                    step=cur_step,
                )

        batch = prepare_compression_batch(
            model=model,
            mode="eval_hard",
            detach_coords=True,
            p_min=float(p_min),
            include_eq7_diagnostic=True,
            check_finite_scaling=True,
            check_symbol_bounds=True,
            compute_stats=True,
            return_stats=True,
        )
        hard_metrics = _render_and_score_views(
            model=model,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
            override_feature=batch.quantized_feature,
            override_scaling_controller=batch.effective_scaling_controller,
            override_rotation=batch.quantized_rotation,
            lpips_fn=lpips_fn,
        )
        unq_metrics = None
        if eval_unquantized:
            unq_metrics = _render_and_score_views(
                model=model,
                test_cams=test_cams,
                pipe=pipe,
                bg_color=bg_color,
                use_prefilter=bool(use_prefilter),
                override_feature=None,
                override_scaling_controller=None,
                lpips_fn=lpips_fn,
            )

        feat_err = _quant_error_stats(model.get_feature, batch.quantized_feature)
        log_s_err = _quant_error_stats(
            model.get_scaling_controller_raw, batch.quantized_log_scaling
        )
        phys_s_err = _quant_error_stats(
            model.get_scaling_controller, batch.effective_scaling_controller
        )

        ep = batch.entropy_params
        return {
            "num_gaussians": int(model.num_gaussians),
            "hard_quantized_metrics": hard_metrics,
            "unquantized_metrics": unq_metrics,
            "rate_metrics": {
                "rate_f_bits_per_splat": float(batch.rate_f.item()),
                "rate_s_bits_per_splat": float(batch.rate_s.item()),
                "rate_total_bits_per_splat": float(batch.rate_loss.item()),
                "unit": batch.unit,
                "lower_bound_stats": dict(batch.lower_bound_stats),
                "eq7_diagnostic": dict(batch.eq7_diagnostic)
                if batch.eq7_diagnostic is not None
                else None,
            },
            "quantization_errors": {
                "feature": feat_err,
                "scaling_log_space": log_s_err,
                "scaling_physical_space": phys_s_err,
            },
            "distributions": {
                "feature_step": _tensor_dist_stats(ep.feature_step),
                "scaling_step": _tensor_dist_stats(ep.scaling_step),
                "scaling_step_s1": _tensor_dist_stats(ep.scaling_step_s1),
                "scaling_step_delta": _tensor_dist_stats(ep.scaling_step_delta),
                "feature_std": _tensor_dist_stats(ep.feature_std),
                "scaling_std": _tensor_dist_stats(ep.scaling_std),
                "feature_mean": _tensor_dist_stats(ep.feature_mean),
                "scaling_mean": _tensor_dist_stats(ep.scaling_mean),
            },
            "symbol_ranges": {
                "feature_min": int(batch.feature_symbols.min().item()),
                "feature_max": int(batch.feature_symbols.max().item()),
                "scaling_min": int(batch.scaling_symbols.min().item()),
                "scaling_max": int(batch.scaling_symbols.max().item()),
            },
        }
    finally:
        model.entropy_context.train(was_training)


@torch.no_grad()
def run_real_attribute_bitrate_snapshot(
    model: SmolGaussianModel,
    context_batch_size: int = DEFAULT_CONTEXT_BATCH_SIZE,
    cuda_chunk_size: int = DEFAULT_CUDA_CHUNK_SIZE,
    mlp_dtype: str = "float32",
    verify_decode: bool = True,
) -> Dict[str, Any]:
    """Run non-destructive real arithmetic encoding over current continuous-order attributes.

    Does NOT quantize/deduplicate final geometry and does NOT represent full Smol-GS size.
    """
    if model.entropy_context is None:
        raise RuntimeError("entropy_context must be attached for real bitrate snapshot.")

    was_training = model.entropy_context.training
    model.entropy_context.eval()
    try:
        canon = canonicalize_continuous_attributes(
            xyz=model._xyz.detach(),
            feature=model._feature.detach(),
            scaling_controller_raw=model._scaling_controller.detach(),
        )
        enc = encode_model_attributes_bundle(
            canonical_xyz=canon.xyz,
            canonical_feature=canon.feature,
            canonical_log_scaling=canon.scaling_controller_raw,
            entropy_context=model.entropy_context,
            order_mode=canon.order_mode,
            mlp_dtype=mlp_dtype,
            context_batch_size=int(context_batch_size),
            cuda_chunk_size=int(cuda_chunk_size),
            return_int_cdf_hashes=bool(verify_decode),
            scale_param_mode=str(getattr(model, "scale_param_mode", "unordered_log")),
        )

        decode_verification: Optional[Dict[str, Any]] = None
        if verify_decode:
            dec = decode_model_attributes_bundle(
                canonical_xyz=canon.xyz,
                hash_bytes=enc["hash_bytes"],
                mlp_h_bytes=enc["mlp_h_bytes"],
                feature_bytes=enc["feature_bytes"],
                scaling_bytes=enc["scaling_bytes"],
                codec_meta=enc["meta_bytes"],
                device=model.device,
                return_int_cdf_hashes=True,
            )
            f_sym_ok = bool(torch.equal(enc["feature_symbols"], dec["feature_symbols"]))
            s_sym_ok = bool(torch.equal(enc["scaling_symbols"], dec["scaling_symbols"]))
            f_cdf_ok = (
                enc["feature_stats"].int_cdf_hashes == dec["feature_decode_stats"].int_cdf_hashes
            )
            s_cdf_ok = (
                enc["scaling_stats"].int_cdf_hashes == dec["scaling_decode_stats"].int_cdf_hashes
            )
            if not (f_sym_ok and s_sym_ok and f_cdf_ok and s_cdf_ok):
                raise RuntimeError("Real attribute arithmetic decode verification failed.")
            decode_verification = {
                "feature_symbols_exact_match": f_sym_ok,
                "scaling_symbols_exact_match": s_sym_ok,
                "feature_int_cdf_exact_match": f_cdf_ok,
                "scaling_int_cdf_exact_match": s_cdf_ok,
                "quantized_feature_max_abs_diff": float(
                    (enc["quantized_feature"] - dec["quantized_feature"]).abs().max().item()
                ),
                "effective_scaling_max_abs_diff": float(
                    (
                        enc["effective_scaling_controller"]
                        - dec["effective_scaling_controller"]
                    )
                    .abs()
                    .max()
                    .item()
                ),
                "total_decode_ms": float(dec["total_decode_time_ms"]),
            }

        f_stats = enc["feature_stats"]
        s_stats = enc["scaling_stats"]
        nll_sum = enc["nll_summary"]
        num_pts = int(model.num_gaussians)
        attr_total_bytes = int(f_stats.total_bytes) + int(s_stats.total_bytes)
        attr_total_bits = attr_total_bytes * 8
        entropy_meta_bytes = len(enc["mlp_h_bytes"]) + len(enc["meta_bytes"])
        total_with_hash_meta = attr_total_bytes + len(enc["hash_bytes"]) + entropy_meta_bytes

        return {
            "scope": "attribute_and_entropy_context_only_continuous_geometry_not_full_model_size",
            "order_mode": canon.order_mode,
            "num_gaussians": num_pts,
            "nll_estimated_bits": {
                "feature_bits": float(nll_sum["feature_nll_estimated_bits"]),
                "scaling_bits": float(nll_sum["scaling_nll_estimated_bits"]),
                "total_bits": float(nll_sum["total_nll_estimated_bits"]),
                "bits_per_splat": float(nll_sum["rate_loss_bits_per_splat"]),
            },
            "actual_bytes": {
                "feature_smolac_bytes": int(f_stats.total_bytes),
                "feature_payload_bytes": int(f_stats.raw_payload_bytes),
                "feature_header_and_chunk_bytes": int(f_stats.metadata_and_header_bytes),
                "scaling_smolac_bytes": int(s_stats.total_bytes),
                "scaling_payload_bytes": int(s_stats.raw_payload_bytes),
                "scaling_header_and_chunk_bytes": int(s_stats.metadata_and_header_bytes),
                "attributes_only_bytes": attr_total_bytes,
                "hash_grid_bytes": len(enc["hash_bytes"]),
                "mlp_h_bytes": len(enc["mlp_h_bytes"]),
                "codec_meta_bytes": len(enc["meta_bytes"]),
                "entropy_model_metadata_bytes": entropy_meta_bytes,
                "total_attr_and_entropy_bytes": total_with_hash_meta,
            },
            "actual_bits": {
                "feature_actual_bits": int(f_stats.total_bytes) * 8,
                "scaling_actual_bits": int(s_stats.total_bytes) * 8,
                "attributes_actual_bits": attr_total_bits,
                "actual_attr_bits_per_splat": float(attr_total_bits) / float(max(1, num_pts)),
                "actual_to_nll_ratio": (
                    float(attr_total_bits) / float(nll_sum["total_nll_estimated_bits"])
                    if nll_sum["total_nll_estimated_bits"] > 0.0
                    else None
                ),
            },
            "blocks": {
                "feature_num_blocks": int(f_stats.num_blocks),
                "scaling_num_blocks": int(s_stats.num_blocks),
            },
            "total_encode_ms": float(enc["total_encode_time_ms"]),
            "decode_verification": decode_verification,
        }
    finally:
        model.entropy_context.train(was_training)
