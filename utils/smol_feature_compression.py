"""Smol-GS Stage 4 (20k-30k) Feature Compression Training Hooks & Evaluators (Step 6.7).

Connects Step 6.3 Binary Hash Grid, Step 6.4 MLP_h, Step 6.5 Adaptive Quantization +
Gaussian NLL Rate Loss, and Step 6.6 Arithmetic Codec into SmolStageTrainer without
mutating Stage 1-3 behavior or prematurely triggering Stage 5 coordinate compression.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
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
from utils.smol_geom_context import (
    _d2_local_quant_global_impl,
    get_compiled_d2_lqg_cached,
    should_use_compiled_gmkc,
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
    entropy_update_interval: int = 1
    entropy_stride_scale_lambda: bool = True
    entropy_step_recon_scale: bool = True
    entropy_scu_cached_rot_mode: str = "local_d2"
    entropy_dense_warmup_steps: int = 200
    entropy_stage5_start_step: Optional[int] = None
    entropy_target_steps: Optional[int] = None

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
        if (
            isinstance(self.entropy_update_interval, bool)
            or not isinstance(self.entropy_update_interval, int)
            or self.entropy_update_interval < 1
        ):
            raise ValueError(
                "entropy_update_interval must be an int >= 1, "
                f"got {self.entropy_update_interval!r}."
            )
        if (
            isinstance(self.entropy_dense_warmup_steps, bool)
            or not isinstance(self.entropy_dense_warmup_steps, int)
            or self.entropy_dense_warmup_steps < 0
        ):
            raise ValueError(
                "entropy_dense_warmup_steps must be an int >= 0, "
                f"got {self.entropy_dense_warmup_steps!r}."
            )
        if self.entropy_stage5_start_step is not None:
            if (
                isinstance(self.entropy_stage5_start_step, bool)
                or not isinstance(self.entropy_stage5_start_step, int)
                or self.entropy_stage5_start_step < 0
            ):
                raise ValueError(
                    "entropy_stage5_start_step must be None or an int >= 0, "
                    f"got {self.entropy_stage5_start_step!r}."
                )
        if self.entropy_target_steps is not None:
            if (
                isinstance(self.entropy_target_steps, bool)
                or not isinstance(self.entropy_target_steps, int)
                or self.entropy_target_steps < 0
            ):
                raise ValueError(
                    "entropy_target_steps must be None or an int >= 0, "
                    f"got {self.entropy_target_steps!r}."
                )
        self.entropy_stride_scale_lambda = bool(self.entropy_stride_scale_lambda)
        self.entropy_step_recon_scale = bool(self.entropy_step_recon_scale)
        rot_mode = str(self.entropy_scu_cached_rot_mode)
        if rot_mode not in ("local_d2", "global_iso"):
            raise ValueError(
                "entropy_scu_cached_rot_mode must be 'local_d2' or 'global_iso', "
                f"got {self.entropy_scu_cached_rot_mode!r}."
            )
        self.entropy_scu_cached_rot_mode = rot_mode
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
        if int(self.entropy_update_interval) != 1:
            out["entropy_update_interval"] = int(self.entropy_update_interval)
        if not bool(self.entropy_stride_scale_lambda):
            out["entropy_stride_scale_lambda"] = False
        if not bool(self.entropy_step_recon_scale):
            out["entropy_step_recon_scale"] = False
        if str(self.entropy_scu_cached_rot_mode) != "local_d2":
            out["entropy_scu_cached_rot_mode"] = str(self.entropy_scu_cached_rot_mode)
        if int(self.entropy_dense_warmup_steps) != 200:
            out["entropy_dense_warmup_steps"] = int(self.entropy_dense_warmup_steps)
        if self.entropy_stage5_start_step is not None:
            out["entropy_stage5_start_step"] = int(self.entropy_stage5_start_step)
        if self.entropy_target_steps is not None:
            out["entropy_target_steps"] = int(self.entropy_target_steps)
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
        raw_s5_start = data.get("entropy_stage5_start_step", None)
        raw_target_steps = data.get("entropy_target_steps", None)
        return cls(
            quant_config=quant_cfg,
            entropy_context_config=ec_cfg,
            chunk_size=None if raw_cs is None else int(raw_cs),
            detach_coords=bool(data.get("detach_coords", True)),
            feature_nll_start_step=(None if raw_nll_start is None else int(raw_nll_start)),
            rotation_canon_domain=str(
                data.get("rotation_canon_domain", DEFAULT_ROTATION_CANON_DOMAIN)
            ),
            entropy_update_interval=int(data.get("entropy_update_interval", 1)),
            entropy_stride_scale_lambda=bool(data.get("entropy_stride_scale_lambda", True)),
            entropy_step_recon_scale=bool(data.get("entropy_step_recon_scale", True)),
            entropy_scu_cached_rot_mode=str(data.get("entropy_scu_cached_rot_mode", "local_d2")),
            entropy_dense_warmup_steps=int(data.get("entropy_dense_warmup_steps", 200)),
            entropy_stage5_start_step=(None if raw_s5_start is None else int(raw_s5_start)),
            entropy_target_steps=(None if raw_target_steps is None else int(raw_target_steps)),
        )


class SmolFeatureCompressionHooks(SmolCompressionHooks):
    """Stage 4 compression hooks connecting Hash Grid, MLP_h, Quantizer, and Gaussian NLL."""

    def __init__(self, config: Optional[SmolFeatureCompressionConfig] = None) -> None:
        self.config = config if config is not None else SmolFeatureCompressionConfig()
        self._entered_info: Optional[Dict[str, Any]] = None
        self._hash_bound_refreshed_after_warmup: bool = False
        self._strided_cache: Optional[Dict[str, Any]] = None
        self._stage5_enter_step: Optional[int] = None
        self._last_step_rate_weight_scale: float = 1.0

    def clear_strided_cache(self, reset_stage5_enter: bool = False) -> None:
        """Invalidate ephemeral runtime SCU step/frame cache (never persisted in checkpoints)."""
        self._strided_cache = None
        if reset_stage5_enter:
            self._stage5_enter_step = None

    def _is_in_dense_window(self, global_step: int) -> bool:
        warmup = int(self.config.entropy_dense_warmup_steps)
        if warmup <= 0:
            return False
        step = int(global_step)
        nll_start = (
            int(self.config.feature_nll_start_step)
            if self.config.feature_nll_start_step is not None
            else 0
        )
        if nll_start <= step < (nll_start + warmup):
            return True
        half_w = min(100, warmup // 2)
        if half_w > 0:
            s5_start = (
                self._stage5_enter_step
                if self._stage5_enter_step is not None
                else self.config.entropy_stage5_start_step
            )
            if s5_start is not None and int(s5_start) <= step < (int(s5_start) + half_w):
                return True
            target_s = self.config.entropy_target_steps
            if target_s is not None and step >= (int(target_s) - half_w):
                return True
        return False

    def _resolve_strided_step(
        self,
        model: SmolGaussianModel,
        global_step: int,
        geom_cache_refreshed: bool,
    ) -> Tuple[bool, float]:
        """Return (is_active, rate_weight_scale) for Strided Context Update (SCU)."""
        k = int(self.config.entropy_update_interval)
        if k <= 1:
            return True, 1.0
        if self._is_in_dense_window(global_step):
            return True, 1.0
        nll_start = (
            int(self.config.feature_nll_start_step)
            if self.config.feature_nll_start_step is not None
            else 0
        )
        if (int(global_step) - nll_start) % k == 0:
            scale = float(k) if bool(self.config.entropy_stride_scale_lambda) else 1.0
            return True, scale
        cached = self._strided_cache
        ec = model.entropy_context
        geom_cache_id = id(ec.geom_cache) if (ec is not None and ec.uses_geom_cache) else None
        cache_valid = (
            cached is not None
            and (not geom_cache_refreshed)
            and int(cached["num_pts"]) == int(model.num_gaussians)
            and cached["device"] == model.get_feature.device
            and bool(cached["geometry_committed"]) == bool(model.geometry_committed)
            and cached["geom_cache_id"] == geom_cache_id
        )
        if not cache_valid:
            return True, 1.0
        return False, 0.0

    def _prepare_strided_cached_batch(
        self,
        model: SmolGaussianModel,
        cached: Dict[str, Any],
        generator: Optional[torch.Generator],
        compute_stats: bool,
    ) -> CompressionForwardBatch:
        """Option R1 cached step: exact uniform noise for feature/scale + local D2 noise for rotation."""
        mlp_cfg = model.entropy_context.mlp_h.config
        raw_f = model.get_feature
        raw_s = model.get_scaling_controller_raw
        n_pts = int(raw_f.shape[0])
        c_dim = int(raw_f.shape[1])
        f_step = cached["f_step"]
        s_step = cached["s_step"]
        quantized_feature = training_quantization(raw_f, f_step, generator=generator)
        quantized_log_scaling = training_quantization(raw_s, s_step, generator=generator)
        effective_scaling = activate_quantized_scaling_controller(
            quantized_log_scaling,
            check_finite=bool(compute_stats),
            scale_param_mode=str(getattr(model, "scale_param_mode", "unordered_log")),
            clamp_deltas_nonneg=True,
        )

        has_rot = bool(cached["has_rot"])
        local_rot = bool(cached["local_rot"])
        r_step: Optional[torch.Tensor] = cached["r_step"]
        q_loc: Optional[torch.Tensor] = cached["q_loc"]
        quantized_rot: Optional[torch.Tensor] = None
        coded_rot: Optional[torch.Tensor] = None
        if has_rot:
            raw_r = model.get_rotation_raw
            assert raw_r is not None and r_step is not None
            use_local_d2 = (
                local_rot
                and q_loc is not None
                and n_pts > 0
                and str(self.config.entropy_scu_cached_rot_mode) == "local_d2"
            )
            if use_local_d2:
                with torch.cuda.amp.autocast(enabled=False):
                    if generator is not None:
                        u_r = (
                            torch.rand(
                                raw_r.shape,
                                dtype=raw_r.dtype,
                                device=raw_r.device,
                                generator=generator,
                            )
                            - 0.5
                        )
                    else:
                        u_r = torch.rand_like(raw_r) - 0.5
                    k_d2_cached = (
                        get_compiled_d2_lqg_cached()
                        if should_use_compiled_gmkc(n_pts, raw_r.is_cuda)
                        else None
                    )
                    if k_d2_cached is not None:
                        coded_rot, quantized_rot = k_d2_cached(raw_r, q_loc, r_step, u_r)
                    else:
                        coded_rot, quantized_rot = _d2_local_quant_global_impl(
                            raw_r, q_loc, r_step, u_r
                        )
            else:
                r_step_eff = (
                    r_step.mean(dim=-1, keepdim=True)
                    if (local_rot and r_step.shape[1] == 3)
                    else r_step
                )
                quantized_rot = training_quantization(raw_r, r_step_eff, generator=generator)
                coded_rot = quantized_rot

        zero = torch.zeros((), dtype=raw_f.dtype, device=raw_f.device)
        z1 = zero.view(1, 1)
        o1 = torch.ones((1, 1), dtype=raw_f.dtype, device=raw_f.device)
        s_adj_dim = 2 if mlp_cfg.scale_step_mode == "dual" else 1
        r_dim = int(mlp_cfg.rotation_dim)
        r_adj_dim = int(r_step.shape[1]) if (has_rot and r_step is not None) else 1
        ep = EntropyParameters(
            feature_mean=z1.expand(n_pts, c_dim),
            feature_std=o1.expand(n_pts, c_dim),
            scaling_mean=z1.expand(n_pts, 3),
            scaling_std=o1.expand(n_pts, 3),
            feature_quant_adjustment=z1.expand(n_pts, 1),
            scaling_quant_adjustment=z1.expand(n_pts, s_adj_dim),
            feature_step=f_step,
            scaling_step=s_step,
            rotation_mean=(z1.expand(n_pts, r_dim) if has_rot else None),
            rotation_std=(o1.expand(n_pts, r_dim) if has_rot else None),
            rotation_quant_adjustment=(z1.expand(n_pts, r_adj_dim) if has_rot else None),
            rotation_step=r_step,
            mode="train",
            scale_step_mode=mlp_cfg.scale_step_mode,
        )
        unit = (
            "bits/element"
            if self.config.quant_config.rate_loss_norm_mode == "per_element"
            else "bits/splat"
        )
        cached_stats: Dict[str, Any] = {
            "strided_cached_step": True,
            "entropy_update_interval": int(self.config.entropy_update_interval),
            "rate_weight_scale": 0.0,
        }
        if compute_stats:
            cached_stats["last_active_rate_loss"] = float(cached["last_rate_loss"].item())
            cached_stats["last_active_rate_f"] = float(cached["last_rate_f"].item())
            cached_stats["last_active_rate_s"] = float(cached["last_rate_s"].item())
            if cached["last_rate_r"] is not None:
                cached_stats["last_active_rate_r"] = float(cached["last_rate_r"].item())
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
            lower_bound_stats=cached_stats,
            eq7_diagnostic=None,
            unit=unit,
            quantized_rotation=quantized_rot,
            rotation_symbols=None,
            rate_r=(zero if has_rot else None),
            likelihood_r=(
                torch.ones((0, r_dim), dtype=raw_f.dtype, device=raw_f.device)
                if has_rot
                else None
            ),
            coded_rotation=coded_rot,
        )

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
        # NOTE: SmolStageTrainer._handle_stage_transition() calls on_enter_feature_compression()
        # on EVERY Stage 4 step for idempotent validation; only clear the SCU cache on actual
        # attachment or rotation conversion (never on steady-state repeated calls!).
        if newly_attached or rot_conv_info is not None:
            self.clear_strided_cache()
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
            self._last_step_rate_weight_scale = 0.0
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

        geom_cache_refreshed = False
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
                    geom_cache_refreshed = True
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
                    geom_cache_refreshed = True
        if geom_cache_refreshed:
            self._strided_cache = None

        is_active, rate_weight_scale = self._resolve_strided_step(
            model=model,
            global_step=global_step,
            geom_cache_refreshed=geom_cache_refreshed,
        )
        if not is_active:
            assert self._strided_cache is not None
            self._last_step_rate_weight_scale = 0.0
            return self._prepare_strided_cached_batch(
                model=model,
                cached=self._strided_cache,
                generator=generator,
                compute_stats=compute_stats,
            )

        self._last_step_rate_weight_scale = float(rate_weight_scale)
        step_recon_scale = (
            float(rate_weight_scale)
            if (rate_weight_scale != 1.0 and bool(self.config.entropy_step_recon_scale))
            else 1.0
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
            step_recon_scale=step_recon_scale,
        )
        # Keep exact lambda_q:1 R-D balance for quantization step parameters on strided active steps:
        # raw attributes get recon on K steps and K*lambda_q rate on 1 step, while q_step only sees
        # recon on the 1 active step -> scale renderer-only noise gradient w.r.t. q_step by K (exact 0 forward diff).
        if step_recon_scale != 1.0:
            ec = model.entropy_context
            noise_f = batch.quantized_feature - model.get_feature
            batch.quantized_feature = batch.quantized_feature + (step_recon_scale - 1.0) * (
                noise_f - noise_f.detach()
            )
            noise_s = batch.quantized_log_scaling - model.get_scaling_controller_raw
            render_q_s = batch.quantized_log_scaling + (step_recon_scale - 1.0) * (
                noise_s - noise_s.detach()
            )
            batch.effective_scaling_controller = activate_quantized_scaling_controller(
                render_q_s,
                check_finite=bool(compute_stats),
                scale_param_mode=str(getattr(model, "scale_param_mode", "unordered_log")),
                clamp_deltas_nonneg=True,
            )
            if (
                batch.quantized_rotation is not None
                and model.get_rotation_raw is not None
                and not bool(getattr(ec, "has_hierarchical_local_rot", False))
            ):
                noise_r = batch.quantized_rotation - model.get_rotation_raw
                batch.quantized_rotation = batch.quantized_rotation + (step_recon_scale - 1.0) * (
                    noise_r - noise_r.detach()
                )
        if int(self.config.entropy_update_interval) > 1:
            ec = model.entropy_context
            has_rot = (
                bool(model.use_explicit_rotation)
                and int(ec.mlp_h.config.rotation_dim) > 0
                and batch.entropy_params.rotation_step is not None
            )
            local_rot = bool(getattr(ec, "has_hierarchical_local_rot", False)) and has_rot
            q_loc_raw = (
                getattr(ec.mlp_h, "_last_train_q_loc", None)
                if (local_rot and str(self.config.entropy_scu_cached_rot_mode) == "local_d2")
                else None
            )
            self._strided_cache = {
                "num_pts": int(model.num_gaussians),
                "device": model.get_feature.device,
                "geometry_committed": bool(model.geometry_committed),
                "geom_cache_id": id(ec.geom_cache) if ec.uses_geom_cache else None,
                "f_step": batch.entropy_params.feature_step.detach(),
                "s_step": batch.entropy_params.scaling_step.detach(),
                "r_step": (
                    batch.entropy_params.rotation_step.detach()
                    if (has_rot and batch.entropy_params.rotation_step is not None)
                    else None
                ),
                "q_loc": (q_loc_raw.detach() if q_loc_raw is not None else None),
                "has_rot": has_rot,
                "local_rot": local_rot,
                "last_rate_loss": batch.rate_loss.detach(),
                "last_rate_f": batch.rate_f.detach(),
                "last_rate_s": batch.rate_s.detach(),
                "last_rate_r": (batch.rate_r.detach() if batch.rate_r is not None else None),
            }
            batch.lower_bound_stats["strided_cached_step"] = False
            batch.lower_bound_stats["entropy_update_interval"] = int(
                self.config.entropy_update_interval
            )
            batch.lower_bound_stats["rate_weight_scale"] = float(rate_weight_scale)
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
        elif bool(compression_batch.lower_bound_stats.get("strided_cached_step", False)):
            weighted = compression_batch.rate_loss * 0.0
        else:
            scale = float(self._last_step_rate_weight_scale)
            weighted = (
                (float(lambda_q) * scale) * compression_batch.rate_loss
                if scale != 0.0
                else compression_batch.rate_loss * 0.0
            )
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
        self.clear_strided_cache(reset_stage5_enter=True)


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
