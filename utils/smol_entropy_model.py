"""Smol-GS Entropy Parameter Network (MLP_h) & Unified Context Interface (Step 6.4).

Implements the probability distribution and quantization step prediction network
specified in Smol-GS v3 (arXiv:2512.00850v3) Section 3.4 & Appendix A.4 Table A6,
and reviewed in docs/step6_2_compression_design.md:
  - MLP_h: 96 -> 128 -> 128 -> 8 + 2*C (ReLU hidden activations, no output activation)
  - 24-dim split (for default C=8): [mu_f(8), raw_sigma_f(8), mu_log_s(3),
    raw_sigma_log_s(3), raw_Q_f(1), raw_Q_log_s(1)]
  - Positive Standard Deviation: sigma = softplus(raw_sigma) + sigma_min (sigma_min=1e-6)
  - Positive Shared Per-Gaussian Step: Q = Q_min + (Q_base - Q_min) * (1 + tanh(raw_Q))
  - Unified context predictor: SmolEntropyContextModel.predict_entropy_parameters(xyz)

This module intentionally implements ONLY probability/step prediction and parameter
management. It does NOT perform attribute quantization, NLL loss computation, or
arithmetic entropy coding.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.smol_hash_grid import (
    SmolBinaryHashGrid,
    SmolHashBound,
    SmolHashGridConfig,
)
from utils.smol_geometry import SmolAABB
from utils.smol_geom_context import (
    DEFAULT_CROSS_K,
    DEFAULT_GEOM_CHUNK_SIZE,
    DEFAULT_KNN_K,
    DEFAULT_MORTON_WINDOW,
    DEFAULT_OCTREE_DEPTH,
    DEFAULT_POS_FEAT_DIM,
    DEFAULT_POS_HIDDEN_DIM,
    SUPPORTED_CROSS_ATTN_MODES,
    HierPositionGeometryCache,
    PositionGeometryCache,
    SmolLocalGeomPredictorMLP0,
    SmolLocalPositionEncoder,
    SmolLocalRotPredictor,
    SmolMahalanobisKernelBlock,
    bijective_permute,
    build_hier_position_geometry_cache,
    build_position_geometry_cache,
    compute_nbr_local_frames,
    compute_pca_local_frames,
    compute_scale_anisotropy_features,
    get_compiled_gmkc_kernels,
    global_v_rp_to_local_d2_v_rp,
    local_v_rp_to_global_d2_v_rp,
    precompute_ref_ellipsoid_metric,
    should_use_compiled_gmkc,
)


SUPPORTED_ENTROPY_CONTEXT_MODES: Tuple[str, ...] = ("global_gmm", "local_pos_geom", "hier_qkv_geom")
DEFAULT_ENTROPY_CONTEXT_MODE: str = "global_gmm"
DEFAULT_TOPOLOGY_REFRESH_INTERVAL: int = 500


DEFAULT_PROB_HIDDEN_DIM: int = 128
DEFAULT_PROB_NUM_LAYERS: int = 3
DEFAULT_FEAT_DIM: int = 8
DEFAULT_SIGMA_MIN: float = 1e-6
DEFAULT_Q_MIN: float = 1e-6
DEFAULT_Q_BASE_FEATURE: float = 0.5
DEFAULT_Q_BASE_SCALING: float = 0.1
DEFAULT_Q_BASE_ROTATION: float = 0.08
DEFAULT_ROTATION_DIM: int = 0
DEFAULT_SCALE_DOMAIN: str = "log"
SUPPORTED_SCALE_STEP_MODES: Tuple[str, ...] = ("shared", "dual")
DEFAULT_SCALE_STEP_MODE: str = "shared"
SUPPORTED_GMM_COMPONENTS: Tuple[int, ...] = (1, 2)
DEFAULT_GMM_COMPONENTS: int = 1
GMM2_TAIL_STD_RAW_BIAS_INIT: float = 1.0
GMM2_CORE_WEIGHT_RAW_BIAS_INIT: float = 0.85

DEFAULT_HASH_LR_INIT: float = 0.005
DEFAULT_HASH_LR_FINAL: float = 1e-5
DEFAULT_MLP_H_LR_INIT: float = 0.005
DEFAULT_MLP_H_LR_FINAL: float = 1e-5
DEFAULT_LR_START_STEP: int = 20_000
DEFAULT_LR_HORIZON: int = 30_000

ENTROPY_CTX_FORMAT_NAME: str = "smol_entropy_context_weights"
ENTROPY_CTX_FORMAT_VERSION: int = 1
_VALID_PREDICT_MODES = frozenset({"train", "eval", "encode", "decode"})


def _validate_positive_float(name: str, value: float, allow_zero: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value}.")
    if allow_zero:
        if v < 0.0:
            raise ValueError(f"{name} must be >= 0, got {value}.")
    else:
        if v <= 0.0:
            raise ValueError(f"{name} must be > 0, got {value}.")
    return v


def _validate_positive_int(name: str, value: Any, min_val: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {value}.")
    return int(value)


@dataclass(frozen=True)
class SmolProbabilityMLPConfig:
    """Architecture and parameterization configuration for Smol-GS MLP_h (Table A6)."""

    input_dim: int = 96
    hidden_dim: int = DEFAULT_PROB_HIDDEN_DIM
    num_layers: int = DEFAULT_PROB_NUM_LAYERS
    feat_dim: int = DEFAULT_FEAT_DIM
    sigma_min: float = DEFAULT_SIGMA_MIN
    q_min: float = DEFAULT_Q_MIN
    q_base_feature: float = DEFAULT_Q_BASE_FEATURE
    q_base_scaling: float = DEFAULT_Q_BASE_SCALING
    scale_domain: str = DEFAULT_SCALE_DOMAIN
    scale_step_mode: str = DEFAULT_SCALE_STEP_MODE
    q_base_s1: Optional[float] = None
    q_base_delta: Optional[float] = None
    rotation_dim: int = DEFAULT_ROTATION_DIM
    q_base_rotation: float = DEFAULT_Q_BASE_ROTATION
    gmm_components: int = DEFAULT_GMM_COMPONENTS

    def __post_init__(self) -> None:
        in_dim = _validate_positive_int("input_dim", self.input_dim, min_val=1)
        h_dim = _validate_positive_int("hidden_dim", self.hidden_dim, min_val=1)
        n_layers = _validate_positive_int("num_layers", self.num_layers, min_val=3)
        if n_layers != 3:
            raise ValueError(
                f"Smol-GS Table A6 specifies exactly 3 linear layers for MLP_h, got {n_layers}."
            )
        f_dim = _validate_positive_int("feat_dim", self.feat_dim, min_val=1)
        object.__setattr__(self, "input_dim", in_dim)
        object.__setattr__(self, "hidden_dim", h_dim)
        object.__setattr__(self, "num_layers", n_layers)
        object.__setattr__(self, "feat_dim", f_dim)

        s_min = _validate_positive_float("sigma_min", self.sigma_min)
        q_min = _validate_positive_float("q_min", self.q_min)
        q_bf = _validate_positive_float("q_base_feature", self.q_base_feature)
        q_bs = _validate_positive_float("q_base_scaling", self.q_base_scaling)
        if q_bf <= q_min:
            raise ValueError(
                f"q_base_feature ({q_bf}) must be strictly greater than q_min ({q_min})."
            )
        if q_bs <= q_min:
            raise ValueError(
                f"q_base_scaling ({q_bs}) must be strictly greater than q_min ({q_min})."
            )
        object.__setattr__(self, "sigma_min", s_min)
        object.__setattr__(self, "q_min", q_min)
        object.__setattr__(self, "q_base_feature", q_bf)
        object.__setattr__(self, "q_base_scaling", q_bs)

        if self.scale_domain != "log":
            raise ValueError(
                f"Unsupported scale_domain {self.scale_domain!r}; Step 6.2 locks scale_domain='log'."
            )
        step_mode = str(self.scale_step_mode)
        if step_mode not in SUPPORTED_SCALE_STEP_MODES:
            raise ValueError(
                f"Unsupported scale_step_mode {self.scale_step_mode!r}; "
                f"expected one of {SUPPORTED_SCALE_STEP_MODES}."
            )
        object.__setattr__(self, "scale_step_mode", step_mode)

        if step_mode == "dual":
            resolved_s1 = q_bs if self.q_base_s1 is None else _validate_positive_float("q_base_s1", self.q_base_s1)
            resolved_delta = (
                q_bs if self.q_base_delta is None else _validate_positive_float("q_base_delta", self.q_base_delta)
            )
            if resolved_s1 <= q_min:
                raise ValueError(f"q_base_s1 ({resolved_s1}) must be strictly greater than q_min ({q_min}).")
            if resolved_delta <= q_min:
                raise ValueError(f"q_base_delta ({resolved_delta}) must be strictly greater than q_min ({q_min}).")
            object.__setattr__(self, "q_base_s1", resolved_s1)
            object.__setattr__(self, "q_base_delta", resolved_delta)
        else:
            if self.q_base_s1 is not None:
                v_s1 = _validate_positive_float("q_base_s1", self.q_base_s1)
                if v_s1 <= q_min:
                    raise ValueError(f"q_base_s1 ({v_s1}) must be strictly greater than q_min ({q_min}).")
                object.__setattr__(self, "q_base_s1", v_s1)
            if self.q_base_delta is not None:
                v_d = _validate_positive_float("q_base_delta", self.q_base_delta)
                if v_d <= q_min:
                    raise ValueError(f"q_base_delta ({v_d}) must be strictly greater than q_min ({q_min}).")
                object.__setattr__(self, "q_base_delta", v_d)

        r_dim = _validate_positive_int("rotation_dim", self.rotation_dim, min_val=0)
        if r_dim not in (0, 3):
            raise ValueError(f"rotation_dim must be 0 or 3, got {r_dim}.")
        q_br = _validate_positive_float("q_base_rotation", self.q_base_rotation)
        if q_br <= q_min:
            raise ValueError(f"q_base_rotation ({q_br}) must be strictly greater than q_min ({q_min}).")
        object.__setattr__(self, "rotation_dim", r_dim)
        object.__setattr__(self, "q_base_rotation", q_br)

        gmm_k = _validate_positive_int("gmm_components", self.gmm_components, min_val=1)
        if gmm_k not in SUPPORTED_GMM_COMPONENTS:
            raise ValueError(
                f"Unsupported gmm_components={gmm_k}; expected one of {SUPPORTED_GMM_COMPONENTS}."
            )
        object.__setattr__(self, "gmm_components", gmm_k)

    @property
    def dist_params_per_channel(self) -> int:
        # K=1: (mean, std_raw) -> 2; K=2: (mean1, std1_raw, mean2, std2_raw, weight1_raw) -> 5
        return 3 * self.gmm_components - 1

    @property
    def effective_q_base_s1(self) -> float:
        return float(self.q_base_scaling if self.q_base_s1 is None else self.q_base_s1)

    @property
    def effective_q_base_delta(self) -> float:
        return float(self.q_base_scaling if self.q_base_delta is None else self.q_base_delta)

    @property
    def num_step_adjustment_dims(self) -> int:
        base_q = 3 if self.scale_step_mode == "dual" else 2
        return base_q + (1 if self.rotation_dim > 0 else 0)

    @property
    def output_dim(self) -> int:
        # Per-channel distribution logits: d = 2 (K=1) or 5 (K=2)
        # Streams: feat (C), scaling (3), optional rotation (R) + step adjustments
        d = self.dist_params_per_channel
        return d * (self.feat_dim + 3 + self.rotation_dim) + self.num_step_adjustment_dims

    @property
    def slice_specs(self) -> Dict[str, Tuple[int, int]]:
        c = self.feat_dim
        r = self.rotation_dim
        k = self.gmm_components
        base: Dict[str, Tuple[int, int]] = {}
        cur = 0
        for prefix, dim in (("feature", c), ("scaling", 3)):
            base[f"{prefix}_mean"] = (cur, cur + dim)
            base[f"{prefix}_std_raw"] = (cur + dim, cur + 2 * dim)
            cur += 2 * dim
            if k == 2:
                base[f"{prefix}_mean2"] = (cur, cur + dim)
                base[f"{prefix}_std2_raw"] = (cur + dim, cur + 2 * dim)
                base[f"{prefix}_weight1_raw"] = (cur + 2 * dim, cur + 3 * dim)
                cur += 3 * dim
        if r > 0:
            base["rotation_mean"] = (cur, cur + r)
            base["rotation_std_raw"] = (cur + r, cur + 2 * r)
            cur += 2 * r
            if k == 2:
                base["rotation_mean2"] = (cur, cur + r)
                base["rotation_std2_raw"] = (cur + r, cur + 2 * r)
                base["rotation_weight1_raw"] = (cur + 2 * r, cur + 3 * r)
                cur += 3 * r
        base["feature_quant_adjustment"] = (cur, cur + 1)
        cur += 1
        if self.scale_step_mode == "dual":
            base["scaling_s1_quant_adjustment"] = (cur, cur + 1)
            base["scaling_delta_quant_adjustment"] = (cur + 1, cur + 2)
            cur += 2
        else:
            base["scaling_quant_adjustment"] = (cur, cur + 1)
            cur += 1
        if r > 0:
            base["rotation_quant_adjustment"] = (cur, cur + 1)
        return base

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "input_dim": int(self.input_dim),
            "hidden_dim": int(self.hidden_dim),
            "num_layers": int(self.num_layers),
            "feat_dim": int(self.feat_dim),
            "sigma_min": float(self.sigma_min),
            "q_min": float(self.q_min),
            "q_base_feature": float(self.q_base_feature),
            "q_base_scaling": float(self.q_base_scaling),
            "scale_domain": str(self.scale_domain),
        }
        if self.scale_step_mode != DEFAULT_SCALE_STEP_MODE:
            out["scale_step_mode"] = str(self.scale_step_mode)
            out["q_base_s1"] = float(self.effective_q_base_s1)
            out["q_base_delta"] = float(self.effective_q_base_delta)
        if self.rotation_dim > 0:
            out["rotation_dim"] = int(self.rotation_dim)
            out["q_base_rotation"] = float(self.q_base_rotation)
        if self.gmm_components != DEFAULT_GMM_COMPONENTS:
            out["gmm_components"] = int(self.gmm_components)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolProbabilityMLPConfig":
        raw_s1 = data.get("q_base_s1", None)
        raw_delta = data.get("q_base_delta", None)
        return cls(
            input_dim=int(data.get("input_dim", 96)),
            hidden_dim=int(data.get("hidden_dim", DEFAULT_PROB_HIDDEN_DIM)),
            num_layers=int(data.get("num_layers", DEFAULT_PROB_NUM_LAYERS)),
            feat_dim=int(data.get("feat_dim", DEFAULT_FEAT_DIM)),
            sigma_min=float(data.get("sigma_min", DEFAULT_SIGMA_MIN)),
            q_min=float(data.get("q_min", DEFAULT_Q_MIN)),
            q_base_feature=float(data.get("q_base_feature", DEFAULT_Q_BASE_FEATURE)),
            q_base_scaling=float(data.get("q_base_scaling", DEFAULT_Q_BASE_SCALING)),
            scale_domain=str(data.get("scale_domain", DEFAULT_SCALE_DOMAIN)),
            scale_step_mode=str(data.get("scale_step_mode", DEFAULT_SCALE_STEP_MODE)),
            q_base_s1=(None if raw_s1 is None else float(raw_s1)),
            q_base_delta=(None if raw_delta is None else float(raw_delta)),
            rotation_dim=int(data.get("rotation_dim", DEFAULT_ROTATION_DIM)),
            q_base_rotation=float(data.get("q_base_rotation", DEFAULT_Q_BASE_ROTATION)),
            gmm_components=int(data.get("gmm_components", DEFAULT_GMM_COMPONENTS)),
        )


@dataclass(frozen=True)
class SmolEntropyContextConfig:
    """Configuration for hash-free entropy parameter model (global 1-GMM or local_pos_geom) and local LR clock."""

    mlp_config: SmolProbabilityMLPConfig = field(default_factory=SmolProbabilityMLPConfig)
    mlp_h_lr_init: float = DEFAULT_MLP_H_LR_INIT
    mlp_h_lr_final: float = DEFAULT_MLP_H_LR_FINAL
    lr_start_step: int = DEFAULT_LR_START_STEP
    lr_horizon: int = DEFAULT_LR_HORIZON
    context_mode: str = DEFAULT_ENTROPY_CONTEXT_MODE
    pos_hidden_dim: int = DEFAULT_POS_HIDDEN_DIM
    knn_k: int = DEFAULT_KNN_K
    morton_window: int = DEFAULT_MORTON_WINDOW
    topology_refresh_interval: int = DEFAULT_TOPOLOGY_REFRESH_INTERVAL
    cross_k: int = DEFAULT_CROSS_K
    cross_attn_mode: str = "maha_kernel"
    hier_feature_context: bool = False
    hier_detach_ref_feat: bool = False
    hier_local_rot_frame: bool = False

    def __post_init__(self) -> None:
        _validate_positive_float("mlp_h_lr_init", self.mlp_h_lr_init)
        _validate_positive_float("mlp_h_lr_final", self.mlp_h_lr_final)
        _validate_positive_int("lr_start_step", self.lr_start_step, min_val=0)
        _validate_positive_int("lr_horizon", self.lr_horizon, min_val=1)
        cm = str(self.context_mode)
        if cm not in SUPPORTED_ENTROPY_CONTEXT_MODES:
            raise ValueError(
                f"Unsupported context_mode {self.context_mode!r}; expected one of {SUPPORTED_ENTROPY_CONTEXT_MODES}."
            )
        object.__setattr__(self, "context_mode", cm)
        object.__setattr__(
            self, "pos_hidden_dim", _validate_positive_int("pos_hidden_dim", self.pos_hidden_dim, min_val=4)
        )
        object.__setattr__(self, "knn_k", _validate_positive_int("knn_k", self.knn_k, min_val=1))
        object.__setattr__(
            self, "morton_window", _validate_positive_int("morton_window", self.morton_window, min_val=4)
        )
        object.__setattr__(
            self,
            "topology_refresh_interval",
            _validate_positive_int("topology_refresh_interval", self.topology_refresh_interval, min_val=1),
        )
        object.__setattr__(self, "cross_k", _validate_positive_int("cross_k", self.cross_k, min_val=1))
        am = str(self.cross_attn_mode)
        if am not in SUPPORTED_CROSS_ATTN_MODES:
            raise ValueError(
                f"Unsupported cross_attn_mode {self.cross_attn_mode!r}; expected one of {SUPPORTED_CROSS_ATTN_MODES}."
            )
        object.__setattr__(self, "cross_attn_mode", am)
        object.__setattr__(self, "hier_feature_context", bool(self.hier_feature_context))
        object.__setattr__(self, "hier_detach_ref_feat", bool(self.hier_detach_ref_feat))
        object.__setattr__(self, "hier_local_rot_frame", bool(self.hier_local_rot_frame))

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "mlp_config": self.mlp_config.to_dict(),
            "mlp_h_lr_init": float(self.mlp_h_lr_init),
            "mlp_h_lr_final": float(self.mlp_h_lr_final),
            "lr_start_step": int(self.lr_start_step),
            "lr_horizon": int(self.lr_horizon),
        }
        if self.context_mode != DEFAULT_ENTROPY_CONTEXT_MODE:
            out["context_mode"] = str(self.context_mode)
            out["pos_hidden_dim"] = int(self.pos_hidden_dim)
            out["knn_k"] = int(self.knn_k)
            out["morton_window"] = int(self.morton_window)
            out["topology_refresh_interval"] = int(self.topology_refresh_interval)
        if self.context_mode == "hier_qkv_geom":
            out["cross_k"] = int(self.cross_k)
            out["cross_attn_mode"] = str(self.cross_attn_mode)
            if self.hier_feature_context:
                out["hier_feature_context"] = True
                out["hier_detach_ref_feat"] = bool(self.hier_detach_ref_feat)
            if self.hier_local_rot_frame:
                out["hier_local_rot_frame"] = True
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolEntropyContextConfig":
        return cls(
            mlp_config=SmolProbabilityMLPConfig.from_dict(data["mlp_config"]),
            mlp_h_lr_init=float(data.get("mlp_h_lr_init", DEFAULT_MLP_H_LR_INIT)),
            mlp_h_lr_final=float(data.get("mlp_h_lr_final", DEFAULT_MLP_H_LR_FINAL)),
            lr_start_step=int(data.get("lr_start_step", DEFAULT_LR_START_STEP)),
            lr_horizon=int(data.get("lr_horizon", DEFAULT_LR_HORIZON)),
            context_mode=str(data.get("context_mode", DEFAULT_ENTROPY_CONTEXT_MODE)),
            pos_hidden_dim=int(data.get("pos_hidden_dim", DEFAULT_POS_HIDDEN_DIM)),
            knn_k=int(data.get("knn_k", DEFAULT_KNN_K)),
            morton_window=int(data.get("morton_window", DEFAULT_MORTON_WINDOW)),
            topology_refresh_interval=int(
                data.get("topology_refresh_interval", DEFAULT_TOPOLOGY_REFRESH_INTERVAL)
            ),
            cross_k=int(data.get("cross_k", DEFAULT_CROSS_K)),
            cross_attn_mode=str(data.get("cross_attn_mode", "maha_kernel")),
            hier_feature_context=bool(data.get("hier_feature_context", False)),
            hier_detach_ref_feat=bool(data.get("hier_detach_ref_feat", False)),
            hier_local_rot_frame=bool(data.get("hier_local_rot_frame", False)),
        )


@dataclass
class EntropyParameters:
    """Structured output of predict_entropy_parameters(xyz).

    Semantics:
      - feature_mean: [N, C] unconstrained linear mean of abstract_feature.
      - feature_std: [N, C] strictly positive STANDARD DEVIATION (diagonal cov = std**2).
      - scaling_mean: [N, 3] unconstrained linear mean in log-scale domain (log s).
      - scaling_std: [N, 3] strictly positive STANDARD DEVIATION in log-scale domain.
      - feature_quant_adjustment: [N, 1] raw step adjustment logit before tanh mapping.
      - scaling_quant_adjustment: [N, 1] raw step adjustment logit before tanh mapping.
      - feature_step: [N, 1] positive shared per-Gaussian step size for all C feature dims.
      - scaling_step: [N, 1] positive shared per-Gaussian step size for all 3 log-scale dims.
    """

    feature_mean: torch.Tensor
    feature_std: torch.Tensor
    scaling_mean: torch.Tensor
    scaling_std: torch.Tensor
    feature_quant_adjustment: torch.Tensor
    scaling_quant_adjustment: torch.Tensor
    feature_step: torch.Tensor
    scaling_step: torch.Tensor
    rotation_mean: Optional[torch.Tensor] = None
    rotation_std: Optional[torch.Tensor] = None
    rotation_quant_adjustment: Optional[torch.Tensor] = None
    rotation_step: Optional[torch.Tensor] = None
    feature_mean2: Optional[torch.Tensor] = None
    feature_std2: Optional[torch.Tensor] = None
    feature_weight1: Optional[torch.Tensor] = None
    scaling_mean2: Optional[torch.Tensor] = None
    scaling_std2: Optional[torch.Tensor] = None
    scaling_weight1: Optional[torch.Tensor] = None
    rotation_mean2: Optional[torch.Tensor] = None
    rotation_std2: Optional[torch.Tensor] = None
    rotation_weight1: Optional[torch.Tensor] = None
    hash_feature: Optional[torch.Tensor] = None
    raw_logits: Optional[torch.Tensor] = None
    norm_stats: Optional[Dict[str, Any]] = None
    mode: str = "train"
    scale_domain: str = DEFAULT_SCALE_DOMAIN
    std_parameterization: str = "standard_deviation"
    scale_step_mode: str = DEFAULT_SCALE_STEP_MODE
    gmm_components: int = DEFAULT_GMM_COMPONENTS

    @property
    def num_gaussians(self) -> int:
        return int(self.feature_mean.shape[0])

    @property
    def feat_dim(self) -> int:
        return int(self.feature_mean.shape[1])

    @property
    def scaling_step_s1(self) -> torch.Tensor:
        """Primary scale (l1) step tensor of shape [N, 1]."""
        return self.scaling_step[:, 0:1]

    @property
    def scaling_step_delta(self) -> torch.Tensor:
        """Shape-delta (d12, d23) step tensor of shape [N, 1]."""
        if self.scaling_step.shape[1] == 3:
            return self.scaling_step[:, 1:2]
        return self.scaling_step[:, 0:1]

    def broadcast_feature_step(self) -> torch.Tensor:
        """Broadcast shared [N, 1] feature_step across the C feature channels -> [N, C].

        Note: This is a view broadcast of a single per-Gaussian scalar step, NOT C
        independently predicted per-channel steps.
        """
        return self.feature_step.expand(-1, self.feat_dim)

    def broadcast_scaling_step(self) -> torch.Tensor:
        """Return [N, 3] per-channel scaling step (shared [N, 1] broadcast or dual [Q_s1, Q_d, Q_d])."""
        if self.scaling_step.shape[1] == 3:
            return self.scaling_step
        if self.scaling_step.shape[1] == 1:
            return self.scaling_step.expand(-1, 3)
        raise ValueError(
            f"Unexpected scaling_step shape {tuple(self.scaling_step.shape)}; expected [N, 1] or [N, 3]."
        )

    def broadcast_rotation_step(self) -> Optional[torch.Tensor]:
        """Return [N, R] per-channel rotation step when rotation coding is enabled."""
        if self.rotation_step is None or self.rotation_mean is None:
            return None
        r_dim = int(self.rotation_mean.shape[1])
        if self.rotation_step.shape[1] == r_dim:
            return self.rotation_step
        if self.rotation_step.shape[1] == 1:
            return self.rotation_step.expand(-1, r_dim)
        raise ValueError(
            f"Unexpected rotation_step shape {tuple(self.rotation_step.shape)}; expected [N, 1] or [N, {r_dim}]."
        )


def _concat_entropy_parameter_chunks(
    chunks: List[EntropyParameters],
    mode: str,
) -> EntropyParameters:
    if len(chunks) == 1:
        return chunks[0]

    has_hf = all(c.hash_feature is not None for c in chunks)
    has_raw = all(c.raw_logits is not None for c in chunks)
    has_rot = all(c.rotation_mean is not None for c in chunks)
    has_gmm_f = all(c.feature_mean2 is not None for c in chunks)
    has_gmm_s = all(c.scaling_mean2 is not None for c in chunks)
    has_gmm_r = has_rot and all(c.rotation_mean2 is not None for c in chunks)

    merged_stats: Optional[Dict[str, Any]] = None
    if all(c.norm_stats is not None for c in chunks):
        total_pts = sum(int(c.norm_stats["num_points"]) for c in chunks)  # type: ignore[index]
        oob_pts = sum(int(c.norm_stats["oob_point_count"]) for c in chunks)  # type: ignore[index]
        oob_below = sum(int(c.norm_stats["oob_below_count"]) for c in chunks)  # type: ignore[index]
        oob_above = sum(int(c.norm_stats["oob_above_count"]) for c in chunks)  # type: ignore[index]
        merged_stats = {
            "num_points": total_pts,
            "oob_point_count": oob_pts,
            "oob_ratio": (float(oob_pts) / float(total_pts)) if total_pts > 0 else 0.0,
            "oob_below_count": oob_below,
            "oob_above_count": oob_above,
            "detached": bool(chunks[0].norm_stats["detached"]),  # type: ignore[index]
            "clamped": bool(chunks[0].norm_stats["clamped"]),  # type: ignore[index]
        }

    return EntropyParameters(
        feature_mean=torch.cat([c.feature_mean for c in chunks], dim=0),
        feature_std=torch.cat([c.feature_std for c in chunks], dim=0),
        scaling_mean=torch.cat([c.scaling_mean for c in chunks], dim=0),
        scaling_std=torch.cat([c.scaling_std for c in chunks], dim=0),
        feature_quant_adjustment=torch.cat([c.feature_quant_adjustment for c in chunks], dim=0),
        scaling_quant_adjustment=torch.cat([c.scaling_quant_adjustment for c in chunks], dim=0),
        feature_step=torch.cat([c.feature_step for c in chunks], dim=0),
        scaling_step=torch.cat([c.scaling_step for c in chunks], dim=0),
        rotation_mean=(torch.cat([c.rotation_mean for c in chunks], dim=0) if has_rot else None),  # type: ignore[arg-type]
        rotation_std=(torch.cat([c.rotation_std for c in chunks], dim=0) if has_rot else None),  # type: ignore[arg-type]
        rotation_quant_adjustment=(
            torch.cat([c.rotation_quant_adjustment for c in chunks], dim=0) if has_rot else None  # type: ignore[arg-type]
        ),
        rotation_step=(torch.cat([c.rotation_step for c in chunks], dim=0) if has_rot else None),  # type: ignore[arg-type]
        feature_mean2=(torch.cat([c.feature_mean2 for c in chunks], dim=0) if has_gmm_f else None),  # type: ignore[arg-type]
        feature_std2=(torch.cat([c.feature_std2 for c in chunks], dim=0) if has_gmm_f else None),  # type: ignore[arg-type]
        feature_weight1=(torch.cat([c.feature_weight1 for c in chunks], dim=0) if has_gmm_f else None),  # type: ignore[arg-type]
        scaling_mean2=(torch.cat([c.scaling_mean2 for c in chunks], dim=0) if has_gmm_s else None),  # type: ignore[arg-type]
        scaling_std2=(torch.cat([c.scaling_std2 for c in chunks], dim=0) if has_gmm_s else None),  # type: ignore[arg-type]
        scaling_weight1=(torch.cat([c.scaling_weight1 for c in chunks], dim=0) if has_gmm_s else None),  # type: ignore[arg-type]
        rotation_mean2=(torch.cat([c.rotation_mean2 for c in chunks], dim=0) if has_gmm_r else None),  # type: ignore[arg-type]
        rotation_std2=(torch.cat([c.rotation_std2 for c in chunks], dim=0) if has_gmm_r else None),  # type: ignore[arg-type]
        rotation_weight1=(torch.cat([c.rotation_weight1 for c in chunks], dim=0) if has_gmm_r else None),  # type: ignore[arg-type]
        hash_feature=(torch.cat([c.hash_feature for c in chunks], dim=0) if has_hf else None),  # type: ignore[arg-type]
        raw_logits=(torch.cat([c.raw_logits for c in chunks], dim=0) if has_raw else None),  # type: ignore[arg-type]
        norm_stats=merged_stats,
        mode=mode,
        scale_domain=chunks[0].scale_domain,
        std_parameterization=chunks[0].std_parameterization,
        scale_step_mode=chunks[0].scale_step_mode,
        gmm_components=int(chunks[0].gmm_components),
    )


def _parameterize_stream_logits(
    logits: torch.Tensor,
    dim: int,
    sigma_min: float,
    gmm_components: int,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    mean1 = logits[:, 0:dim]
    std1 = F.softplus(logits[:, dim : 2 * dim]) + sigma_min
    if gmm_components == 1:
        return mean1, std1, None, None, None
    mean2 = logits[:, 2 * dim : 3 * dim]
    std2 = F.softplus(logits[:, 3 * dim : 4 * dim]) + sigma_min
    weight1 = torch.sigmoid(logits[:, 4 * dim : 5 * dim])
    return mean1, std1, mean2, std2, weight1


def _parameterize_quant_step(
    raw_q: torch.Tensor,
    q_base: float,
    q_min: float,
) -> torch.Tensor:
    """Apply bounded positive step adaptation: Q = Q_min + (Q_base - Q_min) * (1 + tanh(raw_Q))."""
    return q_min + (q_base - q_min) * (1.0 + torch.tanh(raw_q))


class SmolProbabilityMLP(nn.Module):
    """Smol-GS MLP_h predicting Gaussian / 2-GMM distribution parameters and quantization steps.

    Architecture (Smol-GS v3 Appendix A.4 Table A6):
      Linear(96, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, output_dim)
    No output-layer activation; positivity/mixture constraints are applied post-split.
    Optionally supports 2-Component GMM across all coded streams (gmm_components=2).
    """

    def __init__(self, config: Optional[SmolProbabilityMLPConfig] = None) -> None:
        super().__init__()
        self.config = config if config is not None else SmolProbabilityMLPConfig()
        cfg = self.config
        self.net = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.hidden_dim, cfg.output_dim),
        )
        self._init_gmm_component_biases()
        self._init_step_adjustment_rows_zero()

    @torch.no_grad()
    def _init_gmm_component_biases(self) -> None:
        """Break component symmetry at step 0 when gmm_components == 2 (core vs broader tail)."""
        if self.config.gmm_components != 2:
            return
        out_layer = self.net[-1]
        if not isinstance(out_layer, nn.Linear) or out_layer.bias is None:
            return
        specs = self.config.slice_specs
        for prefix in ("feature", "scaling", "rotation"):
            s2_key = f"{prefix}_std2_raw"
            w1_key = f"{prefix}_weight1_raw"
            if s2_key in specs:
                a, b = specs[s2_key]
                out_layer.bias[a:b].fill_(GMM2_TAIL_STD_RAW_BIAS_INIT)
            if w1_key in specs:
                a, b = specs[w1_key]
                out_layer.bias[a:b].fill_(GMM2_CORE_WEIGHT_RAW_BIAS_INIT)

    @torch.no_grad()
    def _init_step_adjustment_rows_zero(self) -> None:
        """Zero-init the final step-adjustment output rows so initial step equals Q_base."""
        d = self.config.dist_params_per_channel
        out_layer = self.net[-1]
        if not isinstance(out_layer, nn.Linear):
            raise RuntimeError("Expected final module of MLP_h to be nn.Linear.")
        q_start = d * (self.config.feat_dim + 3 + self.config.rotation_dim)
        q_end = q_start + self.config.num_step_adjustment_dims
        out_layer.weight[q_start:q_end].zero_()
        if out_layer.bias is not None:
            out_layer.bias[q_start:q_end].zero_()

    @property
    def input_dim(self) -> int:
        return self.config.input_dim

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    def parameter_summary(self) -> Dict[str, Any]:
        layer_stats: List[Dict[str, Any]] = []
        total_params = 0
        total_tensors = 0

        for idx, layer in enumerate(self.net):
            if isinstance(layer, nn.Linear):
                w_num = int(layer.weight.numel())
                b_num = int(layer.bias.numel()) if layer.bias is not None else 0
                layer_params = w_num + b_num
                total_params += layer_params
                total_tensors += 2 if layer.bias is not None else 1
                layer_stats.append(
                    {
                        "layer_index": idx,
                        "in_features": int(layer.in_features),
                        "out_features": int(layer.out_features),
                        "params": layer_params,
                    }
                )
        return {
            "num_linear_layers": len(layer_stats),
            "num_tensors": total_tensors,
            "total_params": total_params,
            "float32_bytes": total_params * 4,
            "float32_mb": float(total_params * 4) / (1024.0 * 1024.0),
            "layers": layer_stats,
        }

    def _validate_hash_feature(self, hash_feature: torch.Tensor) -> torch.device:
        if not isinstance(hash_feature, torch.Tensor):
            raise TypeError(
                f"hash_feature must be a torch.Tensor, got {type(hash_feature).__name__}."
            )
        if hash_feature.ndim != 2 or hash_feature.shape[1] != self.config.input_dim:
            raise ValueError(
                f"hash_feature must have shape [N, {self.config.input_dim}], "
                f"got {tuple(hash_feature.shape)}."
            )
        if hash_feature.dtype != torch.float32:
            raise ValueError(
                f"hash_feature must have dtype torch.float32, got {hash_feature.dtype}."
            )
        if not torch.isfinite(hash_feature).all():
            raise ValueError("hash_feature contains NaN or Inf values.")
        net_dev = self.net[0].weight.device
        if hash_feature.device != net_dev:
            raise ValueError(
                f"Device mismatch: hash_feature is on {hash_feature.device}, MLP_h is on {net_dev}."
            )
        return net_dev

    def _parameterize_scaling_steps(
        self,
        raw_q_parts: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        if cfg.scale_step_mode == "dual":
            raw_q_s1, raw_q_delta = raw_q_parts[0], raw_q_parts[1]
            step_s1 = _parameterize_quant_step(raw_q_s1, cfg.effective_q_base_s1, cfg.q_min)
            step_delta = _parameterize_quant_step(raw_q_delta, cfg.effective_q_base_delta, cfg.q_min)
            return torch.cat([step_s1, step_delta, step_delta], dim=-1), torch.cat(
                [raw_q_s1, raw_q_delta], dim=-1
            )
        raw_q_s = raw_q_parts[0]
        return _parameterize_quant_step(raw_q_s, cfg.q_base_scaling, cfg.q_min), raw_q_s

    def forward_raw(self, hash_feature: torch.Tensor) -> torch.Tensor:
        """Compute unconstrained [N, output_dim] raw logits from [N, 96] hash_feature."""
        self._validate_hash_feature(hash_feature)
        with torch.cuda.amp.autocast(enabled=False):
            if hash_feature.shape[0] == 0:
                return torch.empty(
                    (0, self.config.output_dim),
                    dtype=torch.float32,
                    device=hash_feature.device,
                )
            return self.net(hash_feature)

    def split_and_parameterize(
        self,
        raw_logits: torch.Tensor,
        hash_feature: Optional[torch.Tensor] = None,
        norm_stats: Optional[Dict[str, Any]] = None,
        mode: str = "train",
        return_raw_logits: bool = False,
    ) -> EntropyParameters:
        """Split raw logits and apply positivity/mixture parameterizations."""
        if not isinstance(raw_logits, torch.Tensor):
            raise TypeError(f"raw_logits must be a torch.Tensor, got {type(raw_logits).__name__}.")
        if raw_logits.ndim != 2 or raw_logits.shape[1] != self.config.output_dim:
            raise ValueError(
                f"raw_logits must have shape [N, {self.config.output_dim}], "
                f"got {tuple(raw_logits.shape)}."
            )
        if raw_logits.dtype != torch.float32:
            raise ValueError(f"raw_logits must have dtype torch.float32, got {raw_logits.dtype}.")
        if not torch.isfinite(raw_logits).all():
            raise ValueError("raw_logits contains NaN or Inf values.")

        cfg = self.config
        c = cfg.feat_dim
        r = cfg.rotation_dim
        d = cfg.dist_params_per_channel
        sections: List[int] = [d * c, d * 3]
        if r > 0:
            sections.append(d * r)
        sections.append(1)  # raw_q_f
        if cfg.scale_step_mode == "dual":
            sections.extend([1, 1])  # raw_q_s1, raw_q_delta
        else:
            sections.append(1)  # raw_q_s
        if r > 0:
            sections.append(1)  # raw_q_r

        parts = list(torch.split(raw_logits, split_size_or_sections=sections, dim=-1))
        idx = 0
        f_block = parts[idx]; idx += 1
        s_block = parts[idx]; idx += 1
        feature_mean, feature_std, feature_mean2, feature_std2, feature_weight1 = _parameterize_stream_logits(
            f_block, dim=c, sigma_min=cfg.sigma_min, gmm_components=cfg.gmm_components
        )
        scaling_mean, scaling_std, scaling_mean2, scaling_std2, scaling_weight1 = _parameterize_stream_logits(
            s_block, dim=3, sigma_min=cfg.sigma_min, gmm_components=cfg.gmm_components
        )
        rotation_mean: Optional[torch.Tensor] = None
        rotation_std: Optional[torch.Tensor] = None
        rotation_mean2: Optional[torch.Tensor] = None
        rotation_std2: Optional[torch.Tensor] = None
        rotation_weight1: Optional[torch.Tensor] = None
        raw_q_r: Optional[torch.Tensor] = None
        rotation_step: Optional[torch.Tensor] = None
        if r > 0:
            r_block = parts[idx]; idx += 1
            rotation_mean, rotation_std, rotation_mean2, rotation_std2, rotation_weight1 = _parameterize_stream_logits(
                r_block, dim=r, sigma_min=cfg.sigma_min, gmm_components=cfg.gmm_components
            )
        raw_q_f = parts[idx]; idx += 1
        num_q_s = 2 if cfg.scale_step_mode == "dual" else 1
        raw_q_s_parts = parts[idx : idx + num_q_s]; idx += num_q_s
        if r > 0:
            raw_q_r = parts[idx]; idx += 1

        feature_step = _parameterize_quant_step(raw_q_f, cfg.q_base_feature, cfg.q_min)
        scaling_step, raw_q_s = self._parameterize_scaling_steps(raw_q_s_parts)
        if r > 0 and raw_q_r is not None:
            rotation_step = _parameterize_quant_step(raw_q_r, cfg.q_base_rotation, cfg.q_min)

        return EntropyParameters(
            feature_mean=feature_mean,
            feature_std=feature_std,
            scaling_mean=scaling_mean,
            scaling_std=scaling_std,
            feature_quant_adjustment=raw_q_f,
            scaling_quant_adjustment=raw_q_s,
            feature_step=feature_step,
            scaling_step=scaling_step,
            rotation_mean=rotation_mean,
            rotation_std=rotation_std,
            rotation_quant_adjustment=raw_q_r,
            rotation_step=rotation_step,
            feature_mean2=feature_mean2,
            feature_std2=feature_std2,
            feature_weight1=feature_weight1,
            scaling_mean2=scaling_mean2,
            scaling_std2=scaling_std2,
            scaling_weight1=scaling_weight1,
            rotation_mean2=rotation_mean2,
            rotation_std2=rotation_std2,
            rotation_weight1=rotation_weight1,
            hash_feature=hash_feature,
            raw_logits=(raw_logits if return_raw_logits else None),
            norm_stats=norm_stats,
            mode=mode,
            scale_domain=cfg.scale_domain,
            std_parameterization="standard_deviation",
            scale_step_mode=cfg.scale_step_mode,
            gmm_components=int(cfg.gmm_components),
        )

    def forward(
        self,
        hash_feature: torch.Tensor,
        norm_stats: Optional[Dict[str, Any]] = None,
        mode: str = "train",
        return_hash_feature: bool = False,
        return_raw_logits: bool = False,
    ) -> EntropyParameters:
        raw_logits = self.forward_raw(hash_feature)
        return self.split_and_parameterize(
            raw_logits=raw_logits,
            hash_feature=(hash_feature if return_hash_feature else None),
            norm_stats=norm_stats,
            mode=mode,
            return_raw_logits=return_raw_logits,
        )


class SmolGlobalEntropyParams(nn.Module):
    """Hash-free global learnable per-channel Gaussian/GMM parameters and global steps.

    Replaces both Binary Hash Grid and MLP_h with a single 1D parameter vector of length
    `config.output_dim` (e.g., 31 floats for 1-GMM with feat_dim=8, scaling=3, rotation=3
    and 3 stream-level scalar quantization step logits).
    """

    def __init__(self, config: Optional[SmolProbabilityMLPConfig] = None) -> None:
        super().__init__()
        self.config = config if config is not None else SmolProbabilityMLPConfig()
        self.raw_logits = nn.Parameter(torch.zeros((self.config.output_dim,), dtype=torch.float32))
        self._init_gmm_component_biases()

    @torch.no_grad()
    def _init_gmm_component_biases(self) -> None:
        if self.config.gmm_components != 2:
            return
        specs = self.config.slice_specs
        for prefix in ("feature", "scaling", "rotation"):
            s2_key = f"{prefix}_std2_raw"
            w1_key = f"{prefix}_weight1_raw"
            if s2_key in specs:
                a, b = specs[s2_key]
                self.raw_logits.data[a:b].fill_(GMM2_TAIL_STD_RAW_BIAS_INIT)
            if w1_key in specs:
                a, b = specs[w1_key]
                self.raw_logits.data[a:b].fill_(GMM2_CORE_WEIGHT_RAW_BIAS_INIT)

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    def parameter_summary(self) -> Dict[str, Any]:
        total_params = int(self.raw_logits.numel())
        return {
            "num_linear_layers": 0,
            "num_tensors": 1,
            "total_params": total_params,
            "float32_bytes": total_params * 4,
            "float16_bytes": total_params * 2,
            "float32_mb": float(total_params * 4) / (1024.0 * 1024.0),
            "layers": [],
        }

    def _parameterize_scaling_steps(
        self,
        raw_q_parts: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        if cfg.scale_step_mode == "dual":
            raw_q_s1, raw_q_delta = raw_q_parts[0], raw_q_parts[1]
            step_s1 = _parameterize_quant_step(raw_q_s1, cfg.effective_q_base_s1, cfg.q_min)
            step_delta = _parameterize_quant_step(raw_q_delta, cfg.effective_q_base_delta, cfg.q_min)
            return torch.cat([step_s1, step_delta, step_delta], dim=-1), torch.cat(
                [raw_q_s1, raw_q_delta], dim=-1
            )
        raw_q_s = raw_q_parts[0]
        return _parameterize_quant_step(raw_q_s, cfg.q_base_scaling, cfg.q_min), raw_q_s

    def forward(
        self,
        num_pts: int,
        norm_stats: Optional[Dict[str, Any]] = None,
        mode: str = "train",
        return_hash_feature: bool = False,
        return_raw_logits: bool = False,
    ) -> EntropyParameters:
        _ = return_hash_feature
        n = _validate_positive_int("num_pts", int(num_pts), min_val=0)
        with torch.cuda.amp.autocast(enabled=False):
            logits_1 = self.raw_logits.float().unsqueeze(0)
            if not torch.isfinite(logits_1).all():
                raise ValueError("Global entropy raw_logits contains NaN or Inf values.")

            cfg = self.config
            c = cfg.feat_dim
            r = cfg.rotation_dim
            d = cfg.dist_params_per_channel
            sections: List[int] = [d * c, d * 3]
            if r > 0:
                sections.append(d * r)
            sections.append(1)  # raw_q_f
            if cfg.scale_step_mode == "dual":
                sections.extend([1, 1])
            else:
                sections.append(1)
            if r > 0:
                sections.append(1)

            parts = list(torch.split(logits_1, split_size_or_sections=sections, dim=-1))
            idx = 0
            f_block = parts[idx]; idx += 1
            s_block = parts[idx]; idx += 1
            f_m1, f_s1, f_m2, f_s2, f_w1 = _parameterize_stream_logits(
                f_block, dim=c, sigma_min=cfg.sigma_min, gmm_components=cfg.gmm_components
            )
            s_m1, s_s1, s_m2, s_s2, s_w1 = _parameterize_stream_logits(
                s_block, dim=3, sigma_min=cfg.sigma_min, gmm_components=cfg.gmm_components
            )
            r_m1 = r_s1 = r_m2 = r_s2 = r_w1 = raw_q_r = r_step = None
            if r > 0:
                r_block = parts[idx]; idx += 1
                r_m1, r_s1, r_m2, r_s2, r_w1 = _parameterize_stream_logits(
                    r_block, dim=r, sigma_min=cfg.sigma_min, gmm_components=cfg.gmm_components
                )
            raw_q_f = parts[idx]; idx += 1
            num_q_s = 2 if cfg.scale_step_mode == "dual" else 1
            raw_q_s_parts = parts[idx : idx + num_q_s]; idx += num_q_s
            if r > 0:
                raw_q_r = parts[idx]; idx += 1

            f_step = _parameterize_quant_step(raw_q_f, cfg.q_base_feature, cfg.q_min)
            s_step, raw_q_s = self._parameterize_scaling_steps(raw_q_s_parts)
            if r > 0 and raw_q_r is not None:
                r_step = _parameterize_quant_step(raw_q_r, cfg.q_base_rotation, cfg.q_min)

            def _exp(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
                if t is None:
                    return None
                return t.expand(n, -1)

            return EntropyParameters(
                feature_mean=f_m1.expand(n, -1),
                feature_std=f_s1.expand(n, -1),
                scaling_mean=s_m1.expand(n, -1),
                scaling_std=s_s1.expand(n, -1),
                feature_quant_adjustment=raw_q_f.expand(n, -1),
                scaling_quant_adjustment=raw_q_s.expand(n, -1),
                feature_step=f_step.expand(n, -1),
                scaling_step=s_step.expand(n, -1),
                rotation_mean=_exp(r_m1),
                rotation_std=_exp(r_s1),
                rotation_quant_adjustment=_exp(raw_q_r),
                rotation_step=_exp(r_step),
                feature_mean2=_exp(f_m2),
                feature_std2=_exp(f_s2),
                feature_weight1=_exp(f_w1),
                scaling_mean2=_exp(s_m2),
                scaling_std2=_exp(s_s2),
                scaling_weight1=_exp(s_w1),
                rotation_mean2=_exp(r_m2),
                rotation_std2=_exp(r_s2),
                rotation_weight1=_exp(r_w1),
                hash_feature=None,
                raw_logits=(logits_1.expand(n, -1) if return_raw_logits else None),
                norm_stats=norm_stats,
                mode=mode,
                scale_domain=cfg.scale_domain,
                std_parameterization="standard_deviation",
                scale_step_mode=cfg.scale_step_mode,
                gmm_components=int(cfg.gmm_components),
            )


class SmolLocalPosGeomEntropyParams(nn.Module):
    """Hash-free local position geometric context model (PositionEncoder + direct 14D MLP_0 + global feature 1-GMM).

    - Feature stream uses global 1-GMM parameters (2 * feat_dim + 1 scalars, untouched in Phase 1).
    - Scale stream is directly predicted by MLP_0 (with scaling_mean = bar_ell_d + out_mu_s) and per-point step q_s.
    - Rotation stream (mu_r, sigma_r, q_r) is directly predicted by MLP_0.
    """

    def __init__(
        self,
        config: Optional[SmolProbabilityMLPConfig] = None,
        pos_hidden_dim: int = DEFAULT_POS_HIDDEN_DIM,
        knn_k: int = DEFAULT_KNN_K,
        morton_window: int = DEFAULT_MORTON_WINDOW,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else SmolProbabilityMLPConfig()
        if int(self.config.gmm_components) != 1:
            raise ValueError(
                f"SmolLocalPosGeomEntropyParams currently supports gmm_components=1, got {self.config.gmm_components}."
            )
        if self.config.scale_step_mode != "shared":
            raise ValueError(
                f"SmolLocalPosGeomEntropyParams currently supports scale_step_mode='shared', got {self.config.scale_step_mode!r}."
            )
        self.pos_hidden_dim = int(pos_hidden_dim)
        self.knn_k = int(knn_k)
        self.morton_window = int(morton_window)
        # Global 1-GMM parameters strictly for the feature stream: [mean_f(C), raw_std_f(C), raw_q_f(1)]
        self.feature_raw_logits = nn.Parameter(
            torch.zeros((2 * self.config.feat_dim + 1,), dtype=torch.float32)
        )
        self.pos_encoder = SmolLocalPositionEncoder(
            in_dim=DEFAULT_POS_FEAT_DIM,
            hidden_dim=self.pos_hidden_dim,
        )
        self.mlp_0 = SmolLocalGeomPredictorMLP0(
            hidden_dim=self.pos_hidden_dim,
            rotation_dim=self.config.rotation_dim,
        )

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    def ordered_serialized_tensors(self) -> List[Tuple[str, torch.Tensor]]:
        """Deterministic tensor order for compact SMOLGE02 binary serialization."""
        return [
            ("feature_raw_logits", self.feature_raw_logits),
            ("pos_encoder.fc1.weight", self.pos_encoder.fc1.weight),
            ("pos_encoder.fc1.bias", self.pos_encoder.fc1.bias),
            ("pos_encoder.fc2.weight", self.pos_encoder.fc2.weight),
            ("pos_encoder.fc2.bias", self.pos_encoder.fc2.bias),
            ("pos_encoder.norm.weight", self.pos_encoder.norm.weight),
            ("pos_encoder.norm.bias", self.pos_encoder.norm.bias),
            ("mlp_0.fc1.weight", self.mlp_0.fc1.weight),
            ("mlp_0.fc1.bias", self.mlp_0.fc1.bias),
            ("mlp_0.fc2.weight", self.mlp_0.fc2.weight),
            ("mlp_0.fc2.bias", self.mlp_0.fc2.bias),
        ]

    def parameter_summary(self) -> Dict[str, Any]:
        tensors = self.ordered_serialized_tensors()
        total_params = sum(int(t.numel()) for _, t in tensors)
        return {
            "num_linear_layers": 4,
            "num_tensors": len(tensors),
            "total_params": total_params,
            "float32_bytes": total_params * 4,
            "float16_bytes": total_params * 2,
            "float32_mb": float(total_params * 4) / (1024.0 * 1024.0),
            "pos_hidden_dim": int(self.pos_hidden_dim),
            "layers": [
                {"name": name, "shape": list(t.shape), "numel": int(t.numel())}
                for name, t in tensors
            ],
        }

    def _split_feature_global(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.config.feat_dim
        logits_1 = self.feature_raw_logits.float().unsqueeze(0)
        if not torch.isfinite(logits_1).all():
            raise ValueError("LocalPosGeom feature_raw_logits contains NaN or Inf values.")
        f_mean = logits_1[:, :c]
        f_std_raw = logits_1[:, c : 2 * c]
        raw_q_f = logits_1[:, 2 * c : 2 * c + 1]
        return f_mean, f_std_raw, raw_q_f

    def _run_chunk(
        self,
        pos_feats: torch.Tensor,
        bar_ell_d: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        cfg = self.config
        h_pos = self.pos_encoder(pos_feats)  # [B, d]
        out = self.mlp_0(h_pos)  # [B, 7 or 14]

        out_mu_s = out[:, 0:3]
        raw_std_s = out[:, 3:6]
        raw_q_s = out[:, 6:7]

        s_mean = bar_ell_d + out_mu_s
        s_std = F.softplus(raw_std_s) + float(cfg.sigma_min)
        s_step = _parameterize_quant_step(raw_q_s, cfg.q_base_scaling, cfg.q_min)

        r_mean = r_std = raw_q_r = r_step = None
        if cfg.rotation_dim > 0:
            r_mean = out[:, 7:10]
            raw_std_r = out[:, 10:13]
            raw_q_r = out[:, 13:14]
            r_std = F.softplus(raw_std_r) + float(cfg.sigma_min)
            r_step = _parameterize_quant_step(raw_q_r, cfg.q_base_rotation, cfg.q_min)

        return s_mean, s_std, raw_q_s, s_step, r_mean, r_std, raw_q_r, r_step

    def forward(
        self,
        geom_cache: PositionGeometryCache,
        norm_stats: Optional[Dict[str, Any]] = None,
        mode: str = "train",
        chunk_size: Optional[int] = None,
        return_hash_feature: bool = False,
        return_raw_logits: bool = False,
        return_stats: bool = False,
    ) -> EntropyParameters:
        _ = (return_hash_feature, return_raw_logits)
        cfg = self.config
        n = int(geom_cache.num_pts)
        dev = self.feature_raw_logits.device
        deterministic_chunked = mode in ("eval", "encode", "decode") or (chunk_size is not None)
        eff_chunk = int(DEFAULT_GEOM_CHUNK_SIZE if chunk_size is None else chunk_size)

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if mode in ("eval", "encode", "decode"):
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.cuda.amp.autocast(enabled=False):
                f_mean_1, f_std_raw_1, raw_q_f_1 = self._split_feature_global()
                f_std_1 = F.softplus(f_std_raw_1) + float(cfg.sigma_min)
                f_step_1 = _parameterize_quant_step(raw_q_f_1, cfg.q_base_feature, cfg.q_min)

                if n == 0:
                    empty_r = (
                        torch.empty((0, cfg.rotation_dim), dtype=torch.float32, device=dev)
                        if cfg.rotation_dim > 0
                        else None
                    )
                    empty_rq = (
                        torch.empty((0, 1), dtype=torch.float32, device=dev)
                        if cfg.rotation_dim > 0
                        else None
                    )
                    return EntropyParameters(
                        feature_mean=torch.empty((0, cfg.feat_dim), dtype=torch.float32, device=dev),
                        feature_std=torch.empty((0, cfg.feat_dim), dtype=torch.float32, device=dev),
                        scaling_mean=torch.empty((0, 3), dtype=torch.float32, device=dev),
                        scaling_std=torch.empty((0, 3), dtype=torch.float32, device=dev),
                        feature_quant_adjustment=torch.empty((0, 1), dtype=torch.float32, device=dev),
                        scaling_quant_adjustment=torch.empty((0, 1), dtype=torch.float32, device=dev),
                        feature_step=torch.empty((0, 1), dtype=torch.float32, device=dev),
                        scaling_step=torch.empty((0, 1), dtype=torch.float32, device=dev),
                        rotation_mean=empty_r,
                        rotation_std=empty_r,
                        rotation_quant_adjustment=empty_rq,
                        rotation_step=empty_rq,
                        hash_feature=None,
                        raw_logits=None,
                        norm_stats=norm_stats,
                        mode=mode,
                        scale_domain=cfg.scale_domain,
                        std_parameterization="standard_deviation",
                        scale_step_mode=cfg.scale_step_mode,
                        gmm_components=int(cfg.gmm_components),
                    )

                if deterministic_chunked and n > eff_chunk:
                    s_m_list, s_s_list, rq_s_list, st_s_list = [], [], [], []
                    r_m_list, r_s_list, rq_r_list, st_r_list = [], [], [], []
                    for start in range(0, n, eff_chunk):
                        end = min(n, start + eff_chunk)
                        sm, ss, rqs, sts, rm, rs, rqr, str_ = self._run_chunk(
                            geom_cache.pos_feats[start:end],
                            geom_cache.bar_ell_d[start:end],
                        )
                        s_m_list.append(sm); s_s_list.append(ss)
                        rq_s_list.append(rqs); st_s_list.append(sts)
                        if cfg.rotation_dim > 0:
                            assert rm is not None and rs is not None and rqr is not None and str_ is not None
                            r_m_list.append(rm); r_s_list.append(rs)
                            rq_r_list.append(rqr); st_r_list.append(str_)
                    s_mean = torch.cat(s_m_list, dim=0)
                    s_std = torch.cat(s_s_list, dim=0)
                    raw_q_s = torch.cat(rq_s_list, dim=0)
                    s_step = torch.cat(st_s_list, dim=0)
                    if cfg.rotation_dim > 0:
                        r_mean = torch.cat(r_m_list, dim=0)
                        r_std = torch.cat(r_s_list, dim=0)
                        raw_q_r = torch.cat(rq_r_list, dim=0)
                        r_step = torch.cat(st_r_list, dim=0)
                    else:
                        r_mean = r_std = raw_q_r = r_step = None
                else:
                    s_mean, s_std, raw_q_s, s_step, r_mean, r_std, raw_q_r, r_step = self._run_chunk(
                        geom_cache.pos_feats,
                        geom_cache.bar_ell_d,
                    )

                out_stats = dict(norm_stats) if isinstance(norm_stats, dict) else {}
                if return_stats or mode in ("eval", "encode", "decode"):
                    out_stats.update(
                        {
                            "l0_ratio": float(geom_cache.l0_ratio),
                            "log_d_med": float(geom_cache.log_d_med),
                            "voxel_step": float(geom_cache.voxel_step),
                        }
                    )

                return EntropyParameters(
                    feature_mean=f_mean_1.expand(n, -1),
                    feature_std=f_std_1.expand(n, -1),
                    scaling_mean=s_mean,
                    scaling_std=s_std,
                    feature_quant_adjustment=raw_q_f_1.expand(n, -1),
                    scaling_quant_adjustment=raw_q_s,
                    feature_step=f_step_1.expand(n, -1),
                    scaling_step=s_step,
                    rotation_mean=r_mean,
                    rotation_std=r_std,
                    rotation_quant_adjustment=raw_q_r,
                    rotation_step=r_step,
                    hash_feature=None,
                    raw_logits=None,
                    norm_stats=(out_stats if out_stats else None),
                    mode=mode,
                    scale_domain=cfg.scale_domain,
                    std_parameterization="standard_deviation",
                    scale_step_mode=cfg.scale_step_mode,
                    gmm_components=int(cfg.gmm_components),
                )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class SmolHierQKVGeomEntropyParams(nn.Module):
    """Hash-free 3-level hierarchical Bidirectional Gaussian Mahalanobis Kernel context model (GMKC).

    - Shared PositionEncoder (13 -> 32 -> 16 + LN) produces h_pos for all N points.
    - L0 (~10%): MLP_0 (16 -> 32 -> 7/14) anchored at bar_ell_d_i, global 1-GMM feature, optional PCA local rot head.
    - L1 (~25%): SmolMahalanobisKernelBlock querying L0 (Top-K_nbr).
    - L2 (~65%): SmolMahalanobisKernelBlock querying L0 U L1 (Top-K_nbr).
    """

    def __init__(
        self,
        config: Optional[SmolProbabilityMLPConfig] = None,
        pos_hidden_dim: int = DEFAULT_POS_HIDDEN_DIM,
        knn_k: int = DEFAULT_KNN_K,
        cross_k: int = DEFAULT_CROSS_K,
        morton_window: int = DEFAULT_MORTON_WINDOW,
        cross_attn_mode: str = "maha_kernel",
        enable_feature_context: bool = False,
        detach_ref_feat: bool = False,
        enable_local_rot_frame: bool = False,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else SmolProbabilityMLPConfig()
        if int(self.config.gmm_components) != 1:
            raise ValueError(
                f"SmolHierQKVGeomEntropyParams currently supports gmm_components=1, got {self.config.gmm_components}."
            )
        if self.config.scale_step_mode != "shared":
            raise ValueError(
                f"SmolHierQKVGeomEntropyParams currently supports scale_step_mode='shared', got {self.config.scale_step_mode!r}."
            )
        if cross_attn_mode not in SUPPORTED_CROSS_ATTN_MODES:
            raise ValueError(
                f"Unsupported cross_attn_mode={cross_attn_mode!r}; expected {SUPPORTED_CROSS_ATTN_MODES}."
            )
        self.pos_hidden_dim = int(pos_hidden_dim)
        self.knn_k = int(knn_k)
        self.cross_k = int(cross_k)
        self.morton_window = int(morton_window)
        self.cross_attn_mode = str(cross_attn_mode)
        self.enable_feature_context = bool(enable_feature_context)
        self.detach_ref_feat = bool(detach_ref_feat)
        self.enable_local_rot_frame = bool(enable_local_rot_frame) and (int(self.config.rotation_dim) > 0)
        self._last_train_q_loc: Optional[torch.Tensor] = None

        self.feature_raw_logits = nn.Parameter(
            torch.zeros((2 * self.config.feat_dim + 1,), dtype=torch.float32)
        )
        self.pos_encoder = SmolLocalPositionEncoder(
            in_dim=DEFAULT_POS_FEAT_DIM,
            hidden_dim=self.pos_hidden_dim,
        )
        self.mlp_0 = SmolLocalGeomPredictorMLP0(
            hidden_dim=self.pos_hidden_dim,
            rotation_dim=(0 if self.enable_local_rot_frame else self.config.rotation_dim),
        )
        self.rot_head_l0: Optional[SmolLocalRotPredictor] = (
            SmolLocalRotPredictor(hidden_dim=self.pos_hidden_dim) if self.enable_local_rot_frame else None
        )
        self.cross_blocks = nn.ModuleList(
            [
                SmolMahalanobisKernelBlock(
                    hidden_dim=self.pos_hidden_dim,
                    rotation_dim=self.config.rotation_dim,
                    attn_mode=self.cross_attn_mode,
                    feat_dim=self.config.feat_dim,
                    enable_feature_context=self.enable_feature_context,
                    detach_ref_feat=self.detach_ref_feat,
                    enable_local_rot_frame=self.enable_local_rot_frame,
                )
                for _ in range(2)
            ]
        )

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    def ordered_serialized_tensors(self) -> List[Tuple[str, torch.Tensor]]:
        """Deterministic tensor order for compact SMOLGE06 binary serialization."""
        out: List[Tuple[str, torch.Tensor]] = [
            ("feature_raw_logits", self.feature_raw_logits),
            ("pos_encoder.fc1.weight", self.pos_encoder.fc1.weight),
            ("pos_encoder.fc1.bias", self.pos_encoder.fc1.bias),
            ("pos_encoder.fc2.weight", self.pos_encoder.fc2.weight),
            ("pos_encoder.fc2.bias", self.pos_encoder.fc2.bias),
            ("pos_encoder.norm.weight", self.pos_encoder.norm.weight),
            ("pos_encoder.norm.bias", self.pos_encoder.norm.bias),
            ("mlp_0.fc1.weight", self.mlp_0.fc1.weight),
            ("mlp_0.fc1.bias", self.mlp_0.fc1.bias),
            ("mlp_0.fc2.weight", self.mlp_0.fc2.weight),
            ("mlp_0.fc2.bias", self.mlp_0.fc2.bias),
        ]
        if self.enable_local_rot_frame:
            assert self.rot_head_l0 is not None
            out.extend(self.rot_head_l0.ordered_tensors("rot_head_l0"))
        for lvl_i, blk in enumerate(self.cross_blocks):
            assert isinstance(blk, SmolMahalanobisKernelBlock)
            out.extend(blk.ordered_tensors(f"cross_blocks.{lvl_i}"))
        return out

    def parameter_summary(self) -> Dict[str, Any]:
        tensors = self.ordered_serialized_tensors()
        total_params = sum(int(t.numel()) for _, t in tensors)
        base_lin = 4 + 2 * (3 if self.cross_attn_mode == "maha_kernel" else 2)
        feat_lin = (2 * (3 if self.cross_attn_mode == "maha_kernel" else 2)) if self.enable_feature_context else 0
        rot_lin = 6 if self.enable_local_rot_frame else 0
        return {
            "num_linear_layers": base_lin + feat_lin + rot_lin,
            "num_tensors": len(tensors),
            "total_params": total_params,
            "float32_bytes": total_params * 4,
            "float16_bytes": total_params * 2,
            "float32_mb": float(total_params * 4) / (1024.0 * 1024.0),
            "pos_hidden_dim": int(self.pos_hidden_dim),
            "cross_k": int(self.cross_k),
            "cross_attn_mode": str(self.cross_attn_mode),
            "enable_feature_context": bool(self.enable_feature_context),
            "detach_ref_feat": bool(self.detach_ref_feat),
            "enable_local_rot_frame": bool(self.enable_local_rot_frame),
            "layers": [
                {"name": name, "shape": list(t.shape), "numel": int(t.numel())}
                for name, t in tensors
            ],
        }

    def predict_feature_global(
        self,
        num_pts: int,
        check_finite: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        c = cfg.feat_dim
        logits_1 = self.feature_raw_logits.float().unsqueeze(0)
        if check_finite and not torch.isfinite(logits_1).all():
            raise ValueError("HierQKV feature_raw_logits contains NaN or Inf values.")
        f_mean_1 = logits_1[:, :c]
        f_std_1 = F.softplus(logits_1[:, c : 2 * c]) + float(cfg.sigma_min)
        raw_q_f_1 = logits_1[:, 2 * c : 2 * c + 1]
        f_step_1 = _parameterize_quant_step(raw_q_f_1, cfg.q_base_feature, cfg.q_min)
        return (
            f_mean_1.expand(num_pts, -1),
            f_std_1.expand(num_pts, -1),
            raw_q_f_1.expand(num_pts, -1),
            f_step_1.expand(num_pts, -1),
        )

    def _parameterize_geom_out(
        self,
        out: torch.Tensor,
        s_anchor: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        cfg = self.config
        s_mean = s_anchor + out[:, 0:3]
        s_std = F.softplus(out[:, 3:6]) + float(cfg.sigma_min)
        raw_q_s = out[:, 6:7]
        s_step = _parameterize_quant_step(raw_q_s, cfg.q_base_scaling, cfg.q_min)
        r_mean = r_std = raw_q_r = r_step = None
        if cfg.rotation_dim > 0 and out.shape[1] >= 14:
            r_mean = out[:, 7:10]
            r_std = F.softplus(out[:, 10:13]) + float(cfg.sigma_min)
            raw_q_r = out[:, 13:14]
            r_step = _parameterize_quant_step(raw_q_r, cfg.q_base_rotation, cfg.q_min)
        return s_mean, s_std, raw_q_s, s_step, r_mean, r_std, raw_q_r, r_step

    def _parameterize_local_rot_out(
        self,
        rot_out: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        r_mean = rot_out[:, 0:3]
        r_std = F.softplus(rot_out[:, 3:6]) + float(cfg.sigma_min)
        raw_q_r = rot_out[:, 6:9]
        r_step = _parameterize_quant_step(raw_q_r, cfg.q_base_rotation, cfg.q_min)
        return r_mean, r_std, raw_q_r, r_step

    def predict_level_local_rot(
        self,
        level_tag: str,
        ctx_feat: torch.Tensor,
        coh_n: torch.Tensor,
        coh_t: torch.Tensor,
        decoded_log_s: torch.Tensor,
        chunk_size: Optional[int] = None,
        mode: str = "train",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict local D2 RP distribution & 3-axis anisotropic steps (Q_x, Q_y, Q_z) for a level."""
        if not self.enable_local_rot_frame:
            raise RuntimeError("predict_level_local_rot called when enable_local_rot_frame=False.")
        if level_tag == "l0":
            head = self.rot_head_l0
        elif level_tag == "l1":
            blk0 = self.cross_blocks[0]
            assert isinstance(blk0, SmolMahalanobisKernelBlock)
            head = blk0.rot_head
        elif level_tag == "l2":
            blk1 = self.cross_blocks[1]
            assert isinstance(blk1, SmolMahalanobisKernelBlock)
            head = blk1.rot_head
        else:
            raise ValueError(f"Unsupported level_tag={level_tag!r}; expected 'l0', 'l1', or 'l2'.")
        assert head is not None
        m = int(ctx_feat.shape[0])
        dev = ctx_feat.device
        if m == 0:
            e3 = torch.empty((0, 3), dtype=torch.float32, device=dev)
            return e3, e3, e3, e3
        deterministic_chunked = mode in ("eval", "encode", "decode") or (chunk_size is not None)
        eff_chunk = int(DEFAULT_GEOM_CHUNK_SIZE if chunk_size is None else chunk_size)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if mode in ("eval", "encode", "decode"):
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.cuda.amp.autocast(enabled=False):
                aniso_s = compute_scale_anisotropy_features(decoded_log_s)
                x_all = torch.cat((ctx_feat, coh_n, coh_t, aniso_s), dim=-1)
                if deterministic_chunked and m > eff_chunk:
                    outs = [head(x_all[s : min(m, s + eff_chunk)]) for s in range(0, m, eff_chunk)]
                    rot_out = torch.cat(outs, dim=0)
                else:
                    rot_out = head(x_all)
                return self._parameterize_local_rot_out(rot_out)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def _parameterize_feat_out(
        self,
        feat_out: torch.Tensor,
        f_ref: torch.Tensor,
        check_finite: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        c = cfg.feat_dim
        logits_1 = self.feature_raw_logits.float().unsqueeze(0)
        if check_finite and not torch.isfinite(logits_1).all():
            raise ValueError("HierQKV feature_raw_logits contains NaN or Inf values.")
        base_raw_std = logits_1[:, c : 2 * c]
        base_raw_q = logits_1[:, 2 * c : 2 * c + 1]
        f_mean = f_ref + feat_out[:, :c]
        f_std = F.softplus(base_raw_std + feat_out[:, c : 2 * c]) + float(cfg.sigma_min)
        raw_q_f = base_raw_q + feat_out[:, 2 * c : 2 * c + 1]
        f_step = _parameterize_quant_step(raw_q_f, cfg.q_base_feature, cfg.q_min)
        return f_mean, f_std, raw_q_f, f_step

    def encode_all_positions(
        self,
        geom_cache: HierPositionGeometryCache,
        chunk_size: Optional[int] = None,
        mode: str = "train",
    ) -> torch.Tensor:
        """Compute h_pos [N, d] for all points (chunked deterministically for eval/encode/decode)."""
        n = int(geom_cache.num_pts)
        dev = self.feature_raw_logits.device
        if n == 0:
            return torch.empty((0, self.pos_hidden_dim), dtype=torch.float32, device=dev)
        deterministic_chunked = mode in ("eval", "encode", "decode") or (chunk_size is not None)
        eff_chunk = int(DEFAULT_GEOM_CHUNK_SIZE if chunk_size is None else chunk_size)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if mode in ("eval", "encode", "decode"):
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.cuda.amp.autocast(enabled=False):
                pos_feats = geom_cache.pos_feats
                if deterministic_chunked and n > eff_chunk:
                    parts = [
                        self.pos_encoder(pos_feats[s : min(n, s + eff_chunk)])
                        for s in range(0, n, eff_chunk)
                    ]
                    return torch.cat(parts, dim=0)
                return self.pos_encoder(pos_feats)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def predict_level_l0(
        self,
        geom_cache: HierPositionGeometryCache,
        h_pos: torch.Tensor,
        chunk_size: Optional[int] = None,
        mode: str = "train",
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Predict L0 Scale & Rotation parameters using MLP_0 anchored at bar_ell_d."""
        l0_idx = geom_cache.l0_idx
        n0 = int(l0_idx.numel())
        dev = h_pos.device
        cfg = self.config
        if n0 == 0:
            er = torch.empty((0, cfg.rotation_dim), dtype=torch.float32, device=dev) if cfg.rotation_dim > 0 else None
            eq = torch.empty((0, 1), dtype=torch.float32, device=dev) if cfg.rotation_dim > 0 else None
            return (
                torch.empty((0, 3), dtype=torch.float32, device=dev),
                torch.empty((0, 3), dtype=torch.float32, device=dev),
                torch.empty((0, 1), dtype=torch.float32, device=dev),
                torch.empty((0, 1), dtype=torch.float32, device=dev),
                er, er, eq, eq,
            )

        deterministic_chunked = mode in ("eval", "encode", "decode") or (chunk_size is not None)
        eff_chunk = int(DEFAULT_GEOM_CHUNK_SIZE if chunk_size is None else chunk_size)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if mode in ("eval", "encode", "decode"):
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.cuda.amp.autocast(enabled=False):
                h0 = h_pos[l0_idx]
                a0 = geom_cache.bar_ell_d[l0_idx]
                if deterministic_chunked and n0 > eff_chunk:
                    outs = [self.mlp_0(h0[s : min(n0, s + eff_chunk)]) for s in range(0, n0, eff_chunk)]
                    out0 = torch.cat(outs, dim=0)
                else:
                    out0 = self.mlp_0(h0)
                return self._parameterize_geom_out(out0, a0)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def predict_level_cross(
        self,
        level_idx: int,
        geom_cache: HierPositionGeometryCache,
        h_pos: torch.Tensor,
        ref_log_s: torch.Tensor,
        ref_v_rp: Optional[torch.Tensor],
        ref_feat: Optional[torch.Tensor] = None,
        chunk_size: Optional[int] = None,
        mode: str = "train",
        return_attn_stats: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        Dict[str, float],
    ]:
        """Predict L1 (level_idx=0, ref=L0) or L2 (level_idx=1, ref=L0 U L1) Scale, Rotation, & optional Feature."""
        if level_idx not in (0, 1):
            raise ValueError(f"level_idx must be 0 (L1) or 1 (L2), got {level_idx}.")
        q_idx = geom_cache.l1_idx if level_idx == 0 else geom_cache.l2_idx
        ref_idx = geom_cache.l0_idx if level_idx == 0 else geom_cache.l01_idx
        edge = geom_cache.l1_to_l0 if level_idx == 0 else geom_cache.l2_to_l01
        blk = self.cross_blocks[level_idx]
        assert isinstance(blk, SmolMahalanobisKernelBlock)

        m = int(q_idx.numel())
        r = int(ref_idx.numel())
        dev = h_pos.device
        cfg = self.config
        stats: Dict[str, float] = {}
        if m == 0:
            er = (
                torch.empty((0, cfg.rotation_dim), dtype=torch.float32, device=dev)
                if (cfg.rotation_dim > 0 and not self.enable_local_rot_frame)
                else None
            )
            eq = (
                torch.empty((0, 1), dtype=torch.float32, device=dev)
                if (cfg.rotation_dim > 0 and not self.enable_local_rot_frame)
                else None
            )
            ef = torch.empty((0, cfg.feat_dim), dtype=torch.float32, device=dev) if self.enable_feature_context else None
            efq = torch.empty((0, 1), dtype=torch.float32, device=dev) if self.enable_feature_context else None
            lrot_aux = (
                (
                    torch.empty((0, self.pos_hidden_dim), dtype=torch.float32, device=dev),
                    torch.empty((0, 4), dtype=torch.float32, device=dev),
                    torch.empty((0, 1), dtype=torch.float32, device=dev),
                    torch.empty((0, 1), dtype=torch.float32, device=dev),
                )
                if self.enable_local_rot_frame
                else None
            )
            return (
                torch.empty((0, 3), dtype=torch.float32, device=dev),
                torch.empty((0, 3), dtype=torch.float32, device=dev),
                torch.empty((0, 1), dtype=torch.float32, device=dev),
                torch.empty((0, 1), dtype=torch.float32, device=dev),
                er, er, eq, eq, ef, ef, efq, efq, lrot_aux, stats,
            )
        if r == 0:
            raise RuntimeError(f"Empty reference pool for cross-layer level_idx={level_idx} with m={m} queries.")
        if self.enable_feature_context and ref_feat is None:
            raise ValueError("ref_feat must be provided when enable_feature_context=True.")
        if self.enable_local_rot_frame and ref_v_rp is None:
            raise ValueError("ref_v_rp must be provided when enable_local_rot_frame=True.")

        deterministic_chunked = mode in ("eval", "encode", "decode") or (chunk_size is not None)
        eff_chunk = int(DEFAULT_GEOM_CHUNK_SIZE if chunk_size is None else chunk_size)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if mode in ("eval", "encode", "decode"):
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.cuda.amp.autocast(enabled=False):
                rot_ref, scale2_ref, mean_log_s_ref, e_min_ref, e_max_ref = precompute_ref_ellipsoid_metric(
                    ref_log_s=ref_log_s,
                    ref_v_rp=ref_v_rp,
                )

                q_pca_q_all: Optional[torch.Tensor] = None
                if self.enable_local_rot_frame:
                    pca_q_all, _, _ = geom_cache.get_pca_local_frames()
                    q_pca_q_all = pca_q_all[q_idx]

                xyz_ref_all = geom_cache.xyz[ref_idx]
                xyz_q_all = geom_cache.xyz[q_idx]
                h_pos_q_all = h_pos[q_idx]
                q_bar_ell_all = geom_cache.bar_ell_d[q_idx]

                feat_out_all: Optional[torch.Tensor] = None
                f_ref_all: Optional[torch.Tensor] = None
                local_rot_aux: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None

                # Training runs full level in one call (faster, zero extra peak VRAM); eval/encode/decode chunks deterministically.
                if deterministic_chunked and m > eff_chunk:
                    out_list, sref_list = [], []
                    fout_list: List[torch.Tensor] = []
                    fref_list: List[torch.Tensor] = []
                    qloc_list: List[torch.Tensor] = []
                    cohn_list: List[torch.Tensor] = []
                    coht_list: List[torch.Tensor] = []
                    ent_sum = 0.0
                    top1_sum = 0.0
                    f_ent_sum = 0.0
                    f_top1_sum = 0.0
                    tau_g_sum = torch.zeros((4,), dtype=torch.float64, device=dev)
                    tau_f_sum = torch.zeros((4,), dtype=torch.float64, device=dev)
                    has_tau_g = False
                    has_tau_f = False
                    for s in range(0, m, eff_chunk):
                        e = min(m, s + eff_chunk)
                        o_c, sr_c, alpha_c, fo_c, fr_c, af_c, tg_c, tf_c = blk.forward_chunk(
                            h_pos_q=h_pos_q_all[s:e],
                            xyz_q=xyz_q_all[s:e],
                            q_bar_ell_d=q_bar_ell_all[s:e],
                            nbr_idx=edge.nbr_ref_local_idx[s:e],
                            log_one_plus_d=edge.log_one_plus_d_ratio[s:e],
                            d_qry_maha=edge.d_qry_maha[s:e],
                            xyz_ref_all=xyz_ref_all,
                            rot_ref_all=rot_ref,
                            scale2_ref_all=scale2_ref,
                            mean_log_s_ref_all=mean_log_s_ref,
                            ref_log_s_all=ref_log_s,
                            ref_feat_all=ref_feat,
                        )
                        out_list.append(o_c)
                        sref_list.append(sr_c)
                        if self.enable_feature_context:
                            assert fo_c is not None and fr_c is not None
                            fout_list.append(fo_c)
                            fref_list.append(fr_c)
                        if self.enable_local_rot_frame:
                            assert q_pca_q_all is not None
                            ql_c, cn_c, ct_c = compute_nbr_local_frames(
                                e_min_ref=e_min_ref,
                                e_max_ref=e_max_ref,
                                nbr_idx=edge.nbr_ref_local_idx[s:e],
                                alpha_det=alpha_c.detach(),
                                fallback_pca_q_loc=q_pca_q_all[s:e],
                            )
                            qloc_list.append(ql_c)
                            cohn_list.append(cn_c)
                            coht_list.append(ct_c)
                        if return_attn_stats:
                            with torch.no_grad():
                                ent_sum += float(
                                    (-(alpha_c * torch.log(alpha_c.clamp_min(1e-12))).sum(dim=-1)).sum().item()
                                )
                                top1_sum += float(alpha_c.max(dim=-1).values.sum().item())
                                if af_c is not None:
                                    f_ent_sum += float(
                                        (-(af_c * torch.log(af_c.clamp_min(1e-12))).sum(dim=-1)).sum().item()
                                    )
                                    f_top1_sum += float(af_c.max(dim=-1).values.sum().item())
                                if tg_c is not None:
                                    tau_g_sum = tau_g_sum + tg_c.to(torch.float64).sum(dim=0)
                                    has_tau_g = True
                                if tf_c is not None:
                                    tau_f_sum = tau_f_sum + tf_c.to(torch.float64).sum(dim=0)
                                    has_tau_f = True
                    out_all = torch.cat(out_list, dim=0)
                    s_ref_all = torch.cat(sref_list, dim=0)
                    if self.enable_feature_context:
                        feat_out_all = torch.cat(fout_list, dim=0)
                        f_ref_all = torch.cat(fref_list, dim=0)
                    if self.enable_local_rot_frame:
                        qloc_all = torch.cat(qloc_list, dim=0)
                        cohn_all = torch.cat(cohn_list, dim=0)
                        coht_all = torch.cat(coht_list, dim=0)
                        local_rot_aux = (h_pos_q_all, qloc_all, cohn_all, coht_all)
                    if return_attn_stats:
                        stats["attn_entropy_mean"] = ent_sum / float(m)
                        stats["attn_top1_mean"] = top1_sum / float(m)
                        if self.enable_feature_context:
                            stats["feat_attn_entropy_mean"] = f_ent_sum / float(m)
                            stats["feat_attn_top1_mean"] = f_top1_sum / float(m)
                        if local_rot_aux is not None:
                            stats["coh_n_mean"] = float(local_rot_aux[2].mean().item())
                            stats["coh_t_mean"] = float(local_rot_aux[3].mean().item())
                        if has_tau_g:
                            tg_mean = (tau_g_sum / float(m)).cpu().tolist()
                            stats["tau_g_ref"] = float(tg_mean[0])
                            stats["tau_g_qry"] = float(tg_mean[1])
                            stats["tau_g_iso"] = float(tg_mean[2])
                            stats["tau_g_vol"] = float(tg_mean[3])
                        if has_tau_f:
                            tf_mean = (tau_f_sum / float(m)).cpu().tolist()
                            stats["tau_f_ref"] = float(tf_mean[0])
                            stats["tau_f_qry"] = float(tf_mean[1])
                            stats["tau_f_iso"] = float(tf_mean[2])
                            stats["tau_f_vol"] = float(tf_mean[3])
                else:
                    out_all, s_ref_all, alpha_all, feat_out_all, f_ref_all, alpha_f_all, tg_all, tf_all = (
                        blk.forward_chunk(
                            h_pos_q=h_pos_q_all,
                            xyz_q=xyz_q_all,
                            q_bar_ell_d=q_bar_ell_all,
                            nbr_idx=edge.nbr_ref_local_idx,
                            log_one_plus_d=edge.log_one_plus_d_ratio,
                            d_qry_maha=edge.d_qry_maha,
                            xyz_ref_all=xyz_ref_all,
                            rot_ref_all=rot_ref,
                            scale2_ref_all=scale2_ref,
                            mean_log_s_ref_all=mean_log_s_ref,
                            ref_log_s_all=ref_log_s,
                            ref_feat_all=ref_feat,
                        )
                    )
                    if self.enable_local_rot_frame:
                        assert q_pca_q_all is not None
                        qloc_all, cohn_all, coht_all = compute_nbr_local_frames(
                            e_min_ref=e_min_ref,
                            e_max_ref=e_max_ref,
                            nbr_idx=edge.nbr_ref_local_idx,
                            alpha_det=alpha_all.detach(),
                            fallback_pca_q_loc=q_pca_q_all,
                        )
                        local_rot_aux = (h_pos_q_all, qloc_all, cohn_all, coht_all)
                    if return_attn_stats:
                        with torch.no_grad():
                            stats["attn_entropy_mean"] = float(
                                (-(alpha_all * torch.log(alpha_all.clamp_min(1e-12))).sum(dim=-1)).mean().item()
                            )
                            stats["attn_top1_mean"] = float(alpha_all.max(dim=-1).values.mean().item())
                            if alpha_f_all is not None:
                                stats["feat_attn_entropy_mean"] = float(
                                    (-(alpha_f_all * torch.log(alpha_f_all.clamp_min(1e-12))).sum(dim=-1)).mean().item()
                                )
                                stats["feat_attn_top1_mean"] = float(alpha_f_all.max(dim=-1).values.mean().item())
                            if local_rot_aux is not None:
                                stats["coh_n_mean"] = float(local_rot_aux[2].mean().item())
                                stats["coh_t_mean"] = float(local_rot_aux[3].mean().item())
                            if tg_all is not None:
                                tg_mean = tg_all.mean(dim=0).cpu().tolist()
                                stats["tau_g_ref"] = float(tg_mean[0])
                                stats["tau_g_qry"] = float(tg_mean[1])
                                stats["tau_g_iso"] = float(tg_mean[2])
                                stats["tau_g_vol"] = float(tg_mean[3])
                            if tf_all is not None:
                                tf_mean = tf_all.mean(dim=0).cpu().tolist()
                                stats["tau_f_ref"] = float(tf_mean[0])
                                stats["tau_f_qry"] = float(tf_mean[1])
                                stats["tau_f_iso"] = float(tf_mean[2])
                                stats["tau_f_vol"] = float(tf_mean[3])

                sm, ss, rqs, sts, rm, rs, rqr, str_ = self._parameterize_geom_out(out_all, s_ref_all)
                fm = fs = rqf = stf = None
                if self.enable_feature_context:
                    assert feat_out_all is not None and f_ref_all is not None
                    fm, fs, rqf, stf = self._parameterize_feat_out(
                        feat_out_all, f_ref_all, check_finite=(mode != "train")
                    )
                return sm, ss, rqs, sts, rm, rs, rqr, str_, fm, fs, rqf, stf, local_rot_aux, stats
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def forward_causal(
        self,
        geom_cache: HierPositionGeometryCache,
        raw_scaling: torch.Tensor,
        raw_rotation: Optional[torch.Tensor],
        raw_feature: Optional[torch.Tensor] = None,
        mode: str = "train",
        generator: Optional[torch.Generator] = None,
        chunk_size: Optional[int] = None,
        max_abs_symbol: int = (1 << 23) - 1,
        check_symbol_bounds: bool = True,
        return_stats: bool = False,
        step_recon_scale: float = 1.0,
    ) -> Tuple[
        EntropyParameters,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Run full causal L0 -> L1 -> L2 prediction + quantization for train or eval_hard/encode.

        Returns:
            (ep, q_scaling, sym_scaling, q_rotation_global, sym_rotation, q_feature, sym_feature, coded_rotation)
            where `coded_rotation` equals quantized local delta_v_rp when `enable_local_rot_frame=True`
            (used for NLL evaluation), else equals `q_rotation_global`.
        """
        from utils.smol_quantization import hard_quantization, training_quantization

        cfg = self.config
        n = int(geom_cache.num_pts)
        dev = self.feature_raw_logits.device
        has_rot = cfg.rotation_dim > 0 and raw_rotation is not None
        hier_feat = bool(self.enable_feature_context)
        local_rot = bool(self.enable_local_rot_frame) and has_rot
        if hier_feat and raw_feature is None:
            raise ValueError("raw_feature must be provided when enable_feature_context=True.")

        if n == 0:
            if mode == "train":
                self._last_train_q_loc = None
            f_mean, f_std, raw_q_f, f_step = self.predict_feature_global(0)
            empty3 = torch.empty((0, 3), dtype=torch.float32, device=dev)
            empty1 = torch.empty((0, 1), dtype=torch.float32, device=dev)
            empty_c = torch.empty((0, cfg.feat_dim), dtype=torch.float32, device=dev)
            empty_sym = None if mode == "train" else torch.empty((0, 3), dtype=torch.int32, device=dev)
            empty_fsym = None if mode == "train" else torch.empty((0, cfg.feat_dim), dtype=torch.int32, device=dev)
            empty_rq = empty3 if local_rot else empty1
            ep = EntropyParameters(
                feature_mean=f_mean,
                feature_std=f_std,
                scaling_mean=empty3,
                scaling_std=empty3,
                feature_quant_adjustment=raw_q_f,
                scaling_quant_adjustment=empty1,
                feature_step=f_step,
                scaling_step=empty1,
                rotation_mean=(empty3 if has_rot else None),
                rotation_std=(empty3 if has_rot else None),
                rotation_quant_adjustment=(empty_rq if has_rot else None),
                rotation_step=(empty_rq if has_rot else None),
                mode=mode,
                scale_domain=cfg.scale_domain,
                std_parameterization="standard_deviation",
                scale_step_mode=cfg.scale_step_mode,
                gmm_components=int(cfg.gmm_components),
            )
            return (
                ep,
                empty3,
                empty_sym,
                (empty3 if has_rot else None),
                (empty_sym if has_rot else None),
                (empty_c if raw_feature is not None else None),
                (empty_fsym if raw_feature is not None else None),
                (empty3 if has_rot else None),
            )

        def _quant(raw: torch.Tensor, step: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            if mode == "train":
                return training_quantization(raw, step, generator=generator), None
            return hard_quantization(
                raw=raw,
                step=step,
                max_abs_symbol=max_abs_symbol,
                check_bounds=check_symbol_bounds,
            )

        # Zero-math-drift compiled fast path for full GMKC training on CUDA (eval/encode/decode NEVER use this).
        if (
            mode == "train"
            and chunk_size is None
            and not return_stats
            and self.cross_attn_mode == "maha_kernel"
            and hier_feat
            and local_rot
            and has_rot
            and raw_rotation is not None
            and raw_feature is not None
            and int(geom_cache.l0_idx.numel()) > 0
            and int(geom_cache.l1_idx.numel()) > 0
            and int(geom_cache.l2_idx.numel()) > 0
            and should_use_compiled_gmkc(n, raw_scaling.is_cuda)
        ):
            kernels = get_compiled_gmkc_kernels()
            if kernels is not None:
                return self._forward_causal_train_compiled(
                    geom_cache=geom_cache,
                    raw_scaling=raw_scaling,
                    raw_rotation=raw_rotation,
                    raw_feature=raw_feature,
                    generator=generator,
                    kernels=kernels,
                    step_recon_scale=float(step_recon_scale),
                )

        eff_step_recon_scale = float(step_recon_scale) if mode == "train" else 1.0

        def _scale_local_rot_render(raw_dr: torch.Tensor, q_dr: torch.Tensor) -> torch.Tensor:
            if eff_step_recon_scale == 1.0:
                return q_dr
            noise_dr = q_dr - raw_dr
            return q_dr + (eff_step_recon_scale - 1.0) * (noise_dr - noise_dr.detach())

        h_pos = self.encode_all_positions(geom_cache=geom_cache, chunk_size=chunk_size, mode=mode)

        # Level 0 (L0-A: feature uses global 1-GMM logits; local_rot uses PCA frame + causal decoded q_s0)
        s_m0, s_s0, rqs0, s_st0, r_m0, r_s0, rqr0, r_st0 = self.predict_level_l0(
            geom_cache=geom_cache,
            h_pos=h_pos,
            chunk_size=chunk_size,
            mode=mode,
        )
        q_s0, sym_s0 = _quant(raw_scaling[geom_cache.l0_idx], s_st0)
        q_r0: Optional[torch.Tensor] = None
        q_dr0: Optional[torch.Tensor] = None
        sym_r0: Optional[torch.Tensor] = None
        l0_coh_n_mean = 0.0
        l0_coh_t_mean = 0.0
        if has_rot:
            assert raw_rotation is not None
            if local_rot:
                pca_q_all, pca_cn_all, pca_ct_all = geom_cache.get_pca_local_frames()
                q_loc0 = pca_q_all[geom_cache.l0_idx]
                coh_n0 = pca_cn_all[geom_cache.l0_idx]
                coh_t0 = pca_ct_all[geom_cache.l0_idx]
                r_m0, r_s0, rqr0, r_st0 = self.predict_level_local_rot(
                    level_tag="l0",
                    ctx_feat=h_pos[geom_cache.l0_idx],
                    coh_n=coh_n0,
                    coh_t=coh_t0,
                    decoded_log_s=q_s0,
                    chunk_size=chunk_size,
                    mode=mode,
                )
                raw_dr0 = global_v_rp_to_local_d2_v_rp(raw_rotation[geom_cache.l0_idx], q_loc0)
                q_dr0, sym_r0 = _quant(raw_dr0, r_st0)
                q_r0 = local_v_rp_to_global_d2_v_rp(_scale_local_rot_render(raw_dr0, q_dr0), q_loc0)
                if return_stats and coh_n0.numel() > 0:
                    l0_coh_n_mean = float(coh_n0.mean().item())
                    l0_coh_t_mean = float(coh_t0.mean().item())
            else:
                assert r_st0 is not None
                q_r0, sym_r0 = _quant(raw_rotation[geom_cache.l0_idx], r_st0)
                q_dr0 = q_r0

        f_m0 = f_s0 = rqf0 = f_st0 = q_f0 = sym_f0 = None
        if hier_feat:
            assert raw_feature is not None
            n0 = int(geom_cache.l0_idx.numel())
            f_m0, f_s0, rqf0, f_st0 = self.predict_feature_global(n0, check_finite=(mode != "train"))
            q_f0, sym_f0 = _quant(raw_feature[geom_cache.l0_idx], f_st0)

        # Level 1 (queries L0)
        s_m1, s_s1, rqs1, s_st1, r_m1, r_s1, rqr1, r_st1, f_m1, f_s1, rqf1, f_st1, lrot_aux1, st1 = (
            self.predict_level_cross(
                level_idx=0,
                geom_cache=geom_cache,
                h_pos=h_pos,
                ref_log_s=q_s0,
                ref_v_rp=q_r0,
                ref_feat=q_f0,
                chunk_size=chunk_size,
                mode=mode,
                return_attn_stats=return_stats,
            )
        )
        q_s1, sym_s1 = _quant(raw_scaling[geom_cache.l1_idx], s_st1)
        q_r1: Optional[torch.Tensor] = None
        q_dr1: Optional[torch.Tensor] = None
        sym_r1: Optional[torch.Tensor] = None
        if has_rot:
            assert raw_rotation is not None
            if local_rot:
                assert lrot_aux1 is not None
                c1, q_loc1, coh_n1, coh_t1 = lrot_aux1
                r_m1, r_s1, rqr1, r_st1 = self.predict_level_local_rot(
                    level_tag="l1",
                    ctx_feat=c1,
                    coh_n=coh_n1,
                    coh_t=coh_t1,
                    decoded_log_s=q_s1,
                    chunk_size=chunk_size,
                    mode=mode,
                )
                raw_dr1 = global_v_rp_to_local_d2_v_rp(raw_rotation[geom_cache.l1_idx], q_loc1)
                q_dr1, sym_r1 = _quant(raw_dr1, r_st1)
                q_r1 = local_v_rp_to_global_d2_v_rp(_scale_local_rot_render(raw_dr1, q_dr1), q_loc1)
            else:
                assert r_st1 is not None
                q_r1, sym_r1 = _quant(raw_rotation[geom_cache.l1_idx], r_st1)
                q_dr1 = q_r1
        q_f1 = sym_f1 = None
        if hier_feat:
            assert raw_feature is not None and f_st1 is not None
            q_f1, sym_f1 = _quant(raw_feature[geom_cache.l1_idx], f_st1)

        # Level 2 (queries L0 U L1)
        q_s01 = torch.cat([q_s0, q_s1], dim=0)
        q_r01 = torch.cat([q_r0, q_r1], dim=0) if (has_rot and q_r0 is not None and q_r1 is not None) else None
        q_f01 = torch.cat([q_f0, q_f1], dim=0) if (hier_feat and q_f0 is not None and q_f1 is not None) else None
        s_m2, s_s2, rqs2, s_st2, r_m2, r_s2, rqr2, r_st2, f_m2, f_s2, rqf2, f_st2, lrot_aux2, st2 = (
            self.predict_level_cross(
                level_idx=1,
                geom_cache=geom_cache,
                h_pos=h_pos,
                ref_log_s=q_s01,
                ref_v_rp=q_r01,
                ref_feat=q_f01,
                chunk_size=chunk_size,
                mode=mode,
                return_attn_stats=return_stats,
            )
        )
        q_s2, sym_s2 = _quant(raw_scaling[geom_cache.l2_idx], s_st2)
        q_r2: Optional[torch.Tensor] = None
        q_dr2: Optional[torch.Tensor] = None
        sym_r2: Optional[torch.Tensor] = None
        if has_rot:
            assert raw_rotation is not None
            if local_rot:
                assert lrot_aux2 is not None
                c2, q_loc2, coh_n2, coh_t2 = lrot_aux2
                r_m2, r_s2, rqr2, r_st2 = self.predict_level_local_rot(
                    level_tag="l2",
                    ctx_feat=c2,
                    coh_n=coh_n2,
                    coh_t=coh_t2,
                    decoded_log_s=q_s2,
                    chunk_size=chunk_size,
                    mode=mode,
                )
                raw_dr2 = global_v_rp_to_local_d2_v_rp(raw_rotation[geom_cache.l2_idx], q_loc2)
                q_dr2, sym_r2 = _quant(raw_dr2, r_st2)
                q_r2 = local_v_rp_to_global_d2_v_rp(_scale_local_rot_render(raw_dr2, q_dr2), q_loc2)
            else:
                assert r_st2 is not None
                q_r2, sym_r2 = _quant(raw_rotation[geom_cache.l2_idx], r_st2)
                q_dr2 = q_r2
        q_f2 = sym_f2 = None
        if hier_feat:
            assert raw_feature is not None and f_st2 is not None
            q_f2, sym_f2 = _quant(raw_feature[geom_cache.l2_idx], f_st2)

        # Differentiable scatter back to canonical 0..N-1 order via cached inverse permutation (zero RadixSort)
        perm, inv_perm = geom_cache.get_perm_cache(include_pca=False)[:2]

        def _assemble(t0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
            cat_t = torch.cat([t0, t1, t2], dim=0)
            if cat_t.requires_grad:
                return bijective_permute(cat_t, inv_perm, perm)
            return torch.index_select(cat_t, 0, inv_perm)

        s_mean = _assemble(s_m0, s_m1, s_m2)
        s_std = _assemble(s_s0, s_s1, s_s2)
        raw_q_s = _assemble(rqs0, rqs1, rqs2)
        s_step = _assemble(s_st0, s_st1, s_st2)
        q_scaling = _assemble(q_s0, q_s1, q_s2)
        sym_scaling = (
            _assemble(sym_s0, sym_s1, sym_s2)
            if (sym_s0 is not None and sym_s1 is not None and sym_s2 is not None)
            else None
        )

        r_mean = r_std = raw_q_r = r_step = q_rotation = coded_rotation = sym_rotation = None
        if has_rot:
            assert r_m0 is not None and r_m1 is not None and r_m2 is not None
            assert r_s0 is not None and r_s1 is not None and r_s2 is not None
            assert rqr0 is not None and rqr1 is not None and rqr2 is not None
            assert r_st0 is not None and r_st1 is not None and r_st2 is not None
            assert q_r0 is not None and q_r1 is not None and q_r2 is not None
            assert q_dr0 is not None and q_dr1 is not None and q_dr2 is not None
            r_mean = _assemble(r_m0, r_m1, r_m2)
            r_std = _assemble(r_s0, r_s1, r_s2)
            raw_q_r = _assemble(rqr0, rqr1, rqr2)
            r_step = _assemble(r_st0, r_st1, r_st2)
            q_rotation = _assemble(q_r0, q_r1, q_r2)
            coded_rotation = _assemble(q_dr0, q_dr1, q_dr2) if local_rot else q_rotation
            if sym_r0 is not None and sym_r1 is not None and sym_r2 is not None:
                sym_rotation = _assemble(sym_r0, sym_r1, sym_r2)
            if mode == "train":
                if local_rot:
                    with torch.no_grad():
                        self._last_train_q_loc = torch.index_select(
                            torch.cat((q_loc0.detach(), q_loc1.detach(), q_loc2.detach()), dim=0),
                            0,
                            inv_perm,
                        )
                else:
                    self._last_train_q_loc = None
        elif mode == "train":
            self._last_train_q_loc = None

        q_feature: Optional[torch.Tensor] = None
        sym_feature: Optional[torch.Tensor] = None
        if hier_feat:
            assert f_m0 is not None and f_m1 is not None and f_m2 is not None
            assert f_s0 is not None and f_s1 is not None and f_s2 is not None
            assert rqf0 is not None and rqf1 is not None and rqf2 is not None
            assert f_st0 is not None and f_st1 is not None and f_st2 is not None
            assert q_f0 is not None and q_f1 is not None and q_f2 is not None
            f_mean = _assemble(f_m0, f_m1, f_m2)
            f_std = _assemble(f_s0, f_s1, f_s2)
            raw_q_f = _assemble(rqf0, rqf1, rqf2)
            f_step = _assemble(f_st0, f_st1, f_st2)
            q_feature = _assemble(q_f0, q_f1, q_f2)
            if sym_f0 is not None and sym_f1 is not None and sym_f2 is not None:
                sym_feature = _assemble(sym_f0, sym_f1, sym_f2)
        else:
            f_mean, f_std, raw_q_f, f_step = self.predict_feature_global(n)
            if raw_feature is not None:
                q_feature, sym_feature = _quant(raw_feature, f_step)

        out_stats: Optional[Dict[str, Any]] = None
        if return_stats or mode in ("eval", "encode", "decode"):
            out_stats = {
                "l0_ratio": float(geom_cache.l0_ratio),
                "l1_ratio": float(geom_cache.l1_ratio),
                "l2_ratio": float(geom_cache.l2_ratio),
                "log_d_med": float(geom_cache.log_d_med),
                "voxel_step": float(geom_cache.voxel_step),
                "cross_k": int(self.cross_k),
                "cross_attn_mode": str(self.cross_attn_mode),
                "hier_feature_context": bool(self.enable_feature_context),
                "hier_detach_ref_feat": bool(self.detach_ref_feat),
                "hier_local_rot_frame": bool(self.enable_local_rot_frame),
            }
            if local_rot:
                out_stats["l0_coh_n_mean"] = l0_coh_n_mean
                out_stats["l0_coh_t_mean"] = l0_coh_t_mean
            for k_st, v_st in st1.items():
                out_stats[f"l1_{k_st}"] = float(v_st)
            for k_st, v_st in st2.items():
                out_stats[f"l2_{k_st}"] = float(v_st)

        ep = EntropyParameters(
            feature_mean=f_mean,
            feature_std=f_std,
            scaling_mean=s_mean,
            scaling_std=s_std,
            feature_quant_adjustment=raw_q_f,
            scaling_quant_adjustment=raw_q_s,
            feature_step=f_step,
            scaling_step=s_step,
            rotation_mean=r_mean,
            rotation_std=r_std,
            rotation_quant_adjustment=raw_q_r,
            rotation_step=r_step,
            hash_feature=None,
            raw_logits=None,
            norm_stats=out_stats,
            mode=mode,
            scale_domain=cfg.scale_domain,
            std_parameterization="standard_deviation",
            scale_step_mode=cfg.scale_step_mode,
            gmm_components=int(cfg.gmm_components),
        )
        return ep, q_scaling, sym_scaling, q_rotation, sym_rotation, q_feature, sym_feature, coded_rotation

    def _forward_causal_train_compiled(
        self,
        geom_cache: HierPositionGeometryCache,
        raw_scaling: torch.Tensor,
        raw_rotation: torch.Tensor,
        raw_feature: torch.Tensor,
        generator: Optional[torch.Generator],
        kernels: Dict[str, Any],
        step_recon_scale: float = 1.0,
    ) -> Tuple[
        EntropyParameters,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Zero-math-drift compiled fast path for GMKC training (100% canonical outputs, zero mid-forward syncs)."""
        cfg = self.config
        c = int(cfg.feat_dim)
        smin = float(cfg.sigma_min)
        qmin = float(cfg.q_min)
        qbs = float(cfg.q_base_scaling)
        qbr = float(cfg.q_base_rotation)
        qbf = float(cfg.q_base_feature)
        n0 = int(geom_cache.l0_idx.numel())
        n1 = int(geom_cache.l1_idx.numel())
        n01 = n0 + n1

        (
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
        ) = geom_cache.get_perm_cache(include_pca=True)
        e1 = geom_cache.l1_to_l0
        e2 = geom_cache.l2_to_l01

        k_d2 = kernels["d2_lqg"]
        k_pre = kernels["precomp_ref"]
        k_nbr = kernels["nbr_frame"]
        k_d4 = kernels["maha_d4"]
        k_agg = kernels["maha_agg"]
        k_aniso = kernels["aniso"]
        k_ps = kernels["param_s"]
        k_pr = kernels["param_r"]
        k_pf = kernels["param_f"]

        with torch.cuda.amp.autocast(enabled=False):
            step_scale_t = torch.tensor(
                float(step_recon_scale),
                dtype=raw_rotation.dtype,
                device=raw_rotation.device,
            )
            if generator is not None:
                u_s = torch.rand(raw_scaling.shape, dtype=raw_scaling.dtype, device=raw_scaling.device, generator=generator) - 0.5
                u_r = torch.rand(raw_rotation.shape, dtype=raw_rotation.dtype, device=raw_rotation.device, generator=generator) - 0.5
                u_f = torch.rand(raw_feature.shape, dtype=raw_feature.dtype, device=raw_feature.device, generator=generator) - 0.5
            else:
                u_s = torch.rand_like(raw_scaling) - 0.5
                u_r = torch.rand_like(raw_rotation) - 0.5
                u_f = torch.rand_like(raw_feature) - 0.5

            rs_p = bijective_permute(raw_scaling, perm, inv_perm)
            rr_p = bijective_permute(raw_rotation, perm, inv_perm)
            rf_p = bijective_permute(raw_feature, perm, inv_perm)

            h_pos_p = self.pos_encoder(pos_feats_p)
            h0, h1, h2 = h_pos_p[:n0], h_pos_p[n0:n01], h_pos_p[n01:]
            be0, be1, be2 = bar_ell_p[:n0], bar_ell_p[n0:n01], bar_ell_p[n01:]

            # --- Level 0 ---
            assert self.rot_head_l0 is not None
            s_m0, s_s0, rqs0, s_st0, q_s0 = k_ps(self.mlp_0(h0), be0, rs_p[:n0], u_s[:n0], smin, qbs, qmin)
            r_m0, r_s0, rqr0, r_st0 = k_pr(
                self.rot_head_l0(torch.cat((h0, pca_cn0, pca_ct0, k_aniso(q_s0.detach())), dim=-1)),
                smin,
                qbr,
                qmin,
            )
            q_dr0, q_r0 = k_d2(rr_p[:n0], pca_q0, r_st0, u_r[:n0], step_scale_t)

            logits_1 = self.feature_raw_logits.float().unsqueeze(0)
            base_std = logits_1[:, c : 2 * c]
            base_q = logits_1[:, 2 * c : 2 * c + 1]
            f_m0 = logits_1[:, :c].expand(n0, -1)
            f_s0 = (F.softplus(base_std) + smin).expand(n0, -1)
            rqf0 = base_q.expand(n0, -1)
            f_st0 = _parameterize_quant_step(base_q, qbf, qmin).expand(n0, -1)
            q_f0 = rf_p[:n0] + u_f[:n0] * f_st0

            # --- Level 1 (queries L0) ---
            blk0 = self.cross_blocks[0]
            assert isinstance(blk0, SmolMahalanobisKernelBlock)
            assert blk0.w_tau_g is not None and blk0.w_tau_f is not None
            assert blk0.feat_norm is not None and blk0.feat_fc1 is not None and blk0.feat_fc2 is not None
            assert blk0.rot_head is not None
            with torch.no_grad():
                rot0_r, sc20_r, mls0_r, emin0, emax0 = k_pre(q_s0.detach(), q_r0.detach())
                d4_1 = k_d4(
                    xyz_p[n0:n01], be1, e1.nbr_ref_local_idx, e1.log_one_plus_d_ratio, e1.d_qry_maha,
                    xyz_p[:n0], rot0_r, sc20_r, mls0_r,
                )
            ref_f0_src = q_f0.detach() if blk0.detach_ref_feat else q_f0
            al1, sr1, srel1, sdisp1, deff1, fr1, vdisp1 = k_agg(
                F.softplus(blk0.w_tau_g(h1)),
                F.softplus(blk0.w_tau_f(h1)),
                d4_1,
                be1,
                e1.nbr_ref_local_idx,
                q_s0,
                ref_f0_src,
                q_f0.detach(),
            )
            o1 = blk0.s_fc2(F.relu(blk0.s_fc1(blk0.s_norm(torch.cat((h1, srel1, sdisp1, deff1), dim=-1)))))
            fo1 = blk0.feat_fc2(F.relu(blk0.feat_fc1(blk0.feat_norm(torch.cat((h1, fr1, vdisp1), dim=-1)))))
            with torch.no_grad():
                ql1, cn1, ct1 = k_nbr(emin0, emax0, e1.nbr_ref_local_idx, al1.detach(), pca_q1)
            s_m1, s_s1, rqs1, s_st1, q_s1 = k_ps(o1, sr1, rs_p[n0:n01], u_s[n0:n01], smin, qbs, qmin)
            r_m1, r_s1, rqr1, r_st1 = k_pr(
                blk0.rot_head(torch.cat((h1, cn1, ct1, k_aniso(q_s1.detach())), dim=-1)),
                smin,
                qbr,
                qmin,
            )
            q_dr1, q_r1 = k_d2(rr_p[n0:n01], ql1, r_st1, u_r[n0:n01], step_scale_t)
            f_m1, f_s1, rqf1, f_st1, q_f1 = k_pf(fo1, fr1, base_std, base_q, rf_p[n0:n01], u_f[n0:n01], smin, qbf, qmin, c)

            # --- Level 2 (queries L0 U L1) ---
            q_s01 = torch.cat((q_s0, q_s1), dim=0)
            q_r01 = torch.cat((q_r0, q_r1), dim=0)
            q_f01 = torch.cat((q_f0, q_f1), dim=0)
            blk1 = self.cross_blocks[1]
            assert isinstance(blk1, SmolMahalanobisKernelBlock)
            assert blk1.w_tau_g is not None and blk1.w_tau_f is not None
            assert blk1.feat_norm is not None and blk1.feat_fc1 is not None and blk1.feat_fc2 is not None
            assert blk1.rot_head is not None
            with torch.no_grad():
                rot01_r, sc201_r, mls01_r, emin01, emax01 = k_pre(q_s01.detach(), q_r01.detach())
                d4_2 = k_d4(
                    xyz_p[n01:], be2, e2.nbr_ref_local_idx, e2.log_one_plus_d_ratio, e2.d_qry_maha,
                    xyz_p[:n01], rot01_r, sc201_r, mls01_r,
                )
            ref_f01_src = q_f01.detach() if blk1.detach_ref_feat else q_f01
            al2, sr2, srel2, sdisp2, deff2, fr2, vdisp2 = k_agg(
                F.softplus(blk1.w_tau_g(h2)),
                F.softplus(blk1.w_tau_f(h2)),
                d4_2,
                be2,
                e2.nbr_ref_local_idx,
                q_s01,
                ref_f01_src,
                q_f01.detach(),
            )
            o2 = blk1.s_fc2(F.relu(blk1.s_fc1(blk1.s_norm(torch.cat((h2, srel2, sdisp2, deff2), dim=-1)))))
            fo2 = blk1.feat_fc2(F.relu(blk1.feat_fc1(blk1.feat_norm(torch.cat((h2, fr2, vdisp2), dim=-1)))))
            with torch.no_grad():
                ql2, cn2, ct2 = k_nbr(emin01, emax01, e2.nbr_ref_local_idx, al2.detach(), pca_q2)
            s_m2, s_s2, rqs2, s_st2, q_s2 = k_ps(o2, sr2, rs_p[n01:], u_s[n01:], smin, qbs, qmin)
            r_m2, r_s2, rqr2, r_st2 = k_pr(
                blk1.rot_head(torch.cat((h2, cn2, ct2, k_aniso(q_s2.detach())), dim=-1)),
                smin,
                qbr,
                qmin,
            )
            q_dr2, q_r2 = k_d2(rr_p[n01:], ql2, r_st2, u_r[n01:], step_scale_t)
            f_m2, f_s2, rqf2, f_st2, q_f2 = k_pf(fo2, fr2, base_std, base_q, rf_p[n01:], u_f[n01:], smin, qbf, qmin, c)

            # Single packed bijective inverse-permutation back to canonical 0..N-1 order
            packed_p = torch.cat(
                (
                    torch.cat((s_m0, s_m1, s_m2), dim=0),
                    torch.cat((s_s0, s_s1, s_s2), dim=0),
                    torch.cat((rqs0, rqs1, rqs2), dim=0),
                    torch.cat((s_st0, s_st1, s_st2), dim=0),
                    torch.cat((q_s01, q_s2), dim=0),
                    torch.cat((r_m0, r_m1, r_m2), dim=0),
                    torch.cat((r_s0, r_s1, r_s2), dim=0),
                    torch.cat((rqr0, rqr1, rqr2), dim=0),
                    torch.cat((r_st0, r_st1, r_st2), dim=0),
                    torch.cat((q_r01, q_r2), dim=0),
                    torch.cat((q_dr0, q_dr1, q_dr2), dim=0),
                    torch.cat((f_m0, f_m1, f_m2), dim=0),
                    torch.cat((f_s0, f_s1, f_s2), dim=0),
                    torch.cat((rqf0, rqf1, rqf2), dim=0),
                    torch.cat((f_st0, f_st1, f_st2), dim=0),
                    torch.cat((q_f01, q_f2), dim=0),
                ),
                dim=-1,
            )
            packed = bijective_permute(packed_p, inv_perm, perm)
            with torch.no_grad():
                self._last_train_q_loc = torch.index_select(
                    torch.cat((pca_q0, ql1, ql2), dim=0).detach(),
                    0,
                    inv_perm,
                )
            (
                s_mean, s_std, raw_q_s, s_step, q_scaling,
                r_mean, r_std, raw_q_r, r_step, q_rotation, coded_rotation,
                f_mean, f_std, raw_q_f, f_step, q_feature,
            ) = torch.split(
                packed,
                [3, 3, 1, 1, 3, 3, 3, 3, 3, 3, 3, c, c, 1, 1, c],
                dim=-1,
            )

        ep = EntropyParameters(
            feature_mean=f_mean,
            feature_std=f_std,
            scaling_mean=s_mean,
            scaling_std=s_std,
            feature_quant_adjustment=raw_q_f,
            scaling_quant_adjustment=raw_q_s,
            feature_step=f_step,
            scaling_step=s_step,
            rotation_mean=r_mean,
            rotation_std=r_std,
            rotation_quant_adjustment=raw_q_r,
            rotation_step=r_step,
            hash_feature=None,
            raw_logits=None,
            norm_stats=None,
            mode="train",
            scale_domain=cfg.scale_domain,
            std_parameterization="standard_deviation",
            scale_step_mode=cfg.scale_step_mode,
            gmm_components=int(cfg.gmm_components),
        )
        return ep, q_scaling, None, q_rotation, None, q_feature, None, coded_rotation


class SmolEntropyContextModel(nn.Module):
    """Hash-free entropy parameter model (Global 1-GMM, Local Position, or 3-Level Hier Q-K-V)."""

    def __init__(
        self,
        config: Optional[SmolEntropyContextConfig] = None,
        hash_bound: Optional[Any] = None,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        _ = hash_bound
        self.config = config if config is not None else SmolEntropyContextConfig()
        target_dev = torch.device(device)
        self.hash_grid: Optional[nn.Module] = None
        self._geom_cache: Optional[Union[PositionGeometryCache, HierPositionGeometryCache]] = None
        if self.config.context_mode == "hier_qkv_geom":
            self.mlp_h: nn.Module = SmolHierQKVGeomEntropyParams(
                config=self.config.mlp_config,
                pos_hidden_dim=self.config.pos_hidden_dim,
                knn_k=self.config.knn_k,
                cross_k=self.config.cross_k,
                morton_window=self.config.morton_window,
                cross_attn_mode=self.config.cross_attn_mode,
                enable_feature_context=self.config.hier_feature_context,
                detach_ref_feat=self.config.hier_detach_ref_feat,
                enable_local_rot_frame=self.config.hier_local_rot_frame,
            ).to(target_dev)
        elif self.config.context_mode == "local_pos_geom":
            self.mlp_h = SmolLocalPosGeomEntropyParams(
                config=self.config.mlp_config,
                pos_hidden_dim=self.config.pos_hidden_dim,
                knn_k=self.config.knn_k,
                morton_window=self.config.morton_window,
            ).to(target_dev)
        else:
            self.mlp_h = SmolGlobalEntropyParams(config=self.config.mlp_config).to(target_dev)

    @property
    def context_mode(self) -> str:
        return str(self.config.context_mode)

    @property
    def uses_geom_cache(self) -> bool:
        return self.config.context_mode in ("local_pos_geom", "hier_qkv_geom")

    @property
    def is_hierarchical_causal(self) -> bool:
        return self.config.context_mode == "hier_qkv_geom"

    @property
    def has_hierarchical_feature(self) -> bool:
        return self.is_hierarchical_causal and bool(self.config.hier_feature_context)

    @property
    def has_hierarchical_local_rot(self) -> bool:
        return (
            self.is_hierarchical_causal
            and bool(self.config.hier_local_rot_frame)
            and int(self.config.mlp_config.rotation_dim) > 0
        )

    @property
    def uses_hash_grid(self) -> bool:
        return False

    @property
    def has_hash_bound(self) -> bool:
        return False

    @property
    def geom_cache(self) -> Optional[Union[PositionGeometryCache, HierPositionGeometryCache]]:
        return self._geom_cache

    def clear_geometry_cache(self) -> None:
        self._geom_cache = None
        if hasattr(self.mlp_h, "_last_train_q_loc"):
            self.mlp_h._last_train_q_loc = None

    @torch.no_grad()
    def refresh_geometry_cache(
        self,
        xyz: torch.Tensor,
        aabb: Optional[SmolAABB] = None,
        morton_codes: Optional[torch.Tensor] = None,
        depth: int = DEFAULT_OCTREE_DEPTH,
        freeze: bool = False,
        step: int = -1,
    ) -> Optional[Union[PositionGeometryCache, HierPositionGeometryCache]]:
        """Build and cache deterministic local/hierarchical geometry features and octree partition."""
        if self.config.context_mode == "hier_qkv_geom":
            cache = build_hier_position_geometry_cache(
                xyz=xyz,
                aabb=aabb,
                morton_codes=morton_codes,
                depth=int(depth),
                k=int(self.config.knn_k),
                cross_k=int(self.config.cross_k),
                window_each=int(self.config.morton_window),
                is_frozen=bool(freeze),
                built_step=int(step),
            )
            self._geom_cache = cache
            return cache
        if self.config.context_mode == "local_pos_geom":
            cache_p1 = build_position_geometry_cache(
                xyz=xyz,
                aabb=aabb,
                morton_codes=morton_codes,
                depth=int(depth),
                k=int(self.config.knn_k),
                window_each=int(self.config.morton_window),
                is_frozen=bool(freeze),
                built_step=int(step),
            )
            self._geom_cache = cache_p1
            return cache_p1
        return None

    def init_hash_bound_from_xyz(
        self,
        xyz_or_aabb: Union[torch.Tensor, SmolAABB],
        padding_ratio: Optional[float] = None,
        degenerate_eps: Optional[float] = None,
    ) -> None:
        _ = (xyz_or_aabb, padding_ratio, degenerate_eps)
        return None

    def parameter_summary(self) -> Dict[str, Any]:
        mlp_sum = self.mlp_h.parameter_summary()
        return {
            "context_mode": str(self.config.context_mode),
            "hash_grid": {
                "total_params": 0,
                "latent_float32_bytes": 0,
                "packed_1bit_bytes": 0,
            },
            "mlp_h": mlp_sum,
            "total_params": int(mlp_sum["total_params"]),
            "total_float32_bytes": int(mlp_sum["float32_bytes"]),
        }

    def resolve_hier_geometry_cache(
        self,
        xyz: torch.Tensor,
        mode: str = "train",
        aabb: Optional[SmolAABB] = None,
        morton_codes: Optional[torch.Tensor] = None,
        geom_cache: Optional[HierPositionGeometryCache] = None,
    ) -> HierPositionGeometryCache:
        """Resolve or build deterministic 3-level HierPositionGeometryCache."""
        if self.config.context_mode != "hier_qkv_geom":
            raise RuntimeError(
                f"resolve_hier_geometry_cache requires context_mode='hier_qkv_geom', got {self.config.context_mode!r}."
            )
        num_pts = int(xyz.shape[0]) if xyz.ndim >= 1 else 0
        if geom_cache is not None:
            return geom_cache
        if mode in ("encode", "decode"):
            return build_hier_position_geometry_cache(
                xyz=xyz.detach(),
                aabb=aabb,
                morton_codes=morton_codes,
                depth=DEFAULT_OCTREE_DEPTH,
                k=int(self.config.knn_k),
                cross_k=int(self.config.cross_k),
                window_each=int(self.config.morton_window),
                is_frozen=True,
            )
        if (
            isinstance(self._geom_cache, HierPositionGeometryCache)
            and self._geom_cache.num_pts == num_pts
            and self._geom_cache.pos_feats.device == xyz.device
        ):
            return self._geom_cache
        refreshed = self.refresh_geometry_cache(
            xyz=xyz.detach(),
            aabb=aabb,
            morton_codes=morton_codes,
            depth=DEFAULT_OCTREE_DEPTH,
            freeze=(morton_codes is not None),
        )
        assert isinstance(refreshed, HierPositionGeometryCache)
        return refreshed

    def predict_hier_causal(
        self,
        xyz: torch.Tensor,
        raw_scaling: torch.Tensor,
        raw_rotation: Optional[torch.Tensor],
        raw_feature: Optional[torch.Tensor] = None,
        mode: str = "train",
        generator: Optional[torch.Generator] = None,
        chunk_size: Optional[int] = None,
        max_abs_symbol: int = (1 << 23) - 1,
        check_symbol_bounds: bool = True,
        return_stats: bool = False,
        aabb: Optional[SmolAABB] = None,
        morton_codes: Optional[torch.Tensor] = None,
        geom_cache: Optional[HierPositionGeometryCache] = None,
        step_recon_scale: float = 1.0,
    ) -> Tuple[
        EntropyParameters,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Causal 3-level L0->L1->L2 prediction + quantization for train/eval_hard."""
        assert isinstance(self.mlp_h, SmolHierQKVGeomEntropyParams)
        active_cache = self.resolve_hier_geometry_cache(
            xyz=xyz,
            mode=mode,
            aabb=aabb,
            morton_codes=morton_codes,
            geom_cache=geom_cache,
        )
        return self.mlp_h.forward_causal(
            geom_cache=active_cache,
            raw_scaling=raw_scaling,
            raw_rotation=raw_rotation,
            raw_feature=raw_feature,
            mode=mode,
            generator=generator,
            chunk_size=chunk_size,
            max_abs_symbol=max_abs_symbol,
            check_symbol_bounds=check_symbol_bounds,
            return_stats=return_stats,
            step_recon_scale=float(step_recon_scale),
        )

    def predict_entropy_parameters(
        self,
        xyz: torch.Tensor,
        hash_bound: Optional[Any] = None,
        coords_normalized: bool = False,
        detach_coords: bool = True,
        chunk_size: Optional[int] = None,
        mode: str = "train",
        return_hash_feature: bool = False,
        return_raw_logits: bool = False,
        return_stats: bool = False,
        aabb: Optional[SmolAABB] = None,
        morton_codes: Optional[torch.Tensor] = None,
        geom_cache: Optional[PositionGeometryCache] = None,
    ) -> EntropyParameters:
        """Unified probability and step predictor shared by train, encode, and decode."""
        _ = (hash_bound, coords_normalized, detach_coords)
        if mode not in _VALID_PREDICT_MODES:
            raise ValueError(
                f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_PREDICT_MODES)}."
            )
        if chunk_size is not None:
            _validate_positive_int("chunk_size", chunk_size, min_val=1)
        if not isinstance(xyz, torch.Tensor):
            raise TypeError(f"xyz must be a torch.Tensor, got {type(xyz).__name__}.")
        if self.config.context_mode == "hier_qkv_geom":
            raise RuntimeError(
                "context_mode='hier_qkv_geom' is causally layered; call predict_hier_causal() "
                "(train/eval) or encode/decode_hier_geom_streams() (codec)."
            )
        num_pts = int(xyz.shape[0]) if xyz.ndim >= 1 else 0
        if self.config.context_mode == "local_pos_geom":
            assert isinstance(self.mlp_h, SmolLocalPosGeomEntropyParams)
            if geom_cache is not None:
                active_cache = geom_cache
            elif mode in ("encode", "decode"):
                # Always build fresh deterministic cache directly from codec coordinates
                active_cache = build_position_geometry_cache(
                    xyz=xyz.detach(),
                    aabb=aabb,
                    morton_codes=morton_codes,
                    depth=DEFAULT_OCTREE_DEPTH,
                    k=int(self.config.knn_k),
                    window_each=int(self.config.morton_window),
                    is_frozen=True,
                )
            else:
                if (
                    self._geom_cache is not None
                    and self._geom_cache.num_pts == num_pts
                    and self._geom_cache.pos_feats.device == xyz.device
                ):
                    active_cache = self._geom_cache
                else:
                    active_cache = self.refresh_geometry_cache(
                        xyz=xyz.detach(),
                        aabb=aabb,
                        morton_codes=morton_codes,
                        depth=DEFAULT_OCTREE_DEPTH,
                        freeze=(morton_codes is not None),
                    )
                    assert active_cache is not None
            return self.mlp_h(
                geom_cache=active_cache,
                norm_stats=None,
                mode=mode,
                chunk_size=chunk_size,
                return_hash_feature=return_hash_feature,
                return_raw_logits=return_raw_logits,
                return_stats=return_stats,
            )
        return self.mlp_h(
            num_pts=num_pts,
            norm_stats=None,
            mode=mode,
            return_hash_feature=return_hash_feature,
            return_raw_logits=return_raw_logits,
        )

    def forward(
        self,
        xyz: torch.Tensor,
        **kwargs: Any,
    ) -> EntropyParameters:
        return self.predict_entropy_parameters(xyz, **kwargs)

    def build_optimizer_param_groups_and_lr_configs(
        self,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """Build optimizer group ('mlp_h',) and local-clock LR config."""
        cfg = self.config
        param_groups: List[Dict[str, Any]] = [
            {
                "params": list(self.mlp_h.parameters()),
                "lr": float(cfg.mlp_h_lr_init),
                "name": "mlp_h",
            }
        ]
        lr_configs: Dict[str, Dict[str, Any]] = {
            "mlp_h": {
                "lr_init": float(cfg.mlp_h_lr_init),
                "lr_final": float(cfg.mlp_h_lr_final),
                "max_steps": int(cfg.lr_horizon),
                "clock": "local",
                "start_step": int(cfg.lr_start_step),
            }
        }
        return param_groups, lr_configs

    def capture_state(self) -> Dict[str, Any]:
        return {
            "format_name": ENTROPY_CTX_FORMAT_NAME,
            "format_version": ENTROPY_CTX_FORMAT_VERSION,
            "config": self.config.to_dict(),
            "hash_bound": None,
            "hash_grid_state_dict": None,
            "mlp_h_state_dict": {
                k: v.detach().cpu().clone() for k, v in self.mlp_h.state_dict().items()
            },
        }

    def restore_state(self, payload: Dict[str, Any]) -> None:
        if not isinstance(payload, dict) or payload.get("format_name") != ENTROPY_CTX_FORMAT_NAME:
            raise ValueError(
                f"Invalid entropy context payload format_name={payload.get('format_name')!r}; "
                f"expected {ENTROPY_CTX_FORMAT_NAME!r}."
            )
        ver = payload.get("format_version")
        if ver != ENTROPY_CTX_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported entropy context format_version={ver!r}; "
                f"expected {ENTROPY_CTX_FORMAT_VERSION}."
            )
        loaded_cfg = SmolEntropyContextConfig.from_dict(payload["config"])
        if loaded_cfg != self.config:
            raise ValueError(
                f"Entropy context config mismatch: checkpoint={loaded_cfg} != model={self.config}."
            )
        target_dev = next(self.mlp_h.parameters()).device
        self.mlp_h.load_state_dict(payload["mlp_h_state_dict"], strict=True)
        self.to(target_dev)

    def save_weights(self, path: str) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(self.capture_state(), path)

    @classmethod
    def load_weights(
        cls,
        path: str,
        device: Union[str, torch.device] = "cuda",
    ) -> "SmolEntropyContextModel":
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict) or payload.get("format_name") != ENTROPY_CTX_FORMAT_NAME:
            raise ValueError(f"Rejected invalid entropy context file at {path}.")
        cfg = SmolEntropyContextConfig.from_dict(payload["config"])
        model = cls(config=cfg, device=device)
        model.restore_state(payload)
        return model
