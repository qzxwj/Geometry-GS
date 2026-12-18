"""Geometry-GS Hierarchical GMKC Entropy Context Model (`hier_qkv_geom`).

Implements the hash-free 3-level causal Bidirectional Gaussian Mahalanobis Kernel Context
(GMKC) probability distribution and adaptive quantization step prediction model:
  - Positive Standard Deviation: sigma = softplus(raw_sigma) + sigma_min (sigma_min=1e-6)
  - Positive Per-Gaussian Step: Q = Q_min + (Q_base - Q_min) * (1 + tanh(raw_Q))
  - 3-level causal L0 -> L1 -> L2 prediction via SmolEntropyContextModel.predict_hier_causal(...)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    SmolLocalGeomPredictorMLP0,
    SmolLocalPositionEncoder,
    SmolLocalRotPredictor,
    SmolMahalanobisKernelBlock,
    bijective_permute,
    build_hier_position_geometry_cache,
    compute_nbr_local_frames,
    compute_scale_anisotropy_features,
    get_compiled_gmkc_kernels,
    global_v_rp_to_local_d2_v_rp,
    local_v_rp_to_global_d2_v_rp,
    precompute_ref_ellipsoid_metric,
    should_use_compiled_gmkc,
)


SUPPORTED_ENTROPY_CONTEXT_MODES: Tuple[str, ...] = ("hier_qkv_geom",)
DEFAULT_ENTROPY_CONTEXT_MODE: str = "hier_qkv_geom"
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
SUPPORTED_GMM_COMPONENTS: Tuple[int, ...] = (1,)
DEFAULT_GMM_COMPONENTS: int = 1

DEFAULT_MLP_H_LR_INIT: float = 0.005
DEFAULT_MLP_H_LR_FINAL: float = 1e-5
DEFAULT_LR_START_STEP: int = 20_000
DEFAULT_LR_HORIZON: int = 30_000

ENTROPY_CTX_FORMAT_NAME: str = "smol_entropy_context_weights"
ENTROPY_CTX_FORMAT_VERSION: int = 1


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
    """Configuration for hash-free 3-level hierarchical GMKC entropy context model (`hier_qkv_geom`)."""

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
            "context_mode": str(self.context_mode),
            "pos_hidden_dim": int(self.pos_hidden_dim),
            "knn_k": int(self.knn_k),
            "morton_window": int(self.morton_window),
            "topology_refresh_interval": int(self.topology_refresh_interval),
            "cross_k": int(self.cross_k),
            "cross_attn_mode": str(self.cross_attn_mode),
        }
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


def _parameterize_quant_step(
    raw_q: torch.Tensor,
    q_base: float,
    q_min: float,
) -> torch.Tensor:
    """Apply bounded positive step adaptation: Q = Q_min + (Q_base - Q_min) * (1 + tanh(raw_Q))."""
    return q_min + (q_base - q_min) * (1.0 + torch.tanh(raw_q))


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
    """Hash-free 3-level hierarchical GMKC entropy context model (`hier_qkv_geom`)."""

    def __init__(
        self,
        config: Optional[SmolEntropyContextConfig] = None,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        self.config = config if config is not None else SmolEntropyContextConfig()
        target_dev = torch.device(device)
        self._geom_cache: Optional[HierPositionGeometryCache] = None
        self.mlp_h: SmolHierQKVGeomEntropyParams = SmolHierQKVGeomEntropyParams(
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

    @property
    def context_mode(self) -> str:
        return str(self.config.context_mode)

    @property
    def uses_geom_cache(self) -> bool:
        return True

    @property
    def is_hierarchical_causal(self) -> bool:
        return True

    @property
    def has_hierarchical_feature(self) -> bool:
        return bool(self.config.hier_feature_context)

    @property
    def has_hierarchical_local_rot(self) -> bool:
        return bool(self.config.hier_local_rot_frame) and int(self.config.mlp_config.rotation_dim) > 0

    @property
    def geom_cache(self) -> Optional[HierPositionGeometryCache]:
        return self._geom_cache

    def clear_geometry_cache(self) -> None:
        self._geom_cache = None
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
    ) -> HierPositionGeometryCache:
        """Build and cache deterministic 3-level hierarchical geometry features and octree partition."""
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

    def parameter_summary(self) -> Dict[str, Any]:
        mlp_sum = self.mlp_h.parameter_summary()
        return {
            "context_mode": str(self.config.context_mode),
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
        return self.refresh_geometry_cache(
            xyz=xyz.detach(),
            aabb=aabb,
            morton_codes=morton_codes,
            depth=DEFAULT_OCTREE_DEPTH,
            freeze=(morton_codes is not None),
        )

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
