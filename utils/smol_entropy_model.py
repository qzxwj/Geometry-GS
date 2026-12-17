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
    DEFAULT_GEOM_CHUNK_SIZE,
    DEFAULT_KNN_K,
    DEFAULT_MORTON_WINDOW,
    DEFAULT_OCTREE_DEPTH,
    DEFAULT_POS_FEAT_DIM,
    DEFAULT_POS_HIDDEN_DIM,
    PositionGeometryCache,
    SmolLocalGeomPredictorMLP0,
    SmolLocalPositionEncoder,
    build_position_geometry_cache,
)


SUPPORTED_ENTROPY_CONTEXT_MODES: Tuple[str, ...] = ("global_gmm", "local_pos_geom")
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


class SmolEntropyContextModel(nn.Module):
    """Hash-free entropy parameter model (Global 1-GMM or Local Position Geometric Context)."""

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
        self._geom_cache: Optional[PositionGeometryCache] = None
        if self.config.context_mode == "local_pos_geom":
            self.mlp_h: nn.Module = SmolLocalPosGeomEntropyParams(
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
    def uses_hash_grid(self) -> bool:
        return False

    @property
    def has_hash_bound(self) -> bool:
        return False

    @property
    def geom_cache(self) -> Optional[PositionGeometryCache]:
        return self._geom_cache

    def clear_geometry_cache(self) -> None:
        self._geom_cache = None

    @torch.no_grad()
    def refresh_geometry_cache(
        self,
        xyz: torch.Tensor,
        aabb: Optional[SmolAABB] = None,
        morton_codes: Optional[torch.Tensor] = None,
        depth: int = DEFAULT_OCTREE_DEPTH,
        freeze: bool = False,
        step: int = -1,
    ) -> Optional[PositionGeometryCache]:
        """Build and cache deterministic All->All 8-NN edge features and L0/L1 partition."""
        if self.config.context_mode != "local_pos_geom":
            return None
        cache = build_position_geometry_cache(
            xyz=xyz,
            aabb=aabb,
            morton_codes=morton_codes,
            depth=int(depth),
            k=int(self.config.knn_k),
            window_each=int(self.config.morton_window),
            is_frozen=bool(freeze),
            built_step=int(step),
        )
        self._geom_cache = cache
        return cache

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
