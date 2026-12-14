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
DEFAULT_FEAT_GEOM_CTX: bool = False
SUPPORTED_FEAT_GEOM_CTX_MODES: Tuple[str, ...] = ("film", "res_mlp", "split_film")
DEFAULT_FEAT_GEOM_CTX_MODE: str = "film"
DEFAULT_FEAT_GEOM_CTX_HIDDEN: int = 32
SUPPORTED_GMM_COMPONENTS: Tuple[int, ...] = (1, 2)
DEFAULT_GMM_COMPONENTS: int = 1
GMM2_TAIL_STD_RAW_BIAS_INIT: float = 1.0
GMM2_CORE_WEIGHT_RAW_BIAS_INIT: float = 0.85
FEAT_GEOM_CTX_SCALE_CLAMP_MIN: float = -12.0
FEAT_GEOM_CTX_SCALE_CLAMP_MAX: float = 6.0
FEAT_GEOM_CTX_SCALE_FACTOR: float = 0.25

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


def compute_self_geometry_context(
    log_scales: torch.Tensor,
    rotation_v_rp: Optional[torch.Tensor] = None,
    scale_param_mode: str = "unordered_log",
) -> torch.Tensor:
    """Compute strictly O24/D2-invariant per-Gaussian self-geometry context [N, 9] (or [N, 3] without rot).

    Features:
      - 3 dims: 0.25 * clamp(sort_desc(log_scales), -12, 6)  (preserves absolute area & anisotropy)
      - 6 dims (when rotation_v_rp is provided): upper-triangular elements of
            tilde_Sigma = R(v_rp) diag(softmax(2 * log_scales)) R(v_rp)^T in [-1, 1]^6
        which is strictly invariant to O24 axis permutations, D2 sign flips, and circular spin.
    """
    if not isinstance(log_scales, torch.Tensor):
        raise TypeError(f"log_scales must be a torch.Tensor, got {type(log_scales).__name__}.")
    if log_scales.ndim != 2 or log_scales.shape[1] != 3:
        raise ValueError(f"log_scales must have shape [N, 3], got {tuple(log_scales.shape)}.")
    n_pts = int(log_scales.shape[0])
    out_dim = 9 if rotation_v_rp is not None else 3
    if rotation_v_rp is not None:
        if not isinstance(rotation_v_rp, torch.Tensor):
            raise TypeError(
                f"rotation_v_rp must be a torch.Tensor, got {type(rotation_v_rp).__name__}."
            )
        if rotation_v_rp.ndim != 2 or tuple(rotation_v_rp.shape) != (n_pts, 3):
            raise ValueError(
                f"rotation_v_rp must have shape ({n_pts}, 3), got {tuple(rotation_v_rp.shape)}."
            )
        if rotation_v_rp.device != log_scales.device:
            raise ValueError(
                f"Device mismatch: log_scales on {log_scales.device}, rotation_v_rp on {rotation_v_rp.device}."
            )
    if n_pts == 0:
        return torch.empty((0, out_dim), dtype=torch.float32, device=log_scales.device)

    with torch.cuda.amp.autocast(enabled=False):
        ls = log_scales.float()
        if str(scale_param_mode) == "canonical_ordered":
            from utils.smol_quantization import canonical_scale_raw_to_log_scales

            ls = canonical_scale_raw_to_log_scales(ls, clamp_deltas_nonneg=True)
        s_clamped = ls.clamp(FEAT_GEOM_CTX_SCALE_CLAMP_MIN, FEAT_GEOM_CTX_SCALE_CLAMP_MAX)
        s_ord = torch.sort(s_clamped, dim=-1, descending=True).values
        s_feat = s_ord * FEAT_GEOM_CTX_SCALE_FACTOR

        if rotation_v_rp is None:
            return s_feat.contiguous()

        from utils.general_utils import build_rotation
        from utils.smol_quantization import v_rp_to_quaternion

        q_unit = v_rp_to_quaternion(rotation_v_rp.float())
        r_mat = build_rotation(q_unit)
        # Note: w_eig uses s_clamped in the SAME axis order as r_mat columns for exact O24 invariance.
        w_eig = torch.softmax(2.0 * s_clamped, dim=-1)
        s_mat = torch.bmm(r_mat * w_eig.unsqueeze(1), r_mat.transpose(1, 2))
        sigma_tilde_6 = torch.stack(
            (
                s_mat[:, 0, 0],
                s_mat[:, 0, 1],
                s_mat[:, 0, 2],
                s_mat[:, 1, 1],
                s_mat[:, 1, 2],
                s_mat[:, 2, 2],
            ),
            dim=-1,
        )
        return torch.cat((s_feat, sigma_tilde_6), dim=-1).contiguous()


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
    feat_geom_ctx: bool = DEFAULT_FEAT_GEOM_CTX
    feat_geom_ctx_mode: str = DEFAULT_FEAT_GEOM_CTX_MODE
    feat_geom_ctx_hidden: int = DEFAULT_FEAT_GEOM_CTX_HIDDEN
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

        fg_ctx = bool(self.feat_geom_ctx)
        fg_mode = str(self.feat_geom_ctx_mode)
        if fg_mode not in SUPPORTED_FEAT_GEOM_CTX_MODES:
            raise ValueError(
                f"Unsupported feat_geom_ctx_mode {self.feat_geom_ctx_mode!r}; "
                f"expected one of {SUPPORTED_FEAT_GEOM_CTX_MODES}."
            )
        fg_hid = _validate_positive_int(
            "feat_geom_ctx_hidden", int(self.feat_geom_ctx_hidden), min_val=1
        )
        fg_mode_resolved = fg_mode if fg_ctx else DEFAULT_FEAT_GEOM_CTX_MODE
        if fg_ctx and fg_mode_resolved == "split_film" and h_dim < 2:
            raise ValueError(
                f"hidden_dim must be >= 2 for feat_geom_ctx_mode='split_film', got {h_dim}."
            )
        object.__setattr__(self, "feat_geom_ctx", fg_ctx)
        object.__setattr__(self, "feat_geom_ctx_mode", fg_mode_resolved)
        object.__setattr__(
            self,
            "feat_geom_ctx_hidden",
            (fg_hid if fg_ctx else DEFAULT_FEAT_GEOM_CTX_HIDDEN),
        )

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
    def feat_geom_ctx_input_dim(self) -> int:
        if not self.feat_geom_ctx:
            return 0
        return 9 if self.rotation_dim > 0 else 3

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
        if self.feat_geom_ctx:
            out["feat_geom_ctx"] = True
            out["feat_geom_ctx_mode"] = str(self.feat_geom_ctx_mode)
            out["feat_geom_ctx_hidden"] = int(self.feat_geom_ctx_hidden)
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
            feat_geom_ctx=bool(data.get("feat_geom_ctx", DEFAULT_FEAT_GEOM_CTX)),
            feat_geom_ctx_mode=str(
                data.get("feat_geom_ctx_mode", DEFAULT_FEAT_GEOM_CTX_MODE)
            ),
            feat_geom_ctx_hidden=int(
                data.get("feat_geom_ctx_hidden", DEFAULT_FEAT_GEOM_CTX_HIDDEN)
            ),
            gmm_components=int(data.get("gmm_components", DEFAULT_GMM_COMPONENTS)),
        )


@dataclass(frozen=True)
class SmolEntropyContextConfig:
    """Combined configuration for Binary Hash Grid, MLP_h, and local LR clocks."""

    hash_config: SmolHashGridConfig = field(default_factory=SmolHashGridConfig)
    mlp_config: SmolProbabilityMLPConfig = field(default_factory=SmolProbabilityMLPConfig)
    hash_lr_init: float = DEFAULT_HASH_LR_INIT
    hash_lr_final: float = DEFAULT_HASH_LR_FINAL
    mlp_h_lr_init: float = DEFAULT_MLP_H_LR_INIT
    mlp_h_lr_final: float = DEFAULT_MLP_H_LR_FINAL
    lr_start_step: int = DEFAULT_LR_START_STEP
    lr_horizon: int = DEFAULT_LR_HORIZON

    def __post_init__(self) -> None:
        if self.mlp_config.input_dim != self.hash_config.output_dim:
            raise ValueError(
                f"MLP_h input_dim ({self.mlp_config.input_dim}) must equal Hash Grid "
                f"output_dim ({self.hash_config.output_dim})."
            )
        _validate_positive_float("hash_lr_init", self.hash_lr_init)
        _validate_positive_float("hash_lr_final", self.hash_lr_final)
        _validate_positive_float("mlp_h_lr_init", self.mlp_h_lr_init)
        _validate_positive_float("mlp_h_lr_final", self.mlp_h_lr_final)
        _validate_positive_int("lr_start_step", self.lr_start_step, min_val=0)
        _validate_positive_int("lr_horizon", self.lr_horizon, min_val=1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hash_config": self.hash_config.to_dict(),
            "mlp_config": self.mlp_config.to_dict(),
            "hash_lr_init": float(self.hash_lr_init),
            "hash_lr_final": float(self.hash_lr_final),
            "mlp_h_lr_init": float(self.mlp_h_lr_init),
            "mlp_h_lr_final": float(self.mlp_h_lr_final),
            "lr_start_step": int(self.lr_start_step),
            "lr_horizon": int(self.lr_horizon),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolEntropyContextConfig":
        return cls(
            hash_config=SmolHashGridConfig.from_dict(data["hash_config"]),
            mlp_config=SmolProbabilityMLPConfig.from_dict(data["mlp_config"]),
            hash_lr_init=float(data.get("hash_lr_init", DEFAULT_HASH_LR_INIT)),
            hash_lr_final=float(data.get("hash_lr_final", DEFAULT_HASH_LR_FINAL)),
            mlp_h_lr_init=float(data.get("mlp_h_lr_init", DEFAULT_MLP_H_LR_INIT)),
            mlp_h_lr_final=float(data.get("mlp_h_lr_final", DEFAULT_MLP_H_LR_FINAL)),
            lr_start_step=int(data.get("lr_start_step", DEFAULT_LR_START_STEP)),
            lr_horizon=int(data.get("lr_horizon", DEFAULT_LR_HORIZON)),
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
    pre_h2: Optional[torch.Tensor] = None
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
    has_pre_h2 = all(c.pre_h2 is not None for c in chunks)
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
        pre_h2=(torch.cat([c.pre_h2 for c in chunks], dim=0) if has_pre_h2 else None),  # type: ignore[arg-type]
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


@torch.no_grad()
def _zero_init_final_linear(seq: Optional[nn.Sequential], name: str) -> None:
    """Zero-init the final nn.Linear of a conditioning head so step 0 == exact identity."""
    if seq is None:
        return
    last = seq[-1]
    if not isinstance(last, nn.Linear):
        raise RuntimeError(f"Expected final module of {name} to be nn.Linear.")
    last.weight.zero_()
    if last.bias is not None:
        last.bias.zero_()


class SmolProbabilityMLP(nn.Module):
    """Smol-GS MLP_h predicting Gaussian / 2-GMM distribution parameters and quantization steps.

    Architecture (Smol-GS v3 Appendix A.4 Table A6):
      Linear(96, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, output_dim)
    No output-layer activation; positivity/mixture constraints are applied post-split.
    Optionally supports 2-Component GMM across all coded streams (gmm_components=2) and
    causal Pass-2 self-geometry conditioning for features (film / res_mlp / split_film).
    """

    def __init__(self, config: Optional[SmolProbabilityMLPConfig] = None) -> None:
        super().__init__()
        self.config = config if config is not None else SmolProbabilityMLPConfig()
        cfg = self.config
        is_split_film = bool(cfg.feat_geom_ctx and cfg.feat_geom_ctx_mode == "split_film")
        self._split_geom_dim: int = cfg.hidden_dim // 2
        self._split_feat_dim: int = cfg.hidden_dim - self._split_geom_dim
        self.fc3_geom: Optional[nn.Linear] = None
        self.fc3_feat: Optional[nn.Linear] = None
        self.geom_mod: Optional[nn.Sequential] = None
        self.geom_res: Optional[nn.Sequential] = None

        if is_split_film:
            self.net = nn.Sequential(
                nn.Linear(cfg.input_dim, cfg.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                nn.ReLU(inplace=True),
            )
            d = cfg.dist_params_per_channel
            feat_out_dim = d * cfg.feat_dim + 1
            geom_out_dim = cfg.output_dim - feat_out_dim
            self.fc3_geom = nn.Linear(self._split_geom_dim, geom_out_dim)
            self.fc3_feat = nn.Linear(self._split_feat_dim, feat_out_dim)
            self.geom_mod = nn.Sequential(
                nn.Linear(cfg.feat_geom_ctx_input_dim, cfg.feat_geom_ctx_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(cfg.feat_geom_ctx_hidden, 2 * self._split_feat_dim),
            )
            self._init_gmm_component_biases()
            self._init_step_adjustment_rows_zero()
            _zero_init_final_linear(self.geom_mod, "geom_mod")
        else:
            self.net = nn.Sequential(
                nn.Linear(cfg.input_dim, cfg.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(cfg.hidden_dim, cfg.output_dim),
            )
            self._init_gmm_component_biases()
            self._init_step_adjustment_rows_zero()
            if cfg.feat_geom_ctx:
                if cfg.feat_geom_ctx_mode == "film":
                    self.geom_mod = nn.Sequential(
                        nn.Linear(cfg.feat_geom_ctx_input_dim, cfg.feat_geom_ctx_hidden),
                        nn.ReLU(inplace=True),
                        nn.Linear(cfg.feat_geom_ctx_hidden, 2 * cfg.hidden_dim),
                    )
                    _zero_init_final_linear(self.geom_mod, "geom_mod")
                elif cfg.feat_geom_ctx_mode == "res_mlp":
                    d = cfg.dist_params_per_channel
                    self.geom_res = nn.Sequential(
                        nn.Linear(
                            cfg.hidden_dim + cfg.feat_geom_ctx_input_dim,
                            cfg.feat_geom_ctx_hidden,
                        ),
                        nn.ReLU(inplace=True),
                        nn.Linear(cfg.feat_geom_ctx_hidden, d * cfg.feat_dim + 1),
                    )
                    _zero_init_final_linear(self.geom_res, "geom_res")
                else:
                    raise ValueError(f"Unsupported feat_geom_ctx_mode {cfg.feat_geom_ctx_mode!r}.")

    @torch.no_grad()
    def _init_gmm_component_biases(self) -> None:
        """Break component symmetry at step 0 when gmm_components == 2 (core vs broader tail)."""
        if self.config.gmm_components != 2:
            return
        c = self.config.feat_dim
        r = self.config.rotation_dim
        if self.fc3_geom is not None and self.fc3_feat is not None:
            if self.fc3_feat.bias is not None:
                self.fc3_feat.bias[3 * c : 4 * c].fill_(GMM2_TAIL_STD_RAW_BIAS_INIT)
                self.fc3_feat.bias[4 * c : 5 * c].fill_(GMM2_CORE_WEIGHT_RAW_BIAS_INIT)
            if self.fc3_geom.bias is not None:
                # scaling: [0..15] -> std2 [9:12], w1 [12:15]
                self.fc3_geom.bias[9:12].fill_(GMM2_TAIL_STD_RAW_BIAS_INIT)
                self.fc3_geom.bias[12:15].fill_(GMM2_CORE_WEIGHT_RAW_BIAS_INIT)
                if r > 0:
                    off = 15
                    self.fc3_geom.bias[off + 3 * r : off + 4 * r].fill_(GMM2_TAIL_STD_RAW_BIAS_INIT)
                    self.fc3_geom.bias[off + 4 * r : off + 5 * r].fill_(GMM2_CORE_WEIGHT_RAW_BIAS_INIT)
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
        if self.fc3_geom is not None and self.fc3_feat is not None:
            c = self.config.feat_dim
            g_q_start = d * (3 + self.config.rotation_dim)
            self.fc3_feat.weight[d * c : d * c + 1].zero_()
            if self.fc3_feat.bias is not None:
                self.fc3_feat.bias[d * c : d * c + 1].zero_()
            self.fc3_geom.weight[g_q_start:].zero_()
            if self.fc3_geom.bias is not None:
                self.fc3_geom.bias[g_q_start:].zero_()
            return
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

        def _append_linear(layer_index: Union[int, str], layer: nn.Linear) -> None:
            nonlocal total_params, total_tensors
            w_num = int(layer.weight.numel())
            b_num = int(layer.bias.numel()) if layer.bias is not None else 0
            layer_params = w_num + b_num
            total_params += layer_params
            total_tensors += 2 if layer.bias is not None else 1
            layer_stats.append(
                {
                    "layer_index": layer_index,
                    "in_features": int(layer.in_features),
                    "out_features": int(layer.out_features),
                    "params": layer_params,
                }
            )

        for idx, layer in enumerate(self.net):
            if isinstance(layer, nn.Linear):
                _append_linear(idx, layer)
        for prefix, layer in (("fc3_geom", self.fc3_geom), ("fc3_feat", self.fc3_feat)):
            if layer is not None:
                _append_linear(prefix, layer)
        for prefix, submod in (("geom_mod", self.geom_mod), ("geom_res", self.geom_res)):
            if submod is not None:
                for idx, layer in enumerate(submod):
                    if isinstance(layer, nn.Linear):
                        _append_linear(f"{prefix}.{idx}", layer)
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

    def _assemble_split_raw_logits(
        self,
        feat_logits: torch.Tensor,
        geom_logits: torch.Tensor,
    ) -> torch.Tensor:
        c = self.config.feat_dim
        d = self.config.dist_params_per_channel
        g_ms_dim = d * (3 + self.config.rotation_dim)
        return torch.cat(
            (
                feat_logits[:, 0 : d * c],
                geom_logits[:, 0 : g_ms_dim],
                feat_logits[:, d * c : d * c + 1],
                geom_logits[:, g_ms_dim:],
            ),
            dim=-1,
        )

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

    def forward_raw_with_pre_h2(
        self, hash_feature: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute unconstrained raw logits and pre-ReLU 2nd hidden state pre_h2 [N, hidden_dim]."""
        self._validate_hash_feature(hash_feature)

        with torch.cuda.amp.autocast(enabled=False):
            if hash_feature.shape[0] == 0:
                return (
                    torch.empty(
                        (0, self.config.output_dim),
                        dtype=torch.float32,
                        device=hash_feature.device,
                    ),
                    torch.empty(
                        (0, self.config.hidden_dim),
                        dtype=torch.float32,
                        device=hash_feature.device,
                    ),
                )
            h1 = self.net[1](self.net[0](hash_feature))
            pre_h2 = self.net[2](h1)
            if self.fc3_geom is not None and self.fc3_feat is not None:
                h_g = self._split_geom_dim
                geom_logits = self.fc3_geom(F.relu(pre_h2[:, :h_g]))
                feat_logits = self.fc3_feat(F.relu(pre_h2[:, h_g:]))
                return self._assemble_split_raw_logits(feat_logits, geom_logits), pre_h2
            h2 = F.relu(pre_h2)
            raw_logits = self.net[4](h2)
            return raw_logits, pre_h2

    def forward_raw(self, hash_feature: torch.Tensor) -> torch.Tensor:
        """Compute unconstrained [N, output_dim] raw logits from [N, 96] hash_feature."""
        raw_logits, _ = self.forward_raw_with_pre_h2(hash_feature)
        return raw_logits

    def _forward_feature_from_pre_h2_full(
        self,
        pre_h2: torch.Tensor,
        geom_ctx: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Predict feature distribution + step (supports both 1-Gaussian and 2-Component GMM)."""
        if not self.config.feat_geom_ctx or (self.geom_mod is None and self.geom_res is None):
            raise RuntimeError("forward_feature_from_pre_h2 requires feat_geom_ctx=True.")
        if not isinstance(pre_h2, torch.Tensor) or not isinstance(geom_ctx, torch.Tensor):
            raise TypeError("pre_h2 and geom_ctx must be torch.Tensor instances.")
        if pre_h2.ndim != 2 or pre_h2.shape[1] != self.config.hidden_dim:
            raise ValueError(
                f"pre_h2 must have shape [N, {self.config.hidden_dim}], got {tuple(pre_h2.shape)}."
            )
        if geom_ctx.ndim != 2 or geom_ctx.shape != (pre_h2.shape[0], self.config.feat_geom_ctx_input_dim):
            raise ValueError(
                f"geom_ctx must have shape ({pre_h2.shape[0]}, {self.config.feat_geom_ctx_input_dim}), "
                f"got {tuple(geom_ctx.shape)}."
            )
        if pre_h2.dtype != torch.float32 or geom_ctx.dtype != torch.float32:
            raise ValueError(
                f"pre_h2 and geom_ctx must be float32, got {pre_h2.dtype} and {geom_ctx.dtype}."
            )
        net_dev = self.net[0].weight.device
        if pre_h2.device != net_dev or geom_ctx.device != net_dev:
            raise ValueError(
                f"Device mismatch: pre_h2={pre_h2.device}, geom_ctx={geom_ctx.device}, MLP_h={net_dev}."
            )
        if not torch.isfinite(pre_h2).all() or not torch.isfinite(geom_ctx).all():
            raise ValueError("pre_h2 or geom_ctx contains NaN or Inf values.")

        cfg = self.config
        c = cfg.feat_dim
        d = cfg.dist_params_per_channel
        f_dist_dim = d * c
        with torch.cuda.amp.autocast(enabled=False):
            if pre_h2.shape[0] == 0:
                empty_f = torch.empty((0, c), dtype=torch.float32, device=net_dev)
                empty_q = torch.empty((0, 1), dtype=torch.float32, device=net_dev)
                if cfg.gmm_components == 2:
                    return empty_f, empty_f, empty_q, empty_q, empty_f, empty_f, empty_f
                return empty_f, empty_f, empty_q, empty_q, None, None, None

            if cfg.feat_geom_ctx_mode == "split_film":
                if self.geom_mod is None or self.fc3_feat is None:
                    raise RuntimeError(
                        "geom_mod and fc3_feat must be initialized under feat_geom_ctx_mode='split_film'."
                    )
                pre_h2_feat = pre_h2[:, self._split_geom_dim :]
                mod = self.geom_mod(geom_ctx)
                raw_gamma, beta = torch.chunk(mod, 2, dim=-1)
                h2_feat = F.relu(pre_h2_feat * (1.0 + torch.tanh(raw_gamma)) + beta)
                feat_logits = self.fc3_feat(h2_feat)
                f_ms = feat_logits[:, 0:f_dist_dim]
                raw_q_f = feat_logits[:, f_dist_dim : f_dist_dim + 1]
            else:
                out_layer = self.net[-1]
                if not isinstance(out_layer, nn.Linear):
                    raise RuntimeError("Expected final module of MLP_h to be nn.Linear.")
                q_f_idx = d * (c + 3 + cfg.rotation_dim)
                bias = out_layer.bias

                if cfg.feat_geom_ctx_mode == "film":
                    if self.geom_mod is None:
                        raise RuntimeError("geom_mod is None under feat_geom_ctx_mode='film'.")
                    mod = self.geom_mod(geom_ctx)
                    raw_gamma, beta = torch.chunk(mod, 2, dim=-1)
                    h2_feat = F.relu(pre_h2 * (1.0 + torch.tanh(raw_gamma)) + beta)
                    f_ms = F.linear(
                        h2_feat,
                        out_layer.weight[0:f_dist_dim],
                        (bias[0:f_dist_dim] if bias is not None else None),
                    )
                    raw_q_f = F.linear(
                        h2_feat,
                        out_layer.weight[q_f_idx : q_f_idx + 1],
                        (bias[q_f_idx : q_f_idx + 1] if bias is not None else None),
                    )
                elif cfg.feat_geom_ctx_mode == "res_mlp":
                    if self.geom_res is None:
                        raise RuntimeError("geom_res is None under feat_geom_ctx_mode='res_mlp'.")
                    h2 = F.relu(pre_h2)
                    f_ms_base = F.linear(
                        h2,
                        out_layer.weight[0:f_dist_dim],
                        (bias[0:f_dist_dim] if bias is not None else None),
                    )
                    raw_q_f_base = F.linear(
                        h2,
                        out_layer.weight[q_f_idx : q_f_idx + 1],
                        (bias[q_f_idx : q_f_idx + 1] if bias is not None else None),
                    )
                    res_in = torch.cat((h2.detach(), geom_ctx), dim=-1)
                    res = self.geom_res(res_in)
                    f_ms = f_ms_base + res[:, 0:f_dist_dim]
                    raw_q_f = raw_q_f_base + res[:, f_dist_dim : f_dist_dim + 1]
                else:
                    raise ValueError(f"Unsupported feat_geom_ctx_mode {cfg.feat_geom_ctx_mode!r}.")

            f_mean, f_std, f_mean2, f_std2, f_w1 = _parameterize_stream_logits(
                f_ms, dim=c, sigma_min=cfg.sigma_min, gmm_components=cfg.gmm_components
            )
            feature_step = _parameterize_quant_step(raw_q_f, cfg.q_base_feature, cfg.q_min)
            return f_mean, f_std, raw_q_f, feature_step, f_mean2, f_std2, f_w1

    def forward_feature_from_pre_h2(
        self,
        pre_h2: torch.Tensor,
        geom_ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict primary feature (mean, std, raw_q_f, step) conditioned on decoded self geometry."""
        fm, fs, rq, fst, _, _, _ = self._forward_feature_from_pre_h2_full(pre_h2, geom_ctx)
        return fm, fs, rq, fst

    def split_and_parameterize(
        self,
        raw_logits: torch.Tensor,
        hash_feature: Optional[torch.Tensor] = None,
        norm_stats: Optional[Dict[str, Any]] = None,
        mode: str = "train",
        return_raw_logits: bool = False,
        pre_h2: Optional[torch.Tensor] = None,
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
            pre_h2=pre_h2,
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
        return_pre_h2: bool = False,
    ) -> EntropyParameters:
        if self.fc3_geom is not None and self.fc3_feat is not None:
            net_dev = self._validate_hash_feature(hash_feature)
            cfg = self.config
            c = cfg.feat_dim
            r = cfg.rotation_dim
            d = cfg.dist_params_per_channel
            with torch.cuda.amp.autocast(enabled=False):
                if hash_feature.shape[0] == 0:
                    empty_raw = torch.empty(
                        (0, cfg.output_dim), dtype=torch.float32, device=net_dev
                    )
                    empty_pre = torch.empty(
                        (0, cfg.hidden_dim), dtype=torch.float32, device=net_dev
                    )
                    return self.split_and_parameterize(
                        raw_logits=empty_raw,
                        hash_feature=(hash_feature if return_hash_feature else None),
                        norm_stats=norm_stats,
                        mode=mode,
                        return_raw_logits=return_raw_logits,
                        pre_h2=(empty_pre if return_pre_h2 else None),
                    )
                h1 = self.net[1](self.net[0](hash_feature))
                pre_h2 = self.net[2](h1)
                h_g = self._split_geom_dim
                # Keep geom_logits and feat_logits unconcatenated so autograd branches stay decoupled.
                geom_logits = self.fc3_geom(F.relu(pre_h2[:, :h_g]))
                feat_logits = self.fc3_feat(F.relu(pre_h2[:, h_g:]))
                if not torch.isfinite(geom_logits).all() or not torch.isfinite(feat_logits).all():
                    raise ValueError("split_film logits contain NaN or Inf values.")

                feature_mean, feature_std, feature_mean2, feature_std2, feature_weight1 = _parameterize_stream_logits(
                    feat_logits[:, 0 : d * c],
                    dim=c,
                    sigma_min=cfg.sigma_min,
                    gmm_components=cfg.gmm_components,
                )
                raw_q_f = feat_logits[:, d * c : d * c + 1]
                feature_step = _parameterize_quant_step(raw_q_f, cfg.q_base_feature, cfg.q_min)

                g_sections: List[int] = [d * 3]
                if r > 0:
                    g_sections.append(d * r)
                num_q_s = 2 if cfg.scale_step_mode == "dual" else 1
                g_sections.extend([1] * num_q_s)
                if r > 0:
                    g_sections.append(1)
                g_parts = list(torch.split(geom_logits, split_size_or_sections=g_sections, dim=-1))
                g_idx = 0
                scaling_mean, scaling_std, scaling_mean2, scaling_std2, scaling_weight1 = _parameterize_stream_logits(
                    g_parts[g_idx], dim=3, sigma_min=cfg.sigma_min, gmm_components=cfg.gmm_components
                )
                g_idx += 1
                rotation_mean: Optional[torch.Tensor] = None
                rotation_std: Optional[torch.Tensor] = None
                rotation_mean2: Optional[torch.Tensor] = None
                rotation_std2: Optional[torch.Tensor] = None
                rotation_weight1: Optional[torch.Tensor] = None
                raw_q_r: Optional[torch.Tensor] = None
                rotation_step: Optional[torch.Tensor] = None
                if r > 0:
                    rotation_mean, rotation_std, rotation_mean2, rotation_std2, rotation_weight1 = _parameterize_stream_logits(
                        g_parts[g_idx], dim=r, sigma_min=cfg.sigma_min, gmm_components=cfg.gmm_components
                    )
                    g_idx += 1
                scaling_step, raw_q_s = self._parameterize_scaling_steps(
                    g_parts[g_idx : g_idx + num_q_s]
                )
                g_idx += num_q_s
                if r > 0:
                    raw_q_r = g_parts[g_idx]
                    rotation_step = _parameterize_quant_step(raw_q_r, cfg.q_base_rotation, cfg.q_min)

                assembled_raw = (
                    self._assemble_split_raw_logits(feat_logits, geom_logits)
                    if return_raw_logits
                    else None
                )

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
                    hash_feature=(hash_feature if return_hash_feature else None),
                    raw_logits=assembled_raw,
                    pre_h2=(pre_h2 if return_pre_h2 else None),
                    norm_stats=norm_stats,
                    mode=mode,
                    scale_domain=cfg.scale_domain,
                    std_parameterization="standard_deviation",
                    scale_step_mode=cfg.scale_step_mode,
                    gmm_components=int(cfg.gmm_components),
                )

        raw_logits, pre_h2 = self.forward_raw_with_pre_h2(hash_feature)
        return self.split_and_parameterize(
            raw_logits=raw_logits,
            hash_feature=(hash_feature if return_hash_feature else None),
            norm_stats=norm_stats,
            mode=mode,
            return_raw_logits=return_raw_logits,
            pre_h2=(pre_h2 if return_pre_h2 else None),
        )


class SmolEntropyContextModel(nn.Module):
    """Unified spatial context predictor: Binary Hash Grid -> MLP_h -> EntropyParameters."""

    def __init__(
        self,
        config: Optional[SmolEntropyContextConfig] = None,
        hash_bound: Optional[SmolHashBound] = None,
        device: Union[str, torch.device] = "cuda",
    ) -> None:
        super().__init__()
        self.config = config if config is not None else SmolEntropyContextConfig()
        target_dev = torch.device(device)
        self.hash_grid = SmolBinaryHashGrid(
            config=self.config.hash_config,
            hash_bound=hash_bound,
            device=target_dev,
        )
        self.mlp_h = SmolProbabilityMLP(config=self.config.mlp_config).to(target_dev)

    @property
    def has_hash_bound(self) -> bool:
        return self.hash_grid.has_hash_bound

    def get_hash_bound(self) -> SmolHashBound:
        return self.hash_grid.get_hash_bound()

    @torch.no_grad()
    def set_hash_bound(self, hash_bound: SmolHashBound) -> SmolHashBound:
        return self.hash_grid.set_hash_bound(hash_bound)

    @torch.no_grad()
    def init_hash_bound_from_xyz(
        self,
        xyz_or_aabb: Union[torch.Tensor, SmolAABB],
        padding_ratio: Optional[float] = None,
        degenerate_eps: Optional[float] = None,
    ) -> SmolHashBound:
        return self.hash_grid.init_hash_bound_from_xyz(
            xyz_or_aabb,
            padding_ratio=padding_ratio,
            degenerate_eps=degenerate_eps,
        )

    def parameter_summary(self) -> Dict[str, Any]:
        hash_sum = self.hash_grid.parameter_summary()
        mlp_sum = self.mlp_h.parameter_summary()
        return {
            "hash_grid": hash_sum,
            "mlp_h": mlp_sum,
            "total_params": int(hash_sum["total_params"]) + int(mlp_sum["total_params"]),
            "total_float32_bytes": int(hash_sum["latent_float32_bytes"]) + int(mlp_sum["float32_bytes"]),
        }

    def _predict_single_chunk(
        self,
        xyz_chunk: torch.Tensor,
        hash_bound: Optional[SmolHashBound],
        coords_normalized: bool,
        detach_coords: bool,
        mode: str,
        return_hash_feature: bool,
        return_raw_logits: bool,
        return_stats: bool,
        return_pre_h2: bool = False,
    ) -> EntropyParameters:
        hash_res = self.hash_grid(
            xyz_chunk,
            hash_bound=hash_bound,
            coords_normalized=coords_normalized,
            detach_coords=detach_coords,
            chunk_size=None,
            return_stats=return_stats,
        )
        if return_stats:
            hash_feat, norm_stats = hash_res  # type: ignore[misc]
        else:
            hash_feat = hash_res  # type: ignore[assignment]
            norm_stats = None

        return self.mlp_h(
            hash_feat,
            norm_stats=norm_stats,
            mode=mode,
            return_hash_feature=return_hash_feature,
            return_raw_logits=return_raw_logits,
            return_pre_h2=return_pre_h2,
        )

    def predict_entropy_parameters(
        self,
        xyz: torch.Tensor,
        hash_bound: Optional[SmolHashBound] = None,
        coords_normalized: bool = False,
        detach_coords: bool = True,
        chunk_size: Optional[int] = None,
        mode: str = "train",
        return_hash_feature: bool = False,
        return_raw_logits: bool = False,
        return_stats: bool = False,
        return_pre_h2: bool = False,
    ) -> EntropyParameters:
        """Single unified probability and step predictor shared by train, encode, and decode."""
        if mode not in _VALID_PREDICT_MODES:
            raise ValueError(
                f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_PREDICT_MODES)}."
            )
        if chunk_size is not None:
            _validate_positive_int("chunk_size", chunk_size, min_val=1)
        if not isinstance(xyz, torch.Tensor):
            raise TypeError(f"xyz must be a torch.Tensor, got {type(xyz).__name__}.")

        deterministic_matmul = mode in ("eval", "encode", "decode")
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        if deterministic_matmul and xyz.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        try:
            with torch.cuda.amp.autocast(enabled=False):
                num_pts = int(xyz.shape[0]) if xyz.ndim >= 1 else 0
                if chunk_size is None or num_pts <= int(chunk_size):
                    return self._predict_single_chunk(
                        xyz_chunk=xyz,
                        hash_bound=hash_bound,
                        coords_normalized=coords_normalized,
                        detach_coords=detach_coords,
                        mode=mode,
                        return_hash_feature=return_hash_feature,
                        return_raw_logits=return_raw_logits,
                        return_stats=return_stats,
                        return_pre_h2=return_pre_h2,
                    )

                chunks: List[EntropyParameters] = []
                for start in range(0, num_pts, int(chunk_size)):
                    end = min(start + int(chunk_size), num_pts)
                    chunks.append(
                        self._predict_single_chunk(
                            xyz_chunk=xyz[start:end],
                            hash_bound=hash_bound,
                            coords_normalized=coords_normalized,
                            detach_coords=detach_coords,
                            mode=mode,
                            return_hash_feature=return_hash_feature,
                            return_raw_logits=return_raw_logits,
                            return_stats=return_stats,
                            return_pre_h2=return_pre_h2,
                        )
                    )
                return _concat_entropy_parameter_chunks(chunks, mode=mode)
        finally:
            if deterministic_matmul and xyz.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    def predict_feature_entropy_parameters(
        self,
        base_params: EntropyParameters,
        quantized_log_scaling: torch.Tensor,
        quantized_rotation: Optional[torch.Tensor] = None,
        scale_param_mode: str = "unordered_log",
        chunk_size: Optional[int] = None,
        mode: str = "train",
        keep_pre_h2: bool = False,
    ) -> EntropyParameters:
        """Causal Pass 2: condition feature distribution (1-Gaussian or 2-GMM) and Q_f on decoded self geometry."""
        if mode not in _VALID_PREDICT_MODES:
            raise ValueError(
                f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_PREDICT_MODES)}."
            )
        if not self.mlp_h.config.feat_geom_ctx:
            return base_params
        if base_params.pre_h2 is None:
            raise RuntimeError(
                "base_params.pre_h2 is None; call predict_entropy_parameters(..., return_pre_h2=True) first."
            )
        if chunk_size is not None:
            _validate_positive_int("chunk_size", chunk_size, min_val=1)
        use_rot = self.mlp_h.config.rotation_dim > 0
        if use_rot and quantized_rotation is None:
            raise ValueError(
                "quantized_rotation must be provided when feat_geom_ctx=True and rotation_dim > 0."
            )

        pre_h2 = base_params.pre_h2
        num_pts = int(pre_h2.shape[0])
        if int(quantized_log_scaling.shape[0]) != num_pts:
            raise ValueError(
                f"quantized_log_scaling length {int(quantized_log_scaling.shape[0])} != pre_h2 length {num_pts}."
            )
        if use_rot and quantized_rotation is not None and int(quantized_rotation.shape[0]) != num_pts:
            raise ValueError(
                f"quantized_rotation length {int(quantized_rotation.shape[0])} != pre_h2 length {num_pts}."
            )

        def _run_slice(
            pre_slice: torch.Tensor,
            scale_slice: torch.Tensor,
            rot_slice: Optional[torch.Tensor],
        ) -> Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
        ]:
            geom_ctx = compute_self_geometry_context(
                log_scales=scale_slice,
                rotation_v_rp=(rot_slice if use_rot else None),
                scale_param_mode=scale_param_mode,
            )
            return self.mlp_h._forward_feature_from_pre_h2_full(
                pre_h2=pre_slice,
                geom_ctx=geom_ctx,
            )

        deterministic_matmul = mode in ("eval", "encode", "decode")
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        if deterministic_matmul and pre_h2.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        try:
            with torch.cuda.amp.autocast(enabled=False):
                if chunk_size is None or num_pts <= int(chunk_size):
                    f_mean, f_std, raw_q_f, f_step, f_mean2, f_std2, f_w1 = _run_slice(
                        pre_h2,
                        quantized_log_scaling,
                        quantized_rotation,
                    )
                else:
                    f_means: List[torch.Tensor] = []
                    f_stds: List[torch.Tensor] = []
                    raw_q_fs: List[torch.Tensor] = []
                    f_steps: List[torch.Tensor] = []
                    f_mean2s: List[torch.Tensor] = []
                    f_std2s: List[torch.Tensor] = []
                    f_w1s: List[torch.Tensor] = []
                    for start in range(0, num_pts, int(chunk_size)):
                        end = min(start + int(chunk_size), num_pts)
                        fm, fs, rq, fst, fm2, fs2, fw1 = _run_slice(
                            pre_h2[start:end],
                            quantized_log_scaling[start:end],
                            (quantized_rotation[start:end] if quantized_rotation is not None else None),
                        )
                        f_means.append(fm)
                        f_stds.append(fs)
                        raw_q_fs.append(rq)
                        f_steps.append(fst)
                        if fm2 is not None and fs2 is not None and fw1 is not None:
                            f_mean2s.append(fm2)
                            f_std2s.append(fs2)
                            f_w1s.append(fw1)
                    f_mean = torch.cat(f_means, dim=0)
                    f_std = torch.cat(f_stds, dim=0)
                    raw_q_f = torch.cat(raw_q_fs, dim=0)
                    f_step = torch.cat(f_steps, dim=0)
                    f_mean2 = torch.cat(f_mean2s, dim=0) if f_mean2s else None
                    f_std2 = torch.cat(f_std2s, dim=0) if f_std2s else None
                    f_w1 = torch.cat(f_w1s, dim=0) if f_w1s else None
        finally:
            if deterministic_matmul and pre_h2.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

        return EntropyParameters(
            feature_mean=f_mean,
            feature_std=f_std,
            scaling_mean=base_params.scaling_mean,
            scaling_std=base_params.scaling_std,
            feature_quant_adjustment=raw_q_f,
            scaling_quant_adjustment=base_params.scaling_quant_adjustment,
            feature_step=f_step,
            scaling_step=base_params.scaling_step,
            rotation_mean=base_params.rotation_mean,
            rotation_std=base_params.rotation_std,
            rotation_quant_adjustment=base_params.rotation_quant_adjustment,
            rotation_step=base_params.rotation_step,
            feature_mean2=f_mean2,
            feature_std2=f_std2,
            feature_weight1=f_w1,
            scaling_mean2=base_params.scaling_mean2,
            scaling_std2=base_params.scaling_std2,
            scaling_weight1=base_params.scaling_weight1,
            rotation_mean2=base_params.rotation_mean2,
            rotation_std2=base_params.rotation_std2,
            rotation_weight1=base_params.rotation_weight1,
            hash_feature=base_params.hash_feature,
            raw_logits=base_params.raw_logits,
            pre_h2=(base_params.pre_h2 if keep_pre_h2 else None),
            norm_stats=base_params.norm_stats,
            mode=mode,
            scale_domain=base_params.scale_domain,
            std_parameterization=base_params.std_parameterization,
            scale_step_mode=base_params.scale_step_mode,
            gmm_components=int(base_params.gmm_components),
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
        """Build optimizer groups ('hash', 'mlp_h') and local-clock LR configs."""
        cfg = self.config
        param_groups = [
            {
                "params": list(self.hash_grid.parameters()),
                "lr": float(cfg.hash_lr_init),
                "name": "hash",
            },
            {
                "params": list(self.mlp_h.parameters()),
                "lr": float(cfg.mlp_h_lr_init),
                "name": "mlp_h",
            },
        ]
        lr_configs = {
            "hash": {
                "lr_init": float(cfg.hash_lr_init),
                "lr_final": float(cfg.hash_lr_final),
                "max_steps": int(cfg.lr_horizon),
                "clock": "local",
                "start_step": int(cfg.lr_start_step),
            },
            "mlp_h": {
                "lr_init": float(cfg.mlp_h_lr_init),
                "lr_final": float(cfg.mlp_h_lr_final),
                "max_steps": int(cfg.lr_horizon),
                "clock": "local",
                "start_step": int(cfg.lr_start_step),
            },
        }
        return param_groups, lr_configs

    def capture_state(self) -> Dict[str, Any]:
        return {
            "format_name": ENTROPY_CTX_FORMAT_NAME,
            "format_version": ENTROPY_CTX_FORMAT_VERSION,
            "config": self.config.to_dict(),
            "hash_bound": (self.get_hash_bound().to_dict() if self.has_hash_bound else None),
            "hash_grid_state_dict": {
                k: v.detach().cpu().clone() for k, v in self.hash_grid.state_dict().items()
            },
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
        target_dev = self.mlp_h.net[0].weight.device
        self.hash_grid.load_state_dict(payload["hash_grid_state_dict"], strict=True)
        self.mlp_h.load_state_dict(payload["mlp_h_state_dict"], strict=True)
        self.to(target_dev)

        hb_dict = payload.get("hash_bound")
        if hb_dict is not None:
            self.set_hash_bound(SmolHashBound.from_dict(hb_dict, device=target_dev))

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
