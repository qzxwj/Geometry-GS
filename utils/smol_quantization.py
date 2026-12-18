"""Smol-GS Adaptive Quantization and Gaussian NLL Rate Loss (Step 6.5).

Implements the finalized Step 6.2 compression math contract over the
Step 6.3 Binary Hash Grid (utils/smol_hash_grid.py) and Step 6.4 MLP_h
probability predictor (utils/smol_entropy_model.py):

1. Unified Quantization Interface:
   - training_quantization: additive uniform noise z = a + U(-0.5, 0.5) * Q
   - symbol_generation: deterministic ties-to-even int32 symbols k = round(a / Q)
   - dequantization: exact reconstruction z_hat = k * Q
   - hard_quantization: unified (z_hat, k) helper for eval/encode

2. Scaling Controller Domain:
   - _scaling_controller is quantized in log-space (log(s)).
   - Quantized log-space scaling is activated once via exp(z_hat_log_s) before
     entering SmolAttributeDecoder / GaussianRasterizer (scaling_controller_is_log=False).

3. Gaussian Likelihood & NLL Rate Loss:
   - Pure-GPU ProbabilityLowerBound preventing log2(0) while preserving upward
     gradient (inputs >= p_min) | (grad_output < 0).
   - Symmetric left-tail erfc probability over non-overlapping [-0.5*Q, +0.5*Q] bins.
   - Rate loss aggregated in bits/splat: sum(-log2(p)) / N (no channel averaging,
     no lambda_q multiplication inside rate_loss).
   - Paper Eq. (7) (+-Q bin) strictly isolated to read-only @torch.no_grad() diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch

from utils.smol_entropy_model import EntropyParameters
from utils.smol_geom_context import should_use_compiled_gmkc

if TYPE_CHECKING:
    from scene.smol_gaussian_model import SmolGaussianModel


_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INT_SYMBOL_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)
SUPPORTED_SCALE_PARAM_MODES = ("unordered_log", "canonical_ordered")
DEFAULT_SCALE_PARAM_MODE = "unordered_log"
SUPPORTED_ROTATION_PARAM_MODES = ("quat", "rodrigues_rp")
DEFAULT_ROTATION_PARAM_MODE = "quat"
SUPPORTED_ROTATION_CANON_DOMAINS = ("o24", "d2")
DEFAULT_ROTATION_CANON_DOMAIN = "o24"
DEFAULT_CANONICAL_MAX_ANISO_RATIO = 500.0
DEFAULT_CANONICAL_DELTA_SUM_MAX = math.log(DEFAULT_CANONICAL_MAX_ANISO_RATIO)


def validate_rotation_param_mode(rotation_param_mode: str) -> str:
    """Validate explicit rotation parameterization mode ('quat' or 'rodrigues_rp')."""
    mode = str(rotation_param_mode)
    if mode not in SUPPORTED_ROTATION_PARAM_MODES:
        raise ValueError(
            f"Unsupported rotation_param_mode {rotation_param_mode!r}; "
            f"expected one of {SUPPORTED_ROTATION_PARAM_MODES}."
        )
    return mode


def validate_rotation_canon_domain(canon_domain: str) -> str:
    """Validate explicit rotation regularization domain ('o24' or 'd2')."""
    dom = str(canon_domain)
    if dom not in SUPPORTED_ROTATION_CANON_DOMAINS:
        raise ValueError(
            f"Unsupported rotation_canon_domain {canon_domain!r}; "
            f"expected one of {SUPPORTED_ROTATION_CANON_DOMAINS}."
        )
    return dom


def v_rp_to_quaternion(v_rp: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert Classical Rodrigues Parameters v_rp = (vx, vy, vz) [M, 3] to unit quaternion [M, 4].

    Exact 1-line rational inverse: q = normalize([1, vx, vy, vz]), smooth C^infty on all of R^3.
    """
    if v_rp.ndim != 2 or v_rp.shape[1] != 3:
        raise ValueError(f"v_rp must have shape [M, 3], got {tuple(v_rp.shape)}.")
    if v_rp.shape[0] == 0:
        return torch.empty((0, 4), dtype=v_rp.dtype, device=v_rp.device)
    ones = torch.ones((v_rp.shape[0], 1), dtype=v_rp.dtype, device=v_rp.device)
    raw = torch.cat([ones, v_rp], dim=-1)
    norms = torch.linalg.norm(raw, dim=-1, keepdim=True).clamp_min(float(eps))
    return raw / norms


def activate_explicit_rotation(
    raw_rotation: torch.Tensor,
    rotation_param_mode: str = DEFAULT_ROTATION_PARAM_MODE,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Convert raw explicit rotation ([M, 4] quat or [M, 3] Classical RP) into unit quaternion [M, 4]."""
    mode = validate_rotation_param_mode(rotation_param_mode)
    if mode == "rodrigues_rp":
        return v_rp_to_quaternion(raw_rotation, eps=eps)
    from scene.smol_attribute_decoder import normalize_quaternions_safe

    return normalize_quaternions_safe(raw_rotation, eps=eps)


@torch.no_grad()
def regularize_rotation_to_v_rp(
    raw_quat: torch.Tensor,
    log_scales: torch.Tensor,
    canon_domain: str = DEFAULT_ROTATION_CANON_DOMAIN,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Sigma-invariant regularization from quaternion [N, 4] (+ log_scales [N, 3]) to Classical RP v_rp in [-1, 1]^3.

    - canon_domain='d2': 4-fold ellipsoid sign-flip regularization only (scales untouched).
    - canon_domain='o24': 24-fold Liu et al. (2025) joint scale sorting (s0 >= s1 >= s2) + D2 max-|w| regularization.
    """
    from scene.smol_attribute_decoder import normalize_quaternions_safe
    from utils.smol_canonicalization import build_octahedral_perm_quaternions, quat_mul

    dom = validate_rotation_canon_domain(canon_domain)
    if raw_quat.ndim != 2 or raw_quat.shape[1] != 4:
        raise ValueError(f"raw_quat must have shape [N, 4], got {tuple(raw_quat.shape)}.")
    if log_scales.ndim != 2 or log_scales.shape != (raw_quat.shape[0], 3):
        raise ValueError(
            f"log_scales must have shape ({raw_quat.shape[0]}, 3), got {tuple(log_scales.shape)}."
        )
    n_pts = int(raw_quat.shape[0])
    if n_pts == 0:
        return (
            torch.empty((0, 3), dtype=raw_quat.dtype, device=raw_quat.device),
            log_scales.clone(),
        )

    q_unit = normalize_quaternions_safe(raw_quat.detach())
    device, dtype = q_unit.device, q_unit.dtype
    if dom == "o24":
        perm_quats, code_to_id = build_octahedral_perm_quaternions(device=device, dtype=dtype)
        out_log_scales, idx = torch.sort(log_scales.detach(), dim=-1, descending=True)
        codes = idx[:, 0] * 9 + idx[:, 1] * 3 + idx[:, 2]
        perm_ids = code_to_id[codes]
        q_comp = perm_quats[perm_ids]  # [N, 4, 4]
        cands = quat_mul(q_unit.unsqueeze(1).expand(-1, 4, -1), q_comp)
    else:
        out_log_scales = log_scales.detach().clone()
        w, x, y, z = q_unit.unbind(dim=-1)
        cands = torch.stack(
            (
                torch.stack((w, x, y, z), dim=-1),
                torch.stack((-x, w, z, -y), dim=-1),
                torch.stack((-y, -z, w, x), dim=-1),
                torch.stack((-z, y, -x, w), dim=-1),
            ),
            dim=1,
        )  # [N, 4, 4]

    sgn = torch.where(cands[..., 0:1] >= 0.0, 1.0, -1.0)
    cands = cands * sgn
    best_idx = torch.argmax(cands[..., 0], dim=-1)
    ar = torch.arange(n_pts, device=device)
    q_reg = cands[ar, best_idx]  # w_reg >= 0.5 guaranteed
    v_rp = (q_reg[:, 1:4] / q_reg[:, 0:1].clamp_min(1e-8)).clamp(-1.0, 1.0)
    return v_rp.contiguous(), out_log_scales.contiguous()


def validate_scale_param_mode(scale_param_mode: str) -> str:
    """Validate scale parameterization mode ('unordered_log' or 'canonical_ordered')."""
    mode = str(scale_param_mode)
    if mode not in SUPPORTED_SCALE_PARAM_MODES:
        raise ValueError(
            f"Unsupported scale_param_mode {scale_param_mode!r}; "
            f"expected one of {SUPPORTED_SCALE_PARAM_MODES}."
        )
    return mode


def canonical_scale_raw_to_log_scales(
    raw_canonical: torch.Tensor,
    clamp_deltas_nonneg: bool = True,
) -> torch.Tensor:
    """Convert canonical ordered parameters (l1, d12, d23) into physical log scales (log s1, log s2, log s3).

    Definitions:
        log s1 = l1
        log s2 = l1 - d12
        log s3 = l1 - d12 - d23
    where d12 >= 0 and d23 >= 0 enforce s1 >= s2 >= s3 > 0.
    """
    if raw_canonical.ndim != 2 or raw_canonical.shape[1] != 3:
        raise ValueError(
            f"raw_canonical must have shape [N, 3], got {tuple(raw_canonical.shape)}."
        )
    if raw_canonical.shape[0] == 0:
        return torch.empty_like(raw_canonical)

    l1 = raw_canonical[:, 0:1]
    d12 = raw_canonical[:, 1:2]
    d23 = raw_canonical[:, 2:3]
    if clamp_deltas_nonneg:
        d12 = torch.clamp_min(d12, 0.0)
        d23 = torch.clamp_min(d23, 0.0)
    log_s2 = l1 - d12
    log_s3 = log_s2 - d23
    return torch.cat([l1, log_s2, log_s3], dim=-1)


def log_scales_to_canonical_raw(log_scales: torch.Tensor) -> torch.Tensor:
    """Sort physical log scales descending and convert to canonical (l1, d12, d23)."""
    if log_scales.ndim != 2 or log_scales.shape[1] != 3:
        raise ValueError(
            f"log_scales must have shape [N, 3], got {tuple(log_scales.shape)}."
        )
    if log_scales.shape[0] == 0:
        return torch.empty_like(log_scales)

    sorted_logs = torch.sort(log_scales, dim=-1, descending=True).values
    l1 = sorted_logs[:, 0:1]
    d12 = torch.clamp_min(sorted_logs[:, 0:1] - sorted_logs[:, 1:2], 0.0)
    d23 = torch.clamp_min(sorted_logs[:, 1:2] - sorted_logs[:, 2:3], 0.0)
    return torch.cat([l1, d12, d23], dim=-1)


@torch.no_grad()
def project_canonical_scale_raw(
    values: torch.Tensor,
    min_log: float = -12.0,
    max_log: float = 5.0,
    max_log_aspect: float = 0.0,
    max_aniso_ratio: float = DEFAULT_CANONICAL_MAX_ANISO_RATIO,
) -> torch.Tensor:
    """Project canonical (l1, d12, d23) into valid non-negative ordered and anisotropy-safe bounds.

    Guarantees after projection:
      - min_log <= l1 <= max_log
      - d12 >= 0, d23 >= 0
      - d12 + d23 <= min(delta_sum_cap, l1 - min_log)
      - min_log <= log s3 <= log s2 <= log s1 <= max_log
      - s1 / s3 <= exp(delta_sum_cap)
    """
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"values must have shape [N, 3], got {tuple(values.shape)}.")
    min_val = float(min_log)
    max_val = float(max_log)
    max_aspect = float(max_log_aspect)
    aniso_ratio = float(max_aniso_ratio)
    if not (math.isfinite(min_val) and math.isfinite(max_val)) or not (min_val < max_val):
        raise ValueError(f"Expected finite min_log < max_log, got {min_log}, {max_log}.")
    if not math.isfinite(max_aspect) or max_aspect < 0.0:
        raise ValueError(f"Expected finite max_log_aspect >= 0.0, got {max_log_aspect}.")
    if not math.isfinite(aniso_ratio) or aniso_ratio < 1.0:
        raise ValueError(f"Expected finite max_aniso_ratio >= 1.0, got {max_aniso_ratio}.")
    if values.numel() == 0:
        return values.clone()

    aniso_cap = math.log(aniso_ratio)
    delta_sum_cap = min(aniso_cap, max_aspect) if max_aspect > 0.0 else aniso_cap

    l1 = values[:, 0:1].clamp(min_val, max_val)
    d12 = values[:, 1:2].clamp_min(0.0)
    d23 = values[:, 2:3].clamp_min(0.0)

    eff_cap = torch.clamp(l1 - min_val, min=0.0, max=delta_sum_cap)
    delta_sum = d12 + d23
    over_mask = delta_sum > eff_cap
    if bool(over_mask.any().item()):
        scale = eff_cap / torch.clamp_min(delta_sum, 1e-12)
        d12_scaled = d12 * scale
        d23_scaled = torch.minimum(d23 * scale, torch.clamp_min(eff_cap - d12_scaled, 0.0))
        d12 = torch.where(over_mask, d12_scaled, d12)
        d23 = torch.where(over_mask, d23_scaled, d23)

    return torch.cat([l1, d12, d23], dim=-1)


@dataclass
class SmolQuantizationConfig:
    """Configuration for Smol-GS adaptive quantization and NLL calculation."""

    p_min: float = 1e-6
    max_abs_symbol: int = (1 << 23) - 1
    step_min: float = 1e-6
    std_min: float = 1e-6
    log_base: float = 2.0
    rate_loss_norm_mode: str = "per_splat"
    rate_loss_ref_channels: Optional[int] = None

    def __post_init__(self) -> None:
        if self.p_min <= 0.0 or not math.isfinite(self.p_min):
            raise ValueError(f"p_min must be positive and finite, got {self.p_min}.")
        if self.max_abs_symbol < 1:
            raise ValueError(f"max_abs_symbol must be >= 1, got {self.max_abs_symbol}.")
        if self.step_min <= 0.0 or not math.isfinite(self.step_min):
            raise ValueError(f"step_min must be positive and finite, got {self.step_min}.")
        if self.std_min <= 0.0 or not math.isfinite(self.std_min):
            raise ValueError(f"std_min must be positive and finite, got {self.std_min}.")
        if self.log_base != 2.0:
            raise ValueError(f"log_base must be 2.0 for bits/splat NLL, got {self.log_base}.")
        if self.rate_loss_norm_mode not in ("per_splat", "per_element"):
            raise ValueError(
                "rate_loss_norm_mode must be 'per_splat' or 'per_element', "
                f"got {self.rate_loss_norm_mode!r}."
            )
        if self.rate_loss_ref_channels is not None:
            if (
                isinstance(self.rate_loss_ref_channels, bool)
                or not isinstance(self.rate_loss_ref_channels, int)
                or self.rate_loss_ref_channels < 1
            ):
                raise ValueError(
                    f"rate_loss_ref_channels must be None or int >= 1, got {self.rate_loss_ref_channels!r}."
                )


class ProbabilityLowerBound(torch.autograd.Function):
    """Pure-GPU lower bound clamp preserving upward gradients on clamped values.

    Forward:
        y = clamp(x, min=bound)
    Backward:
        dy/dx = 1 where (x >= bound) or (grad_output < 0), else 0.

    For NLL = -log2(y), grad_output = -1/(y * ln 2) < 0 whenever probability is
    below p_min, so gradients pass through and push likelihood above p_min.
    """

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, bound: float) -> torch.Tensor:
        bound_val = float(bound)
        ctx.save_for_backward(inputs)
        ctx.bound = bound_val
        return inputs.clamp(min=bound_val)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (inputs,) = ctx.saved_tensors
        pass_through = (inputs >= ctx.bound) | (grad_output < 0)
        grad_inputs = torch.where(pass_through, grad_output, torch.zeros_like(grad_output))
        return grad_inputs, None


def probability_lower_bound(p: torch.Tensor, p_min: float = 1e-6) -> torch.Tensor:
    """Clamp probability values cleanly to >= p_min on the active device."""
    p_min_val = float(p_min)
    if p_min_val <= 0.0 or not math.isfinite(p_min_val):
        raise ValueError(f"p_min must be positive and finite, got {p_min}.")
    return ProbabilityLowerBound.apply(p, p_min_val)


def _validate_2d_pair(
    first: torch.Tensor,
    second: torch.Tensor,
    first_name: str,
    second_name: str,
    allow_second_col_broadcast: bool = True,
) -> None:
    if first.ndim != 2:
        raise ValueError(f"{first_name} must be 2D, got shape {tuple(first.shape)}.")
    if second.ndim != 2:
        raise ValueError(f"{second_name} must be 2D, got shape {tuple(second.shape)}.")
    if first.device != second.device:
        raise ValueError(
            f"Device mismatch: {first_name} is on {first.device}, "
            f"{second_name} is on {second.device}."
        )
    if first.shape[0] != second.shape[0]:
        raise ValueError(
            f"Batch size mismatch: {first_name} has {first.shape[0]}, "
            f"{second_name} has {second.shape[0]}."
        )
    if allow_second_col_broadcast:
        if second.shape[1] not in (1, first.shape[1]):
            raise ValueError(
                f"Channel mismatch: {second_name} must have 1 or {first.shape[1]} columns, "
                f"got {second.shape[1]}."
            )
    else:
        if second.shape[1] != first.shape[1]:
            raise ValueError(
                f"Channel mismatch: {second_name} must have {first.shape[1]} columns, "
                f"got {second.shape[1]}."
            )


def _expand_step(step: torch.Tensor, target_shape: Tuple[int, int]) -> torch.Tensor:
    if step.shape == target_shape:
        return step
    if step.shape == (target_shape[0], 1):
        return step.expand(target_shape)
    raise ValueError(f"Cannot broadcast step shape {tuple(step.shape)} to {target_shape}.")


def training_quantization(
    raw: torch.Tensor,
    step: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Simulate quantization during training via additive uniform noise.

        z = raw + u * step,  where u ~ Uniform(-0.5, 0.5)

    Gradients:
        dz/draw  = 1
        dz/dstep = u
    """
    _validate_2d_pair(raw, step, "raw", "step", allow_second_col_broadcast=True)
    if raw.shape[0] == 0:
        return raw + step * 0.0

    if generator is not None:
        noise = (
            torch.rand(raw.shape, dtype=raw.dtype, device=raw.device, generator=generator) - 0.5
        )
    else:
        noise = torch.rand_like(raw) - 0.5
    return raw + noise * step


@torch.no_grad()
def symbol_generation(
    raw: torch.Tensor,
    step: torch.Tensor,
    max_abs_symbol: int = (1 << 23) - 1,
    check_bounds: bool = True,
) -> torch.Tensor:
    """Convert raw continuous attributes into deterministic int32 symbols.

        k = round(raw / step)   (PyTorch ties-to-even rounding)
    """
    _validate_2d_pair(raw, step, "raw", "step", allow_second_col_broadcast=True)
    if max_abs_symbol < 1:
        raise ValueError(f"max_abs_symbol must be >= 1, got {max_abs_symbol}.")

    if raw.shape[0] == 0:
        return torch.empty(raw.shape, dtype=torch.int32, device=raw.device)

    raw_detached = raw.detach()
    step_detached = step.detach()
    if check_bounds:
        if not bool(torch.isfinite(raw_detached).all().item()):
            raise ValueError("raw contains non-finite values before symbol_generation.")
        if not bool(torch.isfinite(step_detached).all().item()):
            raise ValueError("step contains non-finite values before symbol_generation.")
        if not bool((step_detached > 0.0).all().item()):
            raise ValueError("quantization step must be strictly positive (> 0).")

    scaled = raw_detached / step_detached
    if check_bounds:
        if not bool(torch.isfinite(scaled).all().item()):
            raise ValueError("raw / step produced non-finite values during symbol_generation.")

    rounded = torch.round(scaled)
    if check_bounds:
        max_abs_val = float(rounded.abs().max().item())
        if max_abs_val > float(max_abs_symbol):
            raise ValueError(
                f"Quantized symbol magnitude {max_abs_val:.0f} exceeds max_abs_symbol={max_abs_symbol}."
            )
    return rounded.to(torch.int32)


def dequantization(
    symbols: torch.Tensor,
    step: torch.Tensor,
    check_bounds: bool = True,
) -> torch.Tensor:
    """Reconstruct quantized float values from integer symbols and step sizes.

        z_hat = symbols.to(step.dtype) * step
    """
    if symbols.dtype not in _INT_SYMBOL_DTYPES:
        raise TypeError(
            f"symbols must have an integer dtype in {_INT_SYMBOL_DTYPES}, got {symbols.dtype}."
        )
    _validate_2d_pair(symbols, step, "symbols", "step", allow_second_col_broadcast=True)
    if symbols.shape[0] == 0:
        return torch.empty(symbols.shape, dtype=step.dtype, device=step.device)

    if check_bounds:
        step_detached = step.detach()
        if not bool(torch.isfinite(step_detached).all().item()):
            raise ValueError("step contains non-finite values in dequantization.")
        if not bool((step_detached > 0.0).all().item()):
            raise ValueError("quantization step must be strictly positive in dequantization.")

    return symbols.to(dtype=step.dtype) * step


def hard_quantization(
    raw: torch.Tensor,
    step: torch.Tensor,
    max_abs_symbol: int = (1 << 23) - 1,
    check_bounds: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Perform deterministic hard rounding and reconstruction for eval/encode.

    Returns:
        (quantized_hat, int32_symbols)
    """
    symbols = symbol_generation(
        raw=raw,
        step=step,
        max_abs_symbol=max_abs_symbol,
        check_bounds=check_bounds,
    )
    quantized = dequantization(symbols=symbols, step=step, check_bounds=False)
    return quantized, symbols


def activate_quantized_scaling_controller(
    quantized_log_scaling: torch.Tensor,
    check_finite: bool = True,
    scale_param_mode: str = DEFAULT_SCALE_PARAM_MODE,
    clamp_deltas_nonneg: bool = True,
) -> torch.Tensor:
    """Activate quantized log-space or canonical ordered scaling parameters once via torch.exp().

    No silent clamp is applied to the physical exp() output: overflow to inf or underflow to 0
    raises an error when check_finite=True. In 'canonical_ordered' mode, optional non-negative
    clamping of (d12, d23) preserves s1 >= s2 >= s3 > 0 under additive uniform training noise
    and acts as an exact identity for projected / hard-quantized non-negative symbols.
    """
    mode = validate_scale_param_mode(scale_param_mode)
    if quantized_log_scaling.ndim != 2 or quantized_log_scaling.shape[1] != 3:
        raise ValueError(
            "quantized_log_scaling must have shape [N, 3], "
            f"got {tuple(quantized_log_scaling.shape)}."
        )
    if quantized_log_scaling.shape[0] == 0:
        return torch.empty_like(quantized_log_scaling)

    if mode == "canonical_ordered":
        log_scales = canonical_scale_raw_to_log_scales(
            quantized_log_scaling,
            clamp_deltas_nonneg=bool(clamp_deltas_nonneg),
        )
    else:
        log_scales = quantized_log_scaling

    activated = torch.exp(log_scales)
    if check_finite:
        if not bool((torch.isfinite(activated) & (activated > 0.0)).all().item()):
            raise ValueError(
                "exp(quantized_log_scaling) produced non-finite or non-positive values."
            )
    return activated


def compute_gaussian_likelihood(
    values: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    step: torch.Tensor,
    p_min: float = 1e-6,
    interval_half_width_scale: float = 0.5,
    check_inputs: bool = False,
    mean2: Optional[torch.Tensor] = None,
    std2: Optional[torch.Tensor] = None,
    weight1: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute interval-integrated 1-Gaussian or 2-Component GMM likelihood via symmetric left-tail erfc.

    For centered = values - mean and h = interval_half_width_scale * step:
        upper = (-|centered| + h) / std
        lower = (-|centered| - h) / std
        p_raw = 0.5 * erfc(-upper / sqrt(2)) - 0.5 * erfc(-lower / sqrt(2))
        When (mean2, std2, weight1) are provided (2-Component GMM):
        p_raw = weight1 * p_raw_1 + (1 - weight1) * p_raw_2
        p     = ProbabilityLowerBound(p_raw, p_min)

    By symmetry around 0, folding centered to -|centered| avoids right-tail
    floating-point cancellation while preserving exact Gaussian mass and gradients.
    Default interval_half_width_scale=0.5 integrates non-overlapping bins [+-0.5*Q].
    """
    _validate_2d_pair(values, mean, "values", "mean", allow_second_col_broadcast=False)
    _validate_2d_pair(values, std, "values", "std", allow_second_col_broadcast=False)
    _validate_2d_pair(values, step, "values", "step", allow_second_col_broadcast=True)
    is_gmm2 = (mean2 is not None) or (std2 is not None) or (weight1 is not None)
    if is_gmm2:
        if mean2 is None or std2 is None or weight1 is None:
            raise ValueError("mean2, std2, and weight1 must all be provided together for 2-GMM.")
        _validate_2d_pair(values, mean2, "values", "mean2", allow_second_col_broadcast=False)
        _validate_2d_pair(values, std2, "values", "std2", allow_second_col_broadcast=False)
        _validate_2d_pair(values, weight1, "values", "weight1", allow_second_col_broadcast=False)

    p_min_val = float(p_min)
    half_scale = float(interval_half_width_scale)
    if p_min_val <= 0.0 or not math.isfinite(p_min_val):
        raise ValueError(f"p_min must be positive and finite, got {p_min}.")
    if half_scale <= 0.0 or not math.isfinite(half_scale):
        raise ValueError(
            f"interval_half_width_scale must be positive and finite, got {interval_half_width_scale}."
        )

    if values.shape[0] == 0:
        empty = torch.empty_like(values)
        return empty, empty

    step_full = _expand_step(step, (values.shape[0], values.shape[1]))
    if check_inputs:
        checks = [
            ("values", values),
            ("mean", mean),
            ("std", std),
            ("step", step_full),
        ]
        if is_gmm2:
            assert mean2 is not None and std2 is not None and weight1 is not None
            checks.extend([("mean2", mean2), ("std2", std2), ("weight1", weight1)])
        for name, tensor in checks:
            if not bool(torch.isfinite(tensor.detach()).all().item()):
                raise ValueError(f"{name} contains non-finite values in compute_gaussian_likelihood.")
        if not bool((std.detach() > 0.0).all().item()):
            raise ValueError("std must be strictly positive in compute_gaussian_likelihood.")
        if not bool((step_full.detach() > 0.0).all().item()):
            raise ValueError("step must be strictly positive in compute_gaussian_likelihood.")
        if is_gmm2:
            assert std2 is not None and weight1 is not None
            if not bool((std2.detach() > 0.0).all().item()):
                raise ValueError("std2 must be strictly positive in compute_gaussian_likelihood.")
            if not bool(((weight1.detach() >= 0.0) & (weight1.detach() <= 1.0)).all().item()):
                raise ValueError("weight1 must be in [0, 1] in compute_gaussian_likelihood.")

    centered = values - mean
    neg_abs_centered = -torch.abs(centered)
    half_width = half_scale * step_full

    upper = (neg_abs_centered + half_width) / std
    lower = (neg_abs_centered - half_width) / std

    cdf_upper = 0.5 * torch.erfc(-upper * _INV_SQRT2)
    cdf_lower = 0.5 * torch.erfc(-lower * _INV_SQRT2)
    likelihood_raw = cdf_upper - cdf_lower
    if is_gmm2:
        assert mean2 is not None and std2 is not None and weight1 is not None
        neg_abs_c2 = -torch.abs(values - mean2)
        upper2 = (neg_abs_c2 + half_width) / std2
        lower2 = (neg_abs_c2 - half_width) / std2
        raw2 = 0.5 * torch.erfc(-upper2 * _INV_SQRT2) - 0.5 * torch.erfc(-lower2 * _INV_SQRT2)
        likelihood_raw = weight1 * likelihood_raw + (1.0 - weight1) * raw2
    likelihood = probability_lower_bound(likelihood_raw, p_min=p_min_val)
    return likelihood, likelihood_raw


def _nll_1gmm_train_impl(
    val: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    step: torch.Tensor,
    p_min: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-GMM NLL + ProbabilityLowerBound for positive-weight training rate loss."""
    neg_abs = -torch.abs(val - mean)
    half_width = 0.5 * step
    upper = (neg_abs + half_width) / std
    lower = (neg_abs - half_width) / std
    raw_p = 0.5 * torch.erfc(-upper * _INV_SQRT2) - 0.5 * torch.erfc(-lower * _INV_SQRT2)
    # For NLL = -log2(p) with positive weight, grad_out = -w/(p*ln2) < 0 always,
    # matching ProbabilityLowerBound backward (pass_through = (raw_p >= p_min) | (grad_out < 0)) identically.
    p = raw_p + (raw_p.clamp_min(p_min) - raw_p).detach()
    return p, -torch.log2(p)


_COMPILED_NLL_1GMM: Any = None


def _get_compiled_nll_1gmm() -> Any:
    global _COMPILED_NLL_1GMM
    if _COMPILED_NLL_1GMM is not None:
        return _COMPILED_NLL_1GMM
    if not hasattr(torch, "compile"):
        return None
    try:
        _COMPILED_NLL_1GMM = torch.compile(_nll_1gmm_train_impl, dynamic=True)
        return _COMPILED_NLL_1GMM
    except Exception:
        return None


def compute_gaussian_nll_rate_loss(
    feature_values: torch.Tensor,
    scaling_values: torch.Tensor,
    entropy_params: EntropyParameters,
    p_min: float = 1e-6,
    include_eq7_diagnostic: bool = False,
    compute_stats: bool = True,
    rate_loss_norm_mode: str = "per_splat",
    rotation_values: Optional[torch.Tensor] = None,
    rate_loss_ref_channels: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute Gaussian NLL rate loss aggregated in bits/splat or bits/element.

    Definitions:
        bits_f = -log2(p_f),  bits_s = -log2(p_s)
        per_splat:   denom = N,           unit = 'bits/splat'
        per_element: denom = N * (C + 3), unit = 'bits/element'
        rate_f = sum(bits_f) / denom
        rate_s = sum(bits_s) / denom
        rate_loss = rate_f + rate_s

    Notes:
        - Paper Eq. (7) (+-Q interval) is strictly computed under @torch.no_grad()
          only when include_eq7_diagnostic=True (always reported in bits/splat).
    """
    if rate_loss_norm_mode not in ("per_splat", "per_element"):
        raise ValueError(
            f"rate_loss_norm_mode must be 'per_splat' or 'per_element', got {rate_loss_norm_mode!r}."
        )
    if entropy_params.scale_domain != "log":
        raise ValueError(
            f"Expected entropy_params.scale_domain='log', got {entropy_params.scale_domain!r}."
        )
    if feature_values.ndim != 2:
        raise ValueError(
            f"feature_values must be 2D [N, C], got shape {tuple(feature_values.shape)}."
        )
    if scaling_values.ndim != 2 or scaling_values.shape[1] != 3:
        raise ValueError(
            f"scaling_values must be 2D [N, 3], got shape {tuple(scaling_values.shape)}."
        )
    if feature_values.shape != entropy_params.feature_mean.shape:
        raise ValueError(
            f"feature_values shape {tuple(feature_values.shape)} does not match "
            f"entropy_params.feature_mean {tuple(entropy_params.feature_mean.shape)}."
        )
    if scaling_values.shape != entropy_params.scaling_mean.shape:
        raise ValueError(
            f"scaling_values shape {tuple(scaling_values.shape)} does not match "
            f"entropy_params.scaling_mean {tuple(entropy_params.scaling_mean.shape)}."
        )

    has_rotation = rotation_values is not None
    if has_rotation:
        assert rotation_values is not None
        if entropy_params.rotation_mean is None or entropy_params.rotation_std is None:
            raise ValueError(
                "entropy_params must include rotation_mean and rotation_std when rotation_values is provided."
            )
        if rotation_values.shape != entropy_params.rotation_mean.shape:
            raise ValueError(
                f"rotation_values shape {tuple(rotation_values.shape)} does not match "
                f"entropy_params.rotation_mean {tuple(entropy_params.rotation_mean.shape)}."
            )

    num_gaussians = feature_values.shape[0]
    rot_channels = int(rotation_values.shape[1]) if has_rotation and rotation_values is not None else 0
    total_channels = int(feature_values.shape[1] + scaling_values.shape[1] + rot_channels)
    eff_ref_channels = total_channels if rate_loss_ref_channels is None else int(rate_loss_ref_channels)
    unit = "bits/element" if rate_loss_norm_mode == "per_element" else "bits/splat"
    feature_step = entropy_params.broadcast_feature_step()
    scaling_step = entropy_params.broadcast_scaling_step()
    rotation_step = entropy_params.broadcast_rotation_step() if has_rotation else None

    if num_gaussians == 0:
        zero = feature_values.sum() * 0.0
        out_empty: Dict[str, Any] = {
            "rate_loss": zero,
            "rate_f": zero,
            "rate_s": zero,
            "rate_r": (zero if has_rotation else None),
            "bits_f": torch.empty_like(feature_values),
            "bits_s": torch.empty_like(scaling_values),
            "bits_r": (torch.empty_like(rotation_values) if has_rotation and rotation_values is not None else None),
            "likelihood_f": torch.empty_like(feature_values),
            "likelihood_s": torch.empty_like(scaling_values),
            "likelihood_r": (
                torch.empty_like(rotation_values) if has_rotation and rotation_values is not None else None
            ),
            "num_gaussians": 0,
            "unit": unit,
            "lower_bound_stats": {
                "p_min": float(p_min),
                "feature_clamped_fraction": 0.0,
                "scaling_clamped_fraction": 0.0,
                **({"rotation_clamped_fraction": 0.0} if has_rotation else {}),
            },
            "eq7_diagnostic": None,
        }
        return out_empty

    use_compiled_nll = (
        entropy_params.mode == "train"
        and int(entropy_params.gmm_components) == 1
        and not compute_stats
        and not include_eq7_diagnostic
        and should_use_compiled_gmkc(num_gaussians, feature_values.is_cuda)
    )
    compiled_nll_fn = _get_compiled_nll_1gmm() if use_compiled_nll else None

    if compiled_nll_fn is not None:
        p_min_f = float(p_min)
        likelihood_f, bits_f = compiled_nll_fn(
            feature_values, entropy_params.feature_mean, entropy_params.feature_std, feature_step, p_min_f
        )
        likelihood_s, bits_s = compiled_nll_fn(
            scaling_values, entropy_params.scaling_mean, entropy_params.scaling_std, scaling_step, p_min_f
        )
        raw_likelihood_f = likelihood_f
        raw_likelihood_s = likelihood_s
        likelihood_r: Optional[torch.Tensor] = None
        raw_likelihood_r: Optional[torch.Tensor] = None
        bits_r: Optional[torch.Tensor] = None
        if has_rotation:
            assert rotation_values is not None
            assert entropy_params.rotation_mean is not None
            assert entropy_params.rotation_std is not None
            assert rotation_step is not None
            likelihood_r, bits_r = compiled_nll_fn(
                rotation_values, entropy_params.rotation_mean, entropy_params.rotation_std, rotation_step, p_min_f
            )
            raw_likelihood_r = likelihood_r
    else:
        likelihood_f, raw_likelihood_f = compute_gaussian_likelihood(
            values=feature_values,
            mean=entropy_params.feature_mean,
            std=entropy_params.feature_std,
            step=feature_step,
            p_min=p_min,
            interval_half_width_scale=0.5,
            mean2=entropy_params.feature_mean2,
            std2=entropy_params.feature_std2,
            weight1=entropy_params.feature_weight1,
        )
        likelihood_s, raw_likelihood_s = compute_gaussian_likelihood(
            values=scaling_values,
            mean=entropy_params.scaling_mean,
            std=entropy_params.scaling_std,
            step=scaling_step,
            p_min=p_min,
            interval_half_width_scale=0.5,
            mean2=entropy_params.scaling_mean2,
            std2=entropy_params.scaling_std2,
            weight1=entropy_params.scaling_weight1,
        )

        bits_f = -torch.log2(likelihood_f)
        bits_s = -torch.log2(likelihood_s)

        likelihood_r = None
        raw_likelihood_r = None
        bits_r = None
        if has_rotation:
            assert rotation_values is not None
            assert entropy_params.rotation_mean is not None
            assert entropy_params.rotation_std is not None
            assert rotation_step is not None
            likelihood_r, raw_likelihood_r = compute_gaussian_likelihood(
                values=rotation_values,
                mean=entropy_params.rotation_mean,
                std=entropy_params.rotation_std,
                step=rotation_step,
                p_min=p_min,
                interval_half_width_scale=0.5,
                mean2=entropy_params.rotation_mean2,
                std2=entropy_params.rotation_std2,
                weight1=entropy_params.rotation_weight1,
            )
            bits_r = -torch.log2(likelihood_r)

    splat_denom = float(num_gaussians)
    denom = float(num_gaussians * eff_ref_channels) if rate_loss_norm_mode == "per_element" else splat_denom
    rate_f = bits_f.sum() / denom
    rate_s = bits_s.sum() / denom
    rate_r = (bits_r.sum() / denom) if bits_r is not None else None
    rate_loss = rate_f + rate_s + (rate_r if rate_r is not None else 0.0)

    lower_bound_stats: Dict[str, float] = {"p_min": float(p_min)}
    if compute_stats:
        with torch.no_grad():
            f_clamped = (raw_likelihood_f < float(p_min)).float().mean().item()
            s_clamped = (raw_likelihood_s < float(p_min)).float().mean().item()
            lower_bound_stats.update(
                {
                    "feature_clamped_fraction": float(f_clamped),
                    "scaling_clamped_fraction": float(s_clamped),
                    "feature_raw_min": float(raw_likelihood_f.min().item()),
                    "scaling_raw_min": float(raw_likelihood_s.min().item()),
                    "feature_p_mean": float(likelihood_f.mean().item()),
                    "scaling_p_mean": float(likelihood_s.mean().item()),
                    "feature_bits_per_channel": float(bits_f.mean().item()),
                    "scaling_bits_per_channel": float(bits_s.mean().item()),
                }
            )
            if has_rotation and raw_likelihood_r is not None and likelihood_r is not None and bits_r is not None:
                r_clamped = (raw_likelihood_r < float(p_min)).float().mean().item()
                lower_bound_stats.update(
                    {
                        "rotation_clamped_fraction": float(r_clamped),
                        "rotation_raw_min": float(raw_likelihood_r.min().item()),
                        "rotation_p_mean": float(likelihood_r.mean().item()),
                        "rotation_bits_per_channel": float(bits_r.mean().item()),
                    }
                )

    eq7_diagnostic: Optional[Dict[str, Any]] = None
    if include_eq7_diagnostic:
        with torch.no_grad():
            p_f_eq7, _ = compute_gaussian_likelihood(
                values=feature_values.detach(),
                mean=entropy_params.feature_mean.detach(),
                std=entropy_params.feature_std.detach(),
                step=feature_step.detach(),
                p_min=p_min,
                interval_half_width_scale=1.0,
                mean2=(entropy_params.feature_mean2.detach() if entropy_params.feature_mean2 is not None else None),
                std2=(entropy_params.feature_std2.detach() if entropy_params.feature_std2 is not None else None),
                weight1=(entropy_params.feature_weight1.detach() if entropy_params.feature_weight1 is not None else None),
            )
            p_s_eq7, _ = compute_gaussian_likelihood(
                values=scaling_values.detach(),
                mean=entropy_params.scaling_mean.detach(),
                std=entropy_params.scaling_std.detach(),
                step=scaling_step.detach(),
                p_min=p_min,
                interval_half_width_scale=1.0,
                mean2=(entropy_params.scaling_mean2.detach() if entropy_params.scaling_mean2 is not None else None),
                std2=(entropy_params.scaling_std2.detach() if entropy_params.scaling_std2 is not None else None),
                weight1=(entropy_params.scaling_weight1.detach() if entropy_params.scaling_weight1 is not None else None),
            )
            eq7_rate_f = float((-torch.log2(p_f_eq7)).sum().item() / splat_denom)
            eq7_rate_s = float((-torch.log2(p_s_eq7)).sum().item() / splat_denom)
            eq7_rate_r = 0.0
            if has_rotation and rotation_values is not None and rotation_step is not None:
                assert entropy_params.rotation_mean is not None and entropy_params.rotation_std is not None
                p_r_eq7, _ = compute_gaussian_likelihood(
                    values=rotation_values.detach(),
                    mean=entropy_params.rotation_mean.detach(),
                    std=entropy_params.rotation_std.detach(),
                    step=rotation_step.detach(),
                    p_min=p_min,
                    interval_half_width_scale=1.0,
                    mean2=(entropy_params.rotation_mean2.detach() if entropy_params.rotation_mean2 is not None else None),
                    std2=(entropy_params.rotation_std2.detach() if entropy_params.rotation_std2 is not None else None),
                    weight1=(entropy_params.rotation_weight1.detach() if entropy_params.rotation_weight1 is not None else None),
                )
                eq7_rate_r = float((-torch.log2(p_r_eq7)).sum().item() / splat_denom)
            eq7_rate_total = eq7_rate_f + eq7_rate_s + eq7_rate_r
            exact_bits_sum = bits_f.sum() + bits_s.sum() + (bits_r.sum() if bits_r is not None else 0.0)
            exact_total_bits_per_splat = float(exact_bits_sum.detach().item() / splat_denom)
            eq7_diagnostic = {
                "rate_f_bits_per_splat": eq7_rate_f,
                "rate_s_bits_per_splat": eq7_rate_s,
                **({"rate_r_bits_per_splat": eq7_rate_r} if has_rotation else {}),
                "rate_total_bits_per_splat": eq7_rate_total,
                "exact_rate_total_bits_per_splat": exact_total_bits_per_splat,
                "ratio_eq7_to_exact": (
                    (eq7_rate_total / exact_total_bits_per_splat)
                    if exact_total_bits_per_splat > 0.0
                    else None
                ),
                "note": "Read-only diagnostic using unnormalized +-Q interval (Paper Eq. 7); never used for training loss or arithmetic coding.",
            }

    return {
        "rate_loss": rate_loss,
        "rate_f": rate_f,
        "rate_s": rate_s,
        "rate_r": rate_r,
        "bits_f": bits_f,
        "bits_s": bits_s,
        "bits_r": bits_r,
        "likelihood_f": likelihood_f,
        "likelihood_s": likelihood_s,
        "likelihood_r": likelihood_r,
        "num_gaussians": int(num_gaussians),
        "unit": unit,
        "lower_bound_stats": lower_bound_stats,
        "eq7_diagnostic": eq7_diagnostic,
    }


@dataclass
class CompressionForwardBatch:
    """Self-contained quantized forward pass outputs for rendering and rate loss.

    Never mutates underlying nn.Parameter tensors inside SmolGaussianModel.
    """

    mode: str
    xyz: torch.Tensor
    entropy_params: EntropyParameters
    quantized_feature: torch.Tensor
    quantized_log_scaling: torch.Tensor
    effective_scaling_controller: torch.Tensor
    feature_symbols: Optional[torch.Tensor]
    scaling_symbols: Optional[torch.Tensor]
    rate_loss: torch.Tensor
    rate_f: torch.Tensor
    rate_s: torch.Tensor
    likelihood_f: torch.Tensor
    likelihood_s: torch.Tensor
    lower_bound_stats: Dict[str, float]
    eq7_diagnostic: Optional[Dict[str, Any]]
    unit: str = "bits/splat"
    quantized_rotation: Optional[torch.Tensor] = None
    rotation_symbols: Optional[torch.Tensor] = None
    rate_r: Optional[torch.Tensor] = None
    likelihood_r: Optional[torch.Tensor] = None
    coded_rotation: Optional[torch.Tensor] = None


_MODE_ALIASES = {
    "train": "train",
    "eval": "eval_hard",
    "eval_hard": "eval_hard",
    "encode": "encode",
    "decode": "decode",
}


def prepare_compression_batch(
    model: "SmolGaussianModel",
    mode: str = "train",
    generator: Optional[torch.Generator] = None,
    chunk_size: Optional[int] = None,
    detach_coords: bool = True,
    p_min: float = 1e-6,
    max_abs_symbol: int = (1 << 23) - 1,
    include_eq7_diagnostic: bool = False,
    check_finite_scaling: bool = True,
    check_symbol_bounds: bool = True,
    compute_stats: bool = True,
    return_stats: bool = False,
    feature_symbols: Optional[torch.Tensor] = None,
    scaling_symbols: Optional[torch.Tensor] = None,
    rotation_symbols: Optional[torch.Tensor] = None,
    override_xyz: Optional[torch.Tensor] = None,
    rate_loss_norm_mode: str = "per_splat",
    rate_loss_ref_channels: Optional[int] = None,
    step_recon_scale: float = 1.0,
) -> CompressionForwardBatch:
    """Run Binary Hash Grid -> MLP_h -> Quantization -> Gaussian NLL without mutating parameters.

    Modes:
        - 'train': additive uniform noise on _feature and _scaling_controller (log-space)
        - 'eval' / 'eval_hard': deterministic hard rounding & dequantization
        - 'encode': deterministic hard rounding + int32 symbols for arithmetic coding
        - 'decode': dequantizes caller-supplied integer symbols without reading raw attributes
    """
    if mode not in _MODE_ALIASES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {tuple(_MODE_ALIASES.keys())}.")
    norm_mode = _MODE_ALIASES[mode]

    xyz = model.get_xyz if override_xyz is None else override_xyz
    entropy_mode = "train" if norm_mode == "train" else ("eval" if norm_mode == "eval_hard" else norm_mode)
    scale_param_mode = validate_scale_param_mode(
        getattr(model, "scale_param_mode", DEFAULT_SCALE_PARAM_MODE)
    )
    is_hier_causal = (
        getattr(model, "entropy_context", None) is not None
        and bool(getattr(model.entropy_context, "is_hierarchical_causal", False))
    )
    if is_hier_causal:
        if norm_mode == "decode":
            raise RuntimeError(
                "prepare_compression_batch(mode='decode') is not supported for causal hier_qkv_geom; "
                "use decode_hier_geom_streams() instead."
            )
        has_explicit_rot = bool(getattr(model, "use_explicit_rotation", False)) and (
            int(model.entropy_context.mlp_h.config.rotation_dim) > 0
        )
        raw_rot_in = model.get_rotation_raw if has_explicit_rot else None
        (
            entropy_params,
            quantized_log_scaling,
            out_scaling_symbols,
            quantized_rotation,
            out_rotation_symbols,
            quantized_feature,
            out_feature_symbols,
            coded_rotation,
        ) = model.predict_hier_causal(
            xyz=(None if override_xyz is None else override_xyz),
            raw_scaling=model.get_scaling_controller_raw,
            raw_rotation=raw_rot_in,
            raw_feature=model.get_feature,
            mode=entropy_mode,
            generator=generator,
            chunk_size=chunk_size,
            max_abs_symbol=max_abs_symbol,
            check_symbol_bounds=check_symbol_bounds,
            return_stats=return_stats,
            step_recon_scale=(float(step_recon_scale) if norm_mode == "train" else 1.0),
        )
        assert quantized_feature is not None
    else:
        entropy_params = model.predict_entropy_parameters(
            xyz=xyz,
            mode=entropy_mode,
            detach_coords=detach_coords,
            chunk_size=chunk_size,
            return_stats=return_stats,
        )

        scaling_step = entropy_params.scaling_step
        has_explicit_rot = bool(getattr(model, "use_explicit_rotation", False)) and (
            entropy_params.rotation_step is not None
        )
        rotation_step = entropy_params.rotation_step if has_explicit_rot else None

        quantized_rotation: Optional[torch.Tensor] = None
        out_rotation_symbols: Optional[torch.Tensor] = None

        if norm_mode == "decode":
            if feature_symbols is None or scaling_symbols is None:
                raise ValueError("feature_symbols and scaling_symbols must be provided in mode='decode'.")
            if has_explicit_rot and rotation_symbols is None:
                raise ValueError(
                    "rotation_symbols must be provided in mode='decode' when rotation coding is active."
                )
        elif feature_symbols is not None or scaling_symbols is not None or rotation_symbols is not None:
            if norm_mode == "train":
                raise ValueError("Symbols cannot be passed in mode='train'.")
            raise ValueError(f"Symbols cannot be passed in mode={mode!r}.")

        def _quant_or_decode(
            raw: Optional[torch.Tensor],
            step: torch.Tensor,
            symbols: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            if norm_mode == "train":
                assert raw is not None
                return training_quantization(raw, step, generator=generator), None
            if norm_mode in ("eval_hard", "encode"):
                assert raw is not None
                return hard_quantization(
                    raw=raw,
                    step=step,
                    max_abs_symbol=max_abs_symbol,
                    check_bounds=check_symbol_bounds,
                )
            assert symbols is not None
            return dequantization(symbols=symbols, step=step, check_bounds=check_symbol_bounds), symbols

        def _quant_or_decode_rotation() -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
            if not has_explicit_rot:
                return None, None
            assert rotation_step is not None
            raw_rot: Optional[torch.Tensor] = None
            if norm_mode != "decode":
                raw_rot = model.get_rotation_raw
                if raw_rot is None:
                    raise RuntimeError("model.get_rotation_raw is None when use_explicit_rotation=True.")
            return _quant_or_decode(raw_rot, rotation_step, rotation_symbols)

        quantized_feature, out_feature_symbols = _quant_or_decode(
            (model.get_feature if norm_mode != "decode" else None),
            entropy_params.feature_step,
            feature_symbols,
        )
        quantized_log_scaling, out_scaling_symbols = _quant_or_decode(
            (model.get_scaling_controller_raw if norm_mode != "decode" else None),
            scaling_step,
            scaling_symbols,
        )
        quantized_rotation, out_rotation_symbols = _quant_or_decode_rotation()
        coded_rotation = quantized_rotation

    effective_scaling_controller = activate_quantized_scaling_controller(
        quantized_log_scaling,
        check_finite=check_finite_scaling,
        scale_param_mode=scale_param_mode,
        clamp_deltas_nonneg=True,
    )

    nll = compute_gaussian_nll_rate_loss(
        feature_values=quantized_feature,
        scaling_values=quantized_log_scaling,
        entropy_params=entropy_params,
        p_min=p_min,
        include_eq7_diagnostic=include_eq7_diagnostic,
        compute_stats=compute_stats,
        rate_loss_norm_mode=rate_loss_norm_mode,
        rotation_values=(coded_rotation if coded_rotation is not None else quantized_rotation),
        rate_loss_ref_channels=rate_loss_ref_channels,
    )

    return CompressionForwardBatch(
        mode=norm_mode,
        xyz=xyz,
        entropy_params=entropy_params,
        quantized_feature=quantized_feature,
        quantized_log_scaling=quantized_log_scaling,
        effective_scaling_controller=effective_scaling_controller,
        feature_symbols=out_feature_symbols,
        scaling_symbols=out_scaling_symbols,
        rate_loss=nll["rate_loss"],
        rate_f=nll["rate_f"],
        rate_s=nll["rate_s"],
        likelihood_f=nll["likelihood_f"],
        likelihood_s=nll["likelihood_s"],
        lower_bound_stats=nll["lower_bound_stats"],
        eq7_diagnostic=nll["eq7_diagnostic"],
        unit=nll["unit"],
        quantized_rotation=quantized_rotation,
        rotation_symbols=out_rotation_symbols,
        rate_r=nll["rate_r"],
        likelihood_r=nll["likelihood_r"],
        coded_rotation=coded_rotation,
    )
