"""Stage 3 Exact CUDA D_L1 Compaction Pruning for Geometry-GS.

Replaces Smol-GS's per-scene opacity threshold (`avg_opacity < tau_opacity`) during Stage 3
(Compaction, 15k -> 20k) with a single dimensionless, scene-unified leave-one-out photometric
L1 distortion criterion computed by `csrc/smol_importance_scorer.cu`:

    Delta_D_i^{L1} = (1 / (3 * V)) * sum_v (1 / (H_v * W_v)) * sum_p w_{p,i}^{(v)} * ||c_i^{(v)} - C_behind,i^{(v)}(p)||_1

Supported modes:
  - 'opacity'  : disabled (falls back to baseline avg_opacity pruning)
  - 'd_l1_abs' : prune active splats with Delta_D_i^{L1} < threshold (scene-unified absolute pixel L1)
  - 'd_l1_rel' : prune active splats with Delta_D_i^{L1} / train_L1 < threshold (relative L1)

Unconditionally removes dead/zero-impact/OOB/persistently-invisible splats each round, then peels
active splats below threshold up to `max_round_prune_frac` per round (co-redundancy guard), and
stops after `stop_step` (e.g., 19,500) to provide a clean polish window before Stage 4.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from scene.smol_gaussian_model import SmolGaussianModel
from utils.smol_importance_cuda import score_multiview_importance

SUPPORTED_STAGE3_PRUNE_MODES: Tuple[str, ...] = (
    "opacity",
    "d_l1_rel",
    "d_l1_abs",
)


@dataclass
class SmolStage3D1PruningConfig:
    """Configuration for Stage 3 (Compaction) exact CUDA D_L1 pruning (default 'opacity' = disabled)."""

    mode: str = "opacity"
    threshold: float = 0.0
    max_round_prune_frac: float = 0.35
    stop_step: int = 19500
    dead_d_l1_eps: float = 1e-10
    min_num_gaussians: int = 1

    def __post_init__(self) -> None:
        self.mode = str(self.mode)
        if self.mode not in SUPPORTED_STAGE3_PRUNE_MODES:
            raise ValueError(
                f"Unsupported stage3 prune mode {self.mode!r}; "
                f"expected one of {SUPPORTED_STAGE3_PRUNE_MODES}."
            )
        self.threshold = float(self.threshold)
        if not math.isfinite(self.threshold) or self.threshold < 0.0:
            raise ValueError(f"stage3 d1 threshold must be finite and >= 0, got {self.threshold}.")
        self.max_round_prune_frac = float(self.max_round_prune_frac)
        if not math.isfinite(self.max_round_prune_frac) or not (0.0 < self.max_round_prune_frac <= 1.0):
            raise ValueError(
                f"max_round_prune_frac must lie in (0, 1], got {self.max_round_prune_frac}."
            )
        self.stop_step = int(self.stop_step)
        if self.stop_step < 0:
            raise ValueError(f"stop_step must be >= 0, got {self.stop_step}.")
        self.dead_d_l1_eps = float(self.dead_d_l1_eps)
        if not math.isfinite(self.dead_d_l1_eps) or self.dead_d_l1_eps < 0.0:
            raise ValueError(f"dead_d_l1_eps must be finite and >= 0, got {self.dead_d_l1_eps}.")
        self.min_num_gaussians = int(self.min_num_gaussians)
        if self.min_num_gaussians < 1:
            raise ValueError(f"min_num_gaussians must be >= 1, got {self.min_num_gaussians}.")

    @property
    def enabled(self) -> bool:
        return self.mode != "opacity"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": str(self.mode),
            "threshold": float(self.threshold),
            "max_round_prune_frac": float(self.max_round_prune_frac),
            "stop_step": int(self.stop_step),
            "dead_d_l1_eps": float(self.dead_d_l1_eps),
            "min_num_gaussians": int(self.min_num_gaussians),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolStage3D1PruningConfig":
        return cls(
            mode=str(data.get("mode", "opacity")),
            threshold=float(data.get("threshold", 0.0)),
            max_round_prune_frac=float(data.get("max_round_prune_frac", 0.35)),
            stop_step=int(data.get("stop_step", 19500)),
            dead_d_l1_eps=float(data.get("dead_d_l1_eps", 1e-10)),
            min_num_gaussians=int(data.get("min_num_gaussians", 1)),
        )


@torch.no_grad()
def execute_stage3_d1_pruning(
    model: SmolGaussianModel,
    train_cameras: Sequence[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    config: SmolStage3D1PruningConfig,
    base_prune_config: Optional[Any] = None,
    use_prefilter: bool = True,
    completed_step: Optional[int] = None,
    reset_opacity_stats: bool = True,
    reset_visibility_window: bool = True,
) -> Dict[str, Any]:
    """Execute one Stage 3 (Compaction) exact CUDA D_L1 pruning round.

    Unconditionally removes dead/zero-impact/OOB/persistently-invisible splats, then peels
    active splats with score < config.threshold up to `max_round_prune_frac` per round
    (ascending score order) to avoid simultaneous deletion of co-redundant overlapping layers.
    """
    num_before = int(model.num_gaussians)
    if not config.enabled or num_before <= int(config.min_num_gaussians):
        return {
            "triggered": False,
            "is_noop": True,
            "num_before": num_before,
            "num_after": num_before,
            "num_pruned": 0,
            "mode": config.mode,
        }

    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    was_dec_train = bool(model.attribute_decoder.training)

    t0 = time.perf_counter()
    try:
        model.attribute_decoder.eval()
        scan = score_multiview_importance(
            model=model,
            cameras=train_cameras,
            pipe=pipe,
            bg_color=bg_color,
            use_prefilter=bool(use_prefilter),
        )
        d_l1 = scan["d_l1"]
        w_sum = scan["w_sum"]
        train_l1 = float(scan["train_l1"])
        train_psnr = float(scan["train_psnr"])

        # 1. Unconditional dead / OOB / persistently-invisible cleanup
        vis_info = model.get_visibility_statistics()
        obs_steps = vis_info["observation_steps"]
        consec_inv = vis_info["consecutive_invisible_steps"]
        inv_thresh = int(getattr(base_prune_config, "invisible_steps_threshold", 500))
        consistently_inv = (obs_steps >= inv_thresh) & (consec_inv >= inv_thresh)

        max_dist = getattr(base_prune_config, "max_distance_from_center", None)
        if max_dist is not None:
            sc = getattr(base_prune_config, "scene_center", (0.0, 0.0, 0.0))
            center = torch.tensor(sc, device=model.device, dtype=model._xyz.dtype)
            xyz = model._xyz.detach()
            dists = torch.linalg.norm(xyz - center, dim=-1)
            oob_mask = (~torch.isfinite(xyz).all(dim=-1)) | (dists > float(max_dist))
        else:
            oob_mask = ~torch.isfinite(model._xyz.detach()).all(dim=-1)

        zero_impact = (
            (~torch.isfinite(d_l1))
            | (d_l1 <= float(config.dead_d_l1_eps))
            | (w_sum <= float(config.dead_d_l1_eps))
        )
        dead_mask = oob_mask | consistently_inv | zero_impact
        dead_count = int(dead_mask.sum().item())

        # 2. Dimensionless active D_L1 scoring + per-round co-redundancy peel cap
        if config.mode == "d_l1_rel":
            denom = max(train_l1, 1e-6)
            scores = d_l1 / denom
        elif config.mode == "d_l1_abs":
            scores = d_l1
        else:
            raise ValueError(f"Unsupported stage3 prune mode {config.mode!r}.")

        active_mask = ~dead_mask
        n_active = int(active_mask.sum().item())
        below_thresh_active = active_mask & (scores < float(config.threshold))
        n_below_active = int(below_thresh_active.sum().item())

        active_prune_mask = torch.zeros_like(dead_mask)
        cap_active = int(round(n_active * float(config.max_round_prune_frac)))
        cap_hit = False
        if n_below_active > 0 and cap_active > 0:
            if n_below_active > cap_active:
                cap_hit = True
                cand_idx = torch.nonzero(below_thresh_active, as_tuple=False).squeeze(-1)
                cand_scores = scores[cand_idx]
                _, small_pos = torch.topk(cand_scores, k=cap_active, largest=False, sorted=False)
                active_prune_mask[cand_idx[small_pos]] = True
            else:
                active_prune_mask = below_thresh_active

        prune_mask = dead_mask | active_prune_mask
        keep_mask = ~prune_mask
        active_pruned = int(active_prune_mask.sum().item())

        if bool(keep_mask.any().item()):
            kept_scores = scores[keep_mask]
            if kept_scores.numel() > 1_000_000:
                stride = max(1, kept_scores.numel() // 500_000)
                kept_sample = kept_scores[::stride]
            else:
                kept_sample = kept_scores
            score_p10_kept = float(torch.quantile(kept_sample, 0.10).item())
            score_p50_kept = float(torch.quantile(kept_sample, 0.50).item())
        else:
            score_p10_kept = 0.0
            score_p50_kept = 0.0

        prune_out = model.prune_gaussians(
            keep_mask=keep_mask,
            min_num_gaussians=int(config.min_num_gaussians),
            allow_empty_fallback=True,
            refresh_aabb=None,
        )
        if reset_opacity_stats or reset_visibility_window:
            model.reset_adc_window_statistics(
                reset_grad=False,
                reset_opacity=reset_opacity_stats,
                reset_visibility_window=reset_visibility_window,
            )

        elapsed_sec = time.perf_counter() - t0
        return {
            "triggered": True,
            "is_noop": bool(prune_out["is_noop"]),
            "completed_step": (None if completed_step is None else int(completed_step)),
            "mode": config.mode,
            "threshold": float(config.threshold),
            "num_before": num_before,
            "num_after": int(prune_out["num_gaussians"]),
            "num_pruned": int(prune_out["num_pruned"]),
            "dead_pruned": dead_count,
            "oob_count": int(oob_mask.sum().item()),
            "invisible_count": int(consistently_inv.sum().item()),
            "zero_impact_count": int(zero_impact.sum().item()),
            "active_below_threshold": n_below_active,
            "active_pruned": active_pruned,
            "cap_hit": bool(cap_hit),
            "train_l1": train_l1,
            "train_psnr": train_psnr,
            "score_p10_kept": score_p10_kept,
            "score_p50_kept": score_p50_kept,
            "scan_seconds": float(elapsed_sec),
        }
    finally:
        model.attribute_decoder.train(was_dec_train)
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if cuda_states:
            torch.cuda.set_rng_state_all(cuda_states)
