"""Smol-GS Stage-wise Training Scheduler & Checkpoint Manager (Step 5.7)."""

from __future__ import annotations

import math
import os
import random
import time
import warnings
from dataclasses import dataclass, field, replace as dataclass_replace
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import torch

from gaussian_renderer.smol_renderer import render_smol
from scene.smol_gaussian_model import SmolGaussianModel, normalize_pos_encoding_mode
from utils.image_utils import psnr
from utils.smol_adc import (
    SmolDensificationConfig,
    SmolLossConfig,
    SmolOpacityRegularizationConfig,
    SmolPruningConfig,
    compute_opacity_regularization,
    compute_smol_training_loss,
    densify_and_prune_gaussians,
    densify_gaussians,
    prune_gaussians_by_criteria,
)
from utils.smol_canonicalization import (
    SUPPORTED_ROTATION_CANON_MODES,
    canonicalize_model_scales_and_rotations,
)
from utils.smol_depth_compactness import (
    SmolDepthCompactnessConfig,
    compute_ray_depth_compactness_loss,
)
from utils.smol_stage3_pruning import (
    SmolStage3D1PruningConfig,
    execute_stage3_d1_pruning,
)
from utils.system_utils import mkdir_p


class SmolTrainingStage(str, Enum):
    """Five training stages defined in Smol-GS v3 Section 3.6 & Figure 5."""

    WARMUP = "WARMUP"
    DENSIFICATION = "DENSIFICATION"
    COMPACTION = "COMPACTION"
    FEATURE_COMPRESSION = "FEATURE_COMPRESSION"
    COORDINATE_COMPRESSION = "COORDINATE_COMPRESSION"


@dataclass
class SmolStageScheduleConfig:
    """Global-step boundaries `[start, end)` and stage hyperparameters."""

    warmup_end: int = 500
    densification_end: int = 15000
    compaction_end: int = 20000
    feature_compression_end: int = 30000
    coordinate_compression_end: int = 35000
    densify_interval: int = 100
    prune_interval: int = 100
    lambda_ssim: float = 0.2
    lambda_opacity: float = 3e-7
    lambda_q: float = 5e-4
    lr_decay_max_steps: int = 30000
    compaction_prune_interval: Optional[int] = None

    def __post_init__(self) -> None:
        boundaries = (
            self.warmup_end,
            self.densification_end,
            self.compaction_end,
            self.feature_compression_end,
            self.coordinate_compression_end,
        )
        if not (
            0
            < boundaries[0]
            < boundaries[1]
            < boundaries[2]
            < boundaries[3]
            < boundaries[4]
        ):
            raise ValueError(
                "Stage boundaries must strictly satisfy "
                "0 < warmup_end < densification_end < compaction_end "
                f"< feature_compression_end < coordinate_compression_end, got {boundaries}."
            )
        if self.densify_interval < 1 or self.prune_interval < 1:
            raise ValueError(
                f"densify_interval ({self.densify_interval}) and prune_interval "
                f"({self.prune_interval}) must be >= 1."
            )
        if not (0.0 <= self.lambda_ssim <= 1.0):
            raise ValueError(f"lambda_ssim must be in [0, 1], got {self.lambda_ssim}.")
        if self.lambda_opacity < 0.0:
            raise ValueError(f"lambda_opacity must be >= 0, got {self.lambda_opacity}.")
        if self.lambda_q < 0.0:
            raise ValueError(f"lambda_q must be >= 0, got {self.lambda_q}.")
        if self.lr_decay_max_steps < 1:
            raise ValueError(
                f"lr_decay_max_steps must be >= 1, got {self.lr_decay_max_steps}."
            )
        if self.compaction_prune_interval is not None:
            if (
                isinstance(self.compaction_prune_interval, bool)
                or not isinstance(self.compaction_prune_interval, int)
                or self.compaction_prune_interval < 1
            ):
                raise ValueError(
                    "compaction_prune_interval must be None or an int >= 1, "
                    f"got {self.compaction_prune_interval!r}."
                )

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "warmup_end": int(self.warmup_end),
            "densification_end": int(self.densification_end),
            "compaction_end": int(self.compaction_end),
            "feature_compression_end": int(self.feature_compression_end),
            "coordinate_compression_end": int(self.coordinate_compression_end),
            "densify_interval": int(self.densify_interval),
            "prune_interval": int(self.prune_interval),
            "lambda_ssim": float(self.lambda_ssim),
            "lambda_opacity": float(self.lambda_opacity),
            "lambda_q": float(self.lambda_q),
            "lr_decay_max_steps": int(self.lr_decay_max_steps),
        }
        if self.compaction_prune_interval is not None:
            out["compaction_prune_interval"] = int(self.compaction_prune_interval)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolStageScheduleConfig":
        raw_cpi = data.get("compaction_prune_interval", None)
        return cls(
            warmup_end=int(data["warmup_end"]),
            densification_end=int(data["densification_end"]),
            compaction_end=int(data["compaction_end"]),
            feature_compression_end=int(data["feature_compression_end"]),
            coordinate_compression_end=int(data["coordinate_compression_end"]),
            densify_interval=int(data["densify_interval"]),
            prune_interval=int(data["prune_interval"]),
            lambda_ssim=float(data["lambda_ssim"]),
            lambda_opacity=float(data["lambda_opacity"]),
            lambda_q=float(data["lambda_q"]),
            lr_decay_max_steps=int(data["lr_decay_max_steps"]),
            compaction_prune_interval=(None if raw_cpi is None else int(raw_cpi)),
        )


@dataclass(frozen=True)
class SmolStageDecision:
    """Resolved feature switches and stage metadata for a specific `global_step`."""

    global_step: int
    stage: Optional[SmolTrainingStage]
    stage_name: str
    stage_start: int
    stage_end: int
    is_completed: bool
    enable_reconstruction_loss: bool
    use_octree_pe: bool
    collect_grad: bool
    collect_opacity: bool
    collect_visibility: bool
    retain_grad: bool
    enable_densification: bool
    enable_pruning: bool
    enable_opacity_reg: bool
    lambda_opacity: float
    enable_feature_compression: bool
    enable_coordinate_compression: bool
    lambda_q: float
    is_stage_implemented_builtin: bool


class SmolCompressionHooks:
    """Reserved interface for Stage 4 (Feature Compression) & Stage 5 (Coordinate Compression).

    Stage 4 & Stage 5 (full NLL attribute quantization & Step 4 Octree Codec integration)
    are intentionally deferred to Step 6. By default, every method refuses silent fallback
    and raises NotImplementedError.
    """

    def supports_feature_compression(self) -> bool:
        return False

    def supports_coordinate_compression(self) -> bool:
        return False

    def on_enter_feature_compression(
        self,
        model: SmolGaussianModel,
        global_step: int,
    ) -> Dict[str, Any]:
        return {}

    def prepare_feature_compression_step(
        self,
        model: SmolGaussianModel,
        global_step: int,
        generator: Optional[torch.Generator] = None,
        compute_stats: bool = True,
    ) -> Any:
        raise NotImplementedError(
            "Stage 4 (FEATURE_COMPRESSION) attribute quantization and NLL loss "
            "are reserved for Step 6 and not yet implemented."
        )

    def compute_feature_rate_loss(
        self,
        model: SmolGaussianModel,
        render_pkg: Dict[str, Any],
        global_step: int,
        lambda_q: float,
        compression_batch: Any = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError(
            "Stage 4 (FEATURE_COMPRESSION) attribute quantization and NLL loss "
            "are reserved for Step 6 and not yet implemented."
        )

    def state_dict(self) -> Dict[str, Any]:
        return {}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        return None

    def prepare_coordinate_compression(
        self,
        model: SmolGaussianModel,
        global_step: int,
    ) -> Dict[str, Any]:
        raise NotImplementedError(
            "Stage 5 (COORDINATE_COMPRESSION) Step 4 Octree Codec training integration "
            "is reserved for Step 6 and not yet implemented."
        )

    def on_enter_coordinate_compression(
        self,
        model: SmolGaussianModel,
        global_step: int,
    ) -> Dict[str, Any]:
        return {}

    def prepare_coordinate_compression_step(
        self,
        model: SmolGaussianModel,
        global_step: int,
        generator: Optional[torch.Generator] = None,
        compute_stats: bool = True,
    ) -> Any:
        raise NotImplementedError(
            "Stage 5 (COORDINATE_COMPRESSION) Step 4 Octree Codec training integration "
            "is reserved for Step 6 and not yet implemented."
        )

    def compute_coordinate_rate_loss(
        self,
        model: SmolGaussianModel,
        render_pkg: Dict[str, Any],
        global_step: int,
        lambda_q: float,
        compression_batch: Any = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError(
            "Stage 5 (COORDINATE_COMPRESSION) joint geometry & NLL rate loss "
            "is reserved for Step 6 and not yet implemented."
        )


class SmolStageScheduler:
    """Five-stage controller tracking `global_step` semantics, switches, and ADC events."""

    def __init__(
        self,
        config: Optional[SmolStageScheduleConfig] = None,
        compression_hooks: Optional[SmolCompressionHooks] = None,
    ) -> None:
        self.config = config if config is not None else SmolStageScheduleConfig()
        self.compression_hooks = (
            compression_hooks if compression_hooks is not None else SmolCompressionHooks()
        )
        self.last_densify_completed_step: int = -1
        self.last_prune_completed_step: int = -1
        self.densify_event_count: int = 0
        self.prune_event_count: int = 0
        self.window_start_step: int = 0
        self.entered_stages: List[str] = []
        self.stage_transitions: List[Dict[str, Any]] = []

    def get_stage_info(self, global_step: int) -> SmolStageDecision:
        """Map completed-iteration `global_step` to next-iteration stage and feature switches."""
        if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
            raise ValueError(f"global_step must be a non-negative integer, got {global_step!r}.")

        c = self.config
        if global_step < c.warmup_end:
            return SmolStageDecision(
                global_step=global_step,
                stage=SmolTrainingStage.WARMUP,
                stage_name=SmolTrainingStage.WARMUP.value,
                stage_start=0,
                stage_end=c.warmup_end,
                is_completed=False,
                enable_reconstruction_loss=True,
                use_octree_pe=True,
                collect_grad=False,
                collect_opacity=False,
                collect_visibility=False,
                retain_grad=False,
                enable_densification=False,
                enable_pruning=False,
                enable_opacity_reg=False,
                lambda_opacity=0.0,
                enable_feature_compression=False,
                enable_coordinate_compression=False,
                lambda_q=0.0,
                is_stage_implemented_builtin=True,
            )
        if global_step < c.densification_end:
            return SmolStageDecision(
                global_step=global_step,
                stage=SmolTrainingStage.DENSIFICATION,
                stage_name=SmolTrainingStage.DENSIFICATION.value,
                stage_start=c.warmup_end,
                stage_end=c.densification_end,
                is_completed=False,
                enable_reconstruction_loss=True,
                use_octree_pe=True,
                collect_grad=True,
                collect_opacity=True,
                collect_visibility=True,
                retain_grad=True,
                enable_densification=True,
                enable_pruning=True,
                enable_opacity_reg=False,
                lambda_opacity=0.0,
                enable_feature_compression=False,
                enable_coordinate_compression=False,
                lambda_q=0.0,
                is_stage_implemented_builtin=True,
            )
        if global_step < c.compaction_end:
            return SmolStageDecision(
                global_step=global_step,
                stage=SmolTrainingStage.COMPACTION,
                stage_name=SmolTrainingStage.COMPACTION.value,
                stage_start=c.densification_end,
                stage_end=c.compaction_end,
                is_completed=False,
                enable_reconstruction_loss=True,
                use_octree_pe=True,
                collect_grad=False,
                collect_opacity=True,
                collect_visibility=True,
                retain_grad=False,
                enable_densification=False,
                enable_pruning=True,
                enable_opacity_reg=True,
                lambda_opacity=float(c.lambda_opacity),
                enable_feature_compression=False,
                enable_coordinate_compression=False,
                lambda_q=0.0,
                is_stage_implemented_builtin=True,
            )
        if global_step < c.feature_compression_end:
            return SmolStageDecision(
                global_step=global_step,
                stage=SmolTrainingStage.FEATURE_COMPRESSION,
                stage_name=SmolTrainingStage.FEATURE_COMPRESSION.value,
                stage_start=c.compaction_end,
                stage_end=c.feature_compression_end,
                is_completed=False,
                enable_reconstruction_loss=True,
                use_octree_pe=True,
                collect_grad=False,
                collect_opacity=False,
                collect_visibility=False,
                retain_grad=False,
                enable_densification=False,
                enable_pruning=False,
                enable_opacity_reg=False,
                lambda_opacity=0.0,
                enable_feature_compression=True,
                enable_coordinate_compression=False,
                lambda_q=float(c.lambda_q),
                is_stage_implemented_builtin=False,
            )
        if global_step < c.coordinate_compression_end:
            return SmolStageDecision(
                global_step=global_step,
                stage=SmolTrainingStage.COORDINATE_COMPRESSION,
                stage_name=SmolTrainingStage.COORDINATE_COMPRESSION.value,
                stage_start=c.feature_compression_end,
                stage_end=c.coordinate_compression_end,
                is_completed=False,
                enable_reconstruction_loss=True,
                use_octree_pe=True,
                collect_grad=False,
                collect_opacity=False,
                collect_visibility=False,
                retain_grad=False,
                enable_densification=False,
                enable_pruning=False,
                enable_opacity_reg=False,
                lambda_opacity=0.0,
                enable_feature_compression=False,
                enable_coordinate_compression=True,
                lambda_q=float(c.lambda_q),
                is_stage_implemented_builtin=False,
            )

        return SmolStageDecision(
            global_step=global_step,
            stage=None,
            stage_name="COMPLETED",
            stage_start=c.coordinate_compression_end,
            stage_end=c.coordinate_compression_end,
            is_completed=True,
            enable_reconstruction_loss=False,
            use_octree_pe=True,
            collect_grad=False,
            collect_opacity=False,
            collect_visibility=False,
            retain_grad=False,
            enable_densification=False,
            enable_pruning=False,
            enable_opacity_reg=False,
            lambda_opacity=0.0,
            enable_feature_compression=False,
            enable_coordinate_compression=False,
            lambda_q=0.0,
            is_stage_implemented_builtin=False,
        )

    def validate_step_runnable(self, global_step: int) -> SmolStageDecision:
        """Verify `global_step` is runnable; never silently skip unimplemented compression stages."""
        decision = self.get_stage_info(global_step)
        if decision.is_completed:
            raise RuntimeError(
                f"Training schedule already completed at global_step={global_step} "
                f"(max={self.config.coordinate_compression_end})."
            )
        if (
            decision.stage == SmolTrainingStage.FEATURE_COMPRESSION
            and not self.compression_hooks.supports_feature_compression()
        ):
            raise NotImplementedError(
                f"Cannot execute step {global_step} in Stage 4 (FEATURE_COMPRESSION): "
                "attribute quantization and NLL rate loss are not implemented in Step 5.7 "
                "(requires Step 6 SmolCompressionHooks implementation)."
            )
        if (
            decision.stage == SmolTrainingStage.COORDINATE_COMPRESSION
            and not self.compression_hooks.supports_coordinate_compression()
        ):
            raise NotImplementedError(
                f"Cannot execute step {global_step} in Stage 5 (COORDINATE_COMPRESSION): "
                "Octree Codec joint compression finetuning is not implemented in Step 5.7 "
                "(requires Step 6 SmolCompressionHooks implementation)."
            )
        return decision

    def validate_runnable_range(self, start_step: int, end_step: int) -> None:
        """Upfront validation ensuring `[start_step, end_step)` does not touch blocked stages."""
        if end_step < start_step:
            raise ValueError(
                f"end_step ({end_step}) cannot be less than start_step ({start_step})."
            )
        if end_step == start_step:
            return
        check_points = {start_step, end_step - 1}
        for boundary in (
            self.config.warmup_end,
            self.config.densification_end,
            self.config.compaction_end,
            self.config.feature_compression_end,
            self.config.coordinate_compression_end,
        ):
            if start_step <= boundary < end_step:
                check_points.add(boundary)
        for step in sorted(check_points):
            self.validate_step_runnable(step)

    def evaluate_adc_events(
        self,
        decision: SmolStageDecision,
        completed_step: int,
    ) -> Dict[str, bool]:
        """Determine whether densification and/or pruning fire after `completed_step`."""
        expected_completed = decision.global_step + 1
        if completed_step != expected_completed:
            raise ValueError(
                f"completed_step ({completed_step}) must equal decision.global_step + 1 "
                f"({expected_completed})."
            )

        elapsed_densify = completed_step - self.config.warmup_end
        should_densify = (
            decision.enable_densification
            and elapsed_densify > 0
            and (elapsed_densify % self.config.densify_interval == 0)
            and (completed_step > self.last_densify_completed_step)
        )

        elapsed_in_stage = completed_step - decision.stage_start
        active_prune_interval = (
            int(self.config.compaction_prune_interval)
            if (
                decision.stage == SmolTrainingStage.COMPACTION
                and self.config.compaction_prune_interval is not None
            )
            else int(self.config.prune_interval)
        )
        should_prune = (
            decision.enable_pruning
            and elapsed_in_stage > 0
            and (elapsed_in_stage % active_prune_interval == 0)
            and (completed_step > self.last_prune_completed_step)
        )

        return {
            "should_densify": bool(should_densify),
            "should_prune": bool(should_prune),
        }

    def record_stage_entry_if_new(self, decision: SmolStageDecision) -> bool:
        """Record first-time entry into `decision.stage_name`; returns True iff newly entered."""
        if decision.stage_name in self.entered_stages:
            return False
        prev_stage = self.entered_stages[-1] if self.entered_stages else None
        self.entered_stages.append(decision.stage_name)
        self.stage_transitions.append(
            {
                "global_step": int(decision.global_step),
                "from_stage": prev_stage,
                "to_stage": decision.stage_name,
            }
        )
        return True

    def mark_adc_executed(
        self,
        completed_step: int,
        did_densify: bool,
        did_prune: bool,
        reset_window: bool,
    ) -> None:
        if did_densify:
            self.last_densify_completed_step = int(completed_step)
            self.densify_event_count += 1
        if did_prune:
            self.last_prune_completed_step = int(completed_step)
            self.prune_event_count += 1
        if reset_window:
            self.window_start_step = int(completed_step)

    def expected_eq9_lr(
        self,
        lr_init: float,
        lr_end: float,
        global_step: int,
        max_steps: Optional[int] = None,
    ) -> float:
        """Compute exact Eq. (9) exponential learning rate without resetting per stage."""
        horizon = self.config.lr_decay_max_steps if max_steps is None else int(max_steps)
        t = min(max(float(global_step) / float(horizon), 0.0), 1.0)
        return float(math.exp((1.0 - t) * math.log(lr_init) + t * math.log(lr_end)))

    def state_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "last_densify_completed_step": int(self.last_densify_completed_step),
            "last_prune_completed_step": int(self.last_prune_completed_step),
            "densify_event_count": int(self.densify_event_count),
            "prune_event_count": int(self.prune_event_count),
            "window_start_step": int(self.window_start_step),
            "entered_stages": list(self.entered_stages),
            "stage_transitions": [dict(t) for t in self.stage_transitions],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if "config" in state:
            self.config = SmolStageScheduleConfig.from_dict(state["config"])
        self.last_densify_completed_step = int(state["last_densify_completed_step"])
        self.last_prune_completed_step = int(state["last_prune_completed_step"])
        self.densify_event_count = int(state["densify_event_count"])
        self.prune_event_count = int(state["prune_event_count"])
        self.window_start_step = int(state["window_start_step"])
        self.entered_stages = list(state["entered_stages"])
        self.stage_transitions = [dict(t) for t in state["stage_transitions"]]


class SmolCameraSampler:
    """Deterministic, checkpointable epoch-shuffled training camera sampler."""

    def __init__(self, num_cameras: int, seed: int = 0) -> None:
        if num_cameras < 1:
            raise ValueError(f"num_cameras must be >= 1, got {num_cameras}")
        self.num_cameras = int(num_cameras)
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self.epoch = 0
        self.order: List[int] = list(range(self.num_cameras))
        self._rng.shuffle(self.order)
        self.cursor = 0

    def next_index(self) -> int:
        if self.cursor >= len(self.order):
            self.epoch += 1
            self.order = list(range(self.num_cameras))
            self._rng.shuffle(self.order)
            self.cursor = 0
        idx = self.order[self.cursor]
        self.cursor += 1
        return idx

    def state_dict(self) -> Dict[str, Any]:
        return {
            "num_cameras": int(self.num_cameras),
            "seed": int(self.seed),
            "epoch": int(self.epoch),
            "order": list(self.order),
            "cursor": int(self.cursor),
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if int(state["num_cameras"]) != self.num_cameras:
            raise ValueError(
                f"Camera count mismatch on restore: checkpoint has {state['num_cameras']}, "
                f"trainer has {self.num_cameras}."
            )
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.order = [int(x) for x in state["order"]]
        self.cursor = int(state["cursor"])
        self._rng.setstate(state["rng_state"])


@dataclass
class SmolTrainerConfig:
    """Complete stage trainer configuration bundling schedule, ADC, and runtime flags."""

    schedule: SmolStageScheduleConfig = field(default_factory=SmolStageScheduleConfig)
    densify: SmolDensificationConfig = field(default_factory=SmolDensificationConfig)
    prune: SmolPruningConfig = field(default_factory=SmolPruningConfig)
    opacity_reg: SmolOpacityRegularizationConfig = field(
        default_factory=SmolOpacityRegularizationConfig
    )
    use_prefilter: bool = True
    grad_space: str = "viewspace"
    bg_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    seed: int = 0
    require_octree_pe: bool = True
    # Project log-space scaling controllers after each step. Generous FP32 exp() tail
    # guard: exp(5.0) ~= 148.4 preserves >99.98% of unbounded outdoor splats while
    # preventing runaway overflow.
    log_scale_min: float = -12.0
    log_scale_max: float = 5.0
    log_scale_max_aspect: float = 0.0
    grad_clip_norm: float = 0.0
    mlp_grad_clip_norm: float = 0.0
    skip_nonfinite_grad: bool = False
    grad_spike_skip_norm: float = 0.0
    compaction_opacity_avg_mode: Optional[str] = None
    compaction_opacity_threshold: Optional[float] = None
    canonicalize_at_step: Optional[int] = None
    canonicalize_distill_steps: int = 800
    canonicalize_rotation_mode: str = "canonical_qw_max"
    scale_order_lambda: float = 0.0
    scale_order_start_step: int = 500
    scale_order_ramp_steps: int = 2000
    depth_compact: SmolDepthCompactnessConfig = field(
        default_factory=SmolDepthCompactnessConfig
    )
    stage3_d1_prune: SmolStage3D1PruningConfig = field(
        default_factory=SmolStage3D1PruningConfig
    )
    stage2_d1_start_step: int = 2000
    stage2_d1_interval: int = 1500
    stage2_d1_stop_step: int = 12500
    stage2_d1_prune: SmolStage3D1PruningConfig = field(
        default_factory=lambda: SmolStage3D1PruningConfig(
            mode="d_l1_abs",
            threshold=2e-8,
            max_round_prune_frac=0.35,
            stop_step=12500,
        )
    )

    def __post_init__(self) -> None:
        if int(self.stage2_d1_interval) < 0:
            raise ValueError(f"stage2_d1_interval must be >= 0, got {self.stage2_d1_interval}.")
        if int(self.stage2_d1_start_step) < 0:
            raise ValueError(f"stage2_d1_start_step must be >= 0, got {self.stage2_d1_start_step}.")
        if int(self.stage2_d1_stop_step) < 0:
            raise ValueError(f"stage2_d1_stop_step must be >= 0, got {self.stage2_d1_stop_step}.")
        if not math.isfinite(float(self.scale_order_lambda)) or float(self.scale_order_lambda) < 0.0:
            raise ValueError(
                f"scale_order_lambda must be finite and >= 0.0, got {self.scale_order_lambda}."
            )
        if int(self.scale_order_start_step) < 0:
            raise ValueError(
                f"scale_order_start_step must be >= 0, got {self.scale_order_start_step}."
            )
        if int(self.scale_order_ramp_steps) < 0:
            raise ValueError(
                f"scale_order_ramp_steps must be >= 0, got {self.scale_order_ramp_steps}."
            )
        if self.canonicalize_at_step is not None and int(self.canonicalize_at_step) < 0:
            raise ValueError(
                f"canonicalize_at_step must be None or >= 0, got {self.canonicalize_at_step}."
            )
        if int(self.canonicalize_distill_steps) < 0:
            raise ValueError(
                f"canonicalize_distill_steps must be >= 0, got {self.canonicalize_distill_steps}."
            )
        if str(self.canonicalize_rotation_mode) not in SUPPORTED_ROTATION_CANON_MODES:
            raise ValueError(
                f"Unsupported canonicalize_rotation_mode {self.canonicalize_rotation_mode!r}; "
                f"expected one of {SUPPORTED_ROTATION_CANON_MODES}."
            )
        if self.compaction_opacity_avg_mode is not None and self.compaction_opacity_avg_mode not in (
            "visible",
            "window_steps",
        ):
            raise ValueError(
                "compaction_opacity_avg_mode must be None, 'visible', or 'window_steps', "
                f"got {self.compaction_opacity_avg_mode!r}."
            )
        if self.compaction_opacity_threshold is not None and (
            not math.isfinite(float(self.compaction_opacity_threshold))
            or float(self.compaction_opacity_threshold) < 0.0
        ):
            raise ValueError(
                "compaction_opacity_threshold must be None or finite >= 0.0, "
                f"got {self.compaction_opacity_threshold!r}."
            )
        if not math.isfinite(float(self.log_scale_max_aspect)) or float(self.log_scale_max_aspect) < 0.0:
            raise ValueError(
                f"log_scale_max_aspect must be finite and >= 0.0, got {self.log_scale_max_aspect}."
            )
        if not math.isfinite(float(self.mlp_grad_clip_norm)) or float(self.mlp_grad_clip_norm) < 0.0:
            raise ValueError(
                f"mlp_grad_clip_norm must be finite and >= 0.0, got {self.mlp_grad_clip_norm}."
            )
        if not math.isfinite(float(self.grad_spike_skip_norm)) or float(self.grad_spike_skip_norm) < 0.0:
            raise ValueError(
                f"grad_spike_skip_norm must be finite and >= 0.0, got {self.grad_spike_skip_norm}."
            )


class SmolStageTrainer:
    """Safe stage-wise training orchestrator for Stages 1-3 (up to 20,000 steps)."""

    STAGE_CHECKPOINT_FORMAT = "smol_gs_stage_checkpoint"
    STAGE_CHECKPOINT_VERSION = 1

    def __init__(
        self,
        model: SmolGaussianModel,
        train_cameras: List[Any],
        pipe: Any,
        config: Optional[SmolTrainerConfig] = None,
        compression_hooks: Optional[SmolCompressionHooks] = None,
    ) -> None:
        if model.optimizer is None:
            raise RuntimeError("SmolGaussianModel.training_setup() must be called before SmolStageTrainer.")
        if len(train_cameras) < 1:
            raise ValueError("train_cameras must contain at least one camera.")

        self.model = model
        self.train_cameras = list(train_cameras)
        self.pipe = pipe
        self.config = config if config is not None else SmolTrainerConfig()

        if self.config.require_octree_pe:
            mode = normalize_pos_encoding_mode(model.pos_encoding_mode)
            if mode != "octree_code":
                raise ValueError(
                    "SmolStageTrainer requires real Morton octree positional encoding "
                    f"('octree_code'), got {mode!r}."
                )

        self.scheduler = SmolStageScheduler(
            config=self.config.schedule,
            compression_hooks=compression_hooks,
        )
        self.camera_sampler = SmolCameraSampler(
            num_cameras=len(self.train_cameras),
            seed=self.config.seed,
        )
        self.densify_generator = torch.Generator(device=model.device).manual_seed(
            self.config.seed + 2026
        )
        self.quant_generator = torch.Generator(device=model.device).manual_seed(
            self.config.seed + 6067
        )
        self.bg_color = torch.tensor(
            self.config.bg_color, dtype=torch.float32, device=model.device
        )
        self.global_step: int = 0
        self.history: List[Dict[str, Any]] = []

    def ensure_feature_compression_initialized(self) -> Dict[str, Any]:
        """Validate Stage 4 hook availability and ensure Hash Grid + MLP_h are attached."""
        decision = self.scheduler.validate_step_runnable(self.global_step)
        if decision.stage != SmolTrainingStage.FEATURE_COMPRESSION:
            raise RuntimeError(
                f"Expected FEATURE_COMPRESSION stage at global_step={self.global_step}, "
                f"got {decision.stage_name}."
            )
        return self.scheduler.compression_hooks.on_enter_feature_compression(
            self.model, self.global_step
        )

    def ensure_coordinate_compression_initialized(self) -> Dict[str, Any]:
        """Validate Stage 5 hook availability and commit coordinate quantization idempotently."""
        decision = self.scheduler.validate_step_runnable(self.global_step)
        if decision.stage != SmolTrainingStage.COORDINATE_COMPRESSION:
            raise RuntimeError(
                f"Expected COORDINATE_COMPRESSION stage at global_step={self.global_step}, "
                f"got {decision.stage_name}."
            )
        return self.scheduler.compression_hooks.on_enter_coordinate_compression(
            self.model, self.global_step
        )

    def _handle_stage_transition(self, decision: SmolStageDecision) -> bool:
        """Perform clean stage-entry initialization once per stage boundary."""
        is_new_entry = self.scheduler.record_stage_entry_if_new(decision)
        if not is_new_entry:
            if decision.stage == SmolTrainingStage.FEATURE_COMPRESSION:
                self.scheduler.compression_hooks.on_enter_feature_compression(
                    self.model, decision.global_step
                )
            elif decision.stage == SmolTrainingStage.COORDINATE_COMPRESSION:
                self.scheduler.compression_hooks.on_enter_coordinate_compression(
                    self.model, decision.global_step
                )
            return False

        if decision.stage == SmolTrainingStage.WARMUP:
            self.scheduler.window_start_step = int(decision.global_step)
        elif decision.stage == SmolTrainingStage.DENSIFICATION:
            self.model.reset_adc_window_statistics(
                reset_grad=True,
                reset_opacity=True,
                reset_visibility_window=True,
            )
            self.scheduler.window_start_step = int(decision.global_step)
        elif decision.stage == SmolTrainingStage.COMPACTION:
            # Clear gradient accumulators on leaving Densification; keep persistent
            # visibility/lifecycle and accumulated opacity window intact for Compaction.
            self.model.reset_adc_window_statistics(
                reset_grad=True,
                reset_opacity=False,
                reset_visibility_window=False,
            )
            self.scheduler.window_start_step = int(decision.global_step)
        elif decision.stage == SmolTrainingStage.FEATURE_COMPRESSION:
            self.scheduler.compression_hooks.on_enter_feature_compression(
                self.model, decision.global_step
            )
            self.scheduler.window_start_step = int(decision.global_step)
        elif decision.stage == SmolTrainingStage.COORDINATE_COMPRESSION:
            self.scheduler.compression_hooks.on_enter_coordinate_compression(
                self.model, decision.global_step
            )
            self.scheduler.window_start_step = int(decision.global_step)
        return True

    @staticmethod
    def _module_grad_norm(module: Optional[torch.nn.Module]) -> Optional[float]:
        if module is None:
            return None
        total_sq = 0.0
        found = False
        for param in module.parameters():
            if param.grad is not None:
                found = True
                g = float(param.grad.detach().float().norm().item())
                total_sq += g * g
        return float(math.sqrt(total_sq)) if found else 0.0

    def run_single_iteration(self, collect_compression_metrics: bool = True) -> Dict[str, Any]:
        """Execute one iteration strictly following safe ordering A -> L."""
        t_iter0 = time.perf_counter()
        cfg = self.config
        sched_cfg = cfg.schedule

        # A. Resolve stage from completed-iteration `global_step` and handle stage entry.
        step_idx = self.global_step
        decision = self.scheduler.validate_step_runnable(step_idx)
        entered_new_stage = self._handle_stage_transition(decision)

        # B. Update learning rates via global Eq. (9) over 30k horizon (local clock for hash/mlp_h).
        lrs = self.model.update_learning_rate(step_idx)

        # C. Sample next training camera.
        cam_idx = self.camera_sampler.next_index()
        cam = self.train_cameras[cam_idx]

        # D. Forward render (using quantized feature & log-scale proxies when in Stage 4 or Stage 5).
        compression_active = (
            decision.enable_feature_compression or decision.enable_coordinate_compression
        )
        comp_batch = None
        if decision.enable_coordinate_compression:
            comp_batch = self.scheduler.compression_hooks.prepare_coordinate_compression_step(
                self.model,
                step_idx,
                generator=self.quant_generator,
                compute_stats=collect_compression_metrics,
            )
            override_feature = comp_batch.quantized_feature
            override_scaling = comp_batch.effective_scaling_controller
            override_rotation = comp_batch.quantized_rotation
        elif decision.enable_feature_compression:
            comp_batch = self.scheduler.compression_hooks.prepare_feature_compression_step(
                self.model,
                step_idx,
                generator=self.quant_generator,
                compute_stats=collect_compression_metrics,
            )
            override_feature = comp_batch.quantized_feature
            override_scaling = comp_batch.effective_scaling_controller
            override_rotation = comp_batch.quantized_rotation
        else:
            override_feature = None
            override_scaling = None
            override_rotation = None

        need_octree_reuse = decision.enable_opacity_reg and (
            normalize_pos_encoding_mode(self.model.pos_encoding_mode) == "octree_code"
        )
        render_pkg = render_smol(
            viewpoint_camera=cam,
            pc=self.model,
            pipe=self.pipe,
            bg_color=self.bg_color,
            use_prefilter=cfg.use_prefilter,
            retain_grad=decision.retain_grad,
            return_octree_code=need_octree_reuse,
            override_feature=override_feature,
            override_scaling_controller=override_scaling,
            override_rotation=override_rotation,
        )

        # E. Compute stage-specific loss.
        effective_opa_cfg = SmolOpacityRegularizationConfig(
            lambda_opacity=decision.lambda_opacity,
            chunk_size=cfg.opacity_reg.chunk_size,
            use_checkpoint=cfg.opacity_reg.use_checkpoint,
            mode=cfg.opacity_reg.mode,
            detach_shared_mlps=bool(cfg.opacity_reg.detach_shared_mlps),
            penalty=str(cfg.opacity_reg.penalty),
            cap_tau=float(cfg.opacity_reg.cap_tau),
        )
        gt_img = cam.original_image.to(render_pkg["render"].device)
        eff_depth_lam = cfg.depth_compact.effective_lambda(step_idx)
        depth_compact_info: Optional[Dict[str, Any]] = None
        if eff_depth_lam > 0.0 and int(render_pkg.get("num_rendered", 0)) > 0:
            depth_compact_info = compute_ray_depth_compactness_loss(
                viewpoint_camera=cam,
                means3d=render_pkg["means3D"],
                opacity=render_pkg["opacity"],
                scales=render_pkg["scales"],
                rotations=render_pkg["rotations"],
                gt_image=gt_img,
                pipe=self.pipe,
                config=cfg.depth_compact,
                effective_lambda=eff_depth_lam,
            )

        if (
            decision.enable_opacity_reg
            and effective_opa_cfg.detach_shared_mlps
            and not compression_active
        ):
            recon_cfg = SmolLossConfig(
                lambda_ssim=sched_cfg.lambda_ssim,
                enable_opacity_reg=False,
            )
            loss_dict = compute_smol_training_loss(
                rendered_image=render_pkg["render"],
                gt_image=gt_img,
                model=self.model,
                viewpoint_camera=cam,
                render_pkg=render_pkg,
                config=recon_cfg,
            )
            recon_plus_depth = loss_dict["recon_loss"]
            if depth_compact_info is not None:
                recon_plus_depth = recon_plus_depth + depth_compact_info["weighted_depth_var_loss"]
            recon_plus_depth.backward()

            octree_code = render_pkg.get("octree_code", None)
            if octree_code is not None:
                octree_code = octree_code.detach()
            saved_req_grad = [
                (p, bool(p.requires_grad))
                for mod in (self.model.mlp_opacity, self.model.mlp_oct)
                for p in mod.parameters()
            ]
            try:
                for p, _ in saved_req_grad:
                    p.requires_grad_(False)
                opa_reg_info = compute_opacity_regularization(
                    model=self.model,
                    viewpoint_camera=cam,
                    render_pkg=None,
                    config=effective_opa_cfg,
                    octree_code=octree_code,
                )
                opa_reg_info["weighted_opacity_loss"].backward()
            finally:
                for p, orig_req in saved_req_grad:
                    p.requires_grad_(orig_req)

            loss_dict["opacity_loss"] = opa_reg_info["opacity_loss"]
            loss_dict["weighted_opacity_loss"] = opa_reg_info["weighted_opacity_loss"]
            loss_dict["opacity_reg_info"] = opa_reg_info
            total_loss = (
                recon_plus_depth.detach()
                + opa_reg_info["weighted_opacity_loss"].detach()
            )
            rate_info = None
        else:
            loss_cfg = SmolLossConfig(
                lambda_ssim=sched_cfg.lambda_ssim,
                enable_opacity_reg=decision.enable_opacity_reg,
                opacity_reg=effective_opa_cfg,
            )
            loss_dict = compute_smol_training_loss(
                rendered_image=render_pkg["render"],
                gt_image=gt_img,
                model=self.model,
                viewpoint_camera=cam,
                render_pkg=render_pkg,
                config=loss_cfg,
            )

            rate_info = None
            if decision.enable_coordinate_compression:
                rate_info = self.scheduler.compression_hooks.compute_coordinate_rate_loss(
                    model=self.model,
                    render_pkg=render_pkg,
                    global_step=step_idx,
                    lambda_q=decision.lambda_q,
                    compression_batch=comp_batch,
                )
                total_loss = loss_dict["recon_loss"] + rate_info["weighted_rate_loss"]
            elif decision.enable_feature_compression:
                rate_info = self.scheduler.compression_hooks.compute_feature_rate_loss(
                    model=self.model,
                    render_pkg=render_pkg,
                    global_step=step_idx,
                    lambda_q=decision.lambda_q,
                    compression_batch=comp_batch,
                )
                total_loss = loss_dict["recon_loss"] + rate_info["weighted_rate_loss"]
            else:
                total_loss = loss_dict["total_loss"]

            if depth_compact_info is not None:
                total_loss = total_loss + depth_compact_info["weighted_depth_var_loss"]

            # Smooth soft ordering regularizer on direct (log s1, log s2, log s3), restricted to
            # currently visible Gaussians so dL_order always co-acts with dL_render (allowing MLP_r
            # to co-rotate smoothly instead of blindly squashing invisible ellipsoids).
            if (
                float(cfg.scale_order_lambda) > 0.0
                and getattr(self.model, "scale_param_mode", "unordered_log") == "unordered_log"
                and step_idx >= int(cfg.scale_order_start_step)
            ):
                ramp = int(cfg.scale_order_ramp_steps)
                if ramp > 0:
                    frac = min(1.0, float(step_idx - int(cfg.scale_order_start_step) + 1) / float(ramp))
                else:
                    frac = 1.0
                eff_order_lambda = float(cfg.scale_order_lambda) * frac
                r2a = render_pkg.get("rendered_to_abstract_idx")
                vfilt = render_pkg.get("visibility_filter")
                if r2a is not None and vfilt is not None and bool(vfilt.any().item()):
                    vis_idx = r2a.detach()[vfilt.detach()].to(
                        device=self.model._scaling_controller.device, dtype=torch.long
                    )
                    raw_u = self.model._scaling_controller[vis_idx]
                    v12 = torch.relu(raw_u[:, 1] - raw_u[:, 0])
                    v23 = torch.relu(raw_u[:, 2] - raw_u[:, 1])
                    order_loss = eff_order_lambda * (v12.square().sum() + v23.square().sum())
                    total_loss = total_loss + order_loss

            # F. Backward pass.
            total_loss.backward()

        hash_grad_norm: Optional[float] = None
        mlp_h_grad_norm: Optional[float] = None
        if compression_active and collect_compression_metrics:
            ctx = self.model.entropy_context
            hash_grad_norm = self._module_grad_norm(ctx.hash_grid if ctx is not None else None)
            mlp_h_grad_norm = self._module_grad_norm(ctx.mlp_h if ctx is not None else None)

        # G-H. Guard against non-finite grads / extreme spikes, then update ADC stats & Adam.
        skipped_nonfinite_grad = False
        skipped_grad_spike = False
        grad_clipped_groups = 0
        if bool(cfg.skip_nonfinite_grad):
            offending_groups: List[str] = []
            # Single batched GPU reduction to avoid ~15 per-param .item() CUDA syncs every step.
            finite_flags = [
                torch.isfinite(param.grad).all()
                for group in self.model.optimizer.param_groups
                for param in group["params"]
                if param.grad is not None
            ]
            if decision.collect_grad:
                vs_pts = render_pkg.get("viewspace_points")
                if vs_pts is not None and torch.is_tensor(vs_pts) and vs_pts.grad is not None:
                    finite_flags.append(torch.isfinite(vs_pts.grad).all())
            all_finite = True if not finite_flags else bool(torch.stack(finite_flags).all().item())
            if not all_finite:
                for group in self.model.optimizer.param_groups:
                    gname = str(group.get("name", "unknown"))
                    for param in group["params"]:
                        if param.grad is not None and not bool(torch.isfinite(param.grad).all().item()):
                            offending_groups.append(gname)
                            break
                if decision.collect_grad:
                    vs_pts = render_pkg.get("viewspace_points")
                    if (
                        vs_pts is not None
                        and torch.is_tensor(vs_pts)
                        and vs_pts.grad is not None
                        and not bool(torch.isfinite(vs_pts.grad).all().item())
                    ):
                        offending_groups.append("viewspace_points")
            if offending_groups:
                skipped_nonfinite_grad = True
                warnings.warn(
                    f"[NONFINITE_GRAD_SKIP] Skipping optimizer.step & ADC stats at global_step={step_idx} "
                    f"due to non-finite gradients in groups={sorted(set(offending_groups))}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        spike_skip_max = float(cfg.grad_spike_skip_norm)
        if (
            not skipped_nonfinite_grad
            and spike_skip_max > 0.0
            and step_idx >= int(sched_cfg.warmup_end)
        ):
            spike_group = None
            spike_norm = 0.0
            for group in self.model.optimizer.param_groups:
                grads = [p.grad.detach() for p in group["params"] if p.grad is not None]
                if not grads:
                    continue
                group_norm = float(
                    torch.linalg.vector_norm(
                        torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])
                    ).item()
                )
                if not math.isfinite(group_norm) or group_norm > spike_skip_max:
                    if spike_group is None or not math.isfinite(group_norm) or group_norm > spike_norm:
                        spike_group = str(group.get("name", "unknown"))
                        spike_norm = group_norm
            if spike_group is not None:
                skipped_grad_spike = True
                warnings.warn(
                    f"[GRAD_SPIKE_SKIP] Skipping optimizer.step & ADC stats at global_step={step_idx} "
                    f"due to group={spike_group} unclipped_grad_norm={spike_norm:.4f} > {spike_skip_max:.4f}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if not skipped_nonfinite_grad and not skipped_grad_spike:
            default_clip_max = float(cfg.grad_clip_norm)
            mlp_clip_max = float(cfg.mlp_grad_clip_norm)
            if default_clip_max > 0.0 or mlp_clip_max > 0.0:
                for group in self.model.optimizer.param_groups:
                    group_name = str(group.get("name", ""))
                    clip_max = (
                        mlp_clip_max
                        if (mlp_clip_max > 0.0 and group_name.startswith("mlp_"))
                        else default_clip_max
                    )
                    if clip_max <= 0.0:
                        continue
                    g_params = [p for p in group["params"] if p.grad is not None]
                    if g_params:
                        total_norm = torch.nn.utils.clip_grad_norm_(g_params, max_norm=clip_max)
                        if collect_compression_metrics and float(total_norm) > clip_max:
                            grad_clipped_groups += 1

            if decision.collect_grad or decision.collect_opacity:
                self.model.update_gaussian_statistics(
                    render_pkg,
                    iteration=step_idx,
                    collect_grad=decision.collect_grad,
                    collect_opacity=decision.collect_opacity,
                    grad_space=cfg.grad_space,
                )

            self.model.optimizer.step()

        # I. Clear grads & drop autograd graph references BEFORE structural mutations.
        self.model.optimizer.zero_grad(set_to_none=True)
        n_clamped_scales = self.model.project_log_scaling_controller(
            min_log=float(cfg.log_scale_min),
            max_log=float(cfg.log_scale_max),
            max_log_aspect=float(cfg.log_scale_max_aspect),
        )

        train_psnr_val: Optional[float] = None
        if collect_compression_metrics:
            with torch.no_grad():
                r_clamped = torch.clamp(render_pkg["render"], 0.0, 1.0)
                g_clamped = torch.clamp(gt_img, 0.0, 1.0)
                train_psnr_val = float(
                    psnr(r_clamped.unsqueeze(0), g_clamped.unsqueeze(0)).mean().item()
                )

        if not collect_compression_metrics:
            loss_scalars: Dict[str, Any] = {
                "rate_unit": "bits/splat",
            }
        else:
            loss_scalars = {
                "total_loss": float(total_loss.detach().item()),
                "recon_loss": float(loss_dict["recon_loss"].detach().item()),
                "l1_loss": float(loss_dict["l1_loss"].detach().item()),
                "ssim": float(loss_dict["ssim"].detach().item()),
                "ssim_loss": float(loss_dict["ssim_loss"].detach().item()),
                "train_psnr": train_psnr_val,
                "opacity_loss": (
                    float(loss_dict["opacity_loss"].detach().item())
                    if loss_dict["opacity_loss"] is not None
                    else None
                ),
                "weighted_opacity_loss": (
                    float(loss_dict["weighted_opacity_loss"].detach().item())
                    if loss_dict["weighted_opacity_loss"] is not None
                    else None
                ),
                "rate_f": (
                    float(rate_info["rate_f"].detach().item())
                    if rate_info is not None
                    else None
                ),
                "rate_s": (
                    float(rate_info["rate_s"].detach().item())
                    if rate_info is not None
                    else None
                ),
                "rate_r": (
                    float(rate_info["rate_r"].detach().item())
                    if (rate_info is not None and rate_info.get("rate_r") is not None)
                    else None
                ),
                "rate_loss": (
                    float(rate_info["rate_loss"].detach().item())
                    if rate_info is not None
                    else None
                ),
                "weighted_rate_loss": (
                    float(rate_info["weighted_rate_loss"].detach().item())
                    if rate_info is not None
                    else None
                ),
                "rate_unit": "bits/splat",
                "depth_var_loss": (
                    float(depth_compact_info["depth_var_loss"].detach().item())
                    if depth_compact_info is not None
                    else None
                ),
                "weighted_depth_var_loss": (
                    float(depth_compact_info["weighted_depth_var_loss"].detach().item())
                    if depth_compact_info is not None
                    else None
                ),
                "depth_rel_sigma_p50": (
                    float(depth_compact_info["rel_sigma_p50"])
                    if depth_compact_info is not None
                    else None
                ),
            }

        compression_metrics: Optional[Dict[str, Any]] = None
        if compression_active and collect_compression_metrics and rate_info is not None:
            iter_time_ms = (time.perf_counter() - t_iter0) * 1000.0
            mem_alloc_mb = (
                float(torch.cuda.memory_allocated() / (1024.0 * 1024.0))
                if torch.cuda.is_available()
                else 0.0
            )
            mem_peak_mb = (
                float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                if torch.cuda.is_available()
                else 0.0
            )
            compression_metrics = {
                "lower_bound_stats": dict(rate_info.get("lower_bound_stats", {})),
                "hash_grad_norm": hash_grad_norm,
                "mlp_h_grad_norm": mlp_h_grad_norm,
                "iter_time_ms": float(iter_time_ms),
                "gpu_memory_allocated_mb": mem_alloc_mb,
                "gpu_memory_peak_mb": mem_peak_mb,
            }

        del loss_dict, render_pkg, comp_batch, rate_info, depth_compact_info, total_loss

        # J. Execute ADC densification / pruning events strictly after step & zero_grad.
        completed_step = step_idx + 1
        events = self.scheduler.evaluate_adc_events(decision, completed_step)
        did_densify = events["should_densify"]
        did_prune = events["should_prune"]
        adc_event_summary: Dict[str, Any] = {
            "triggered": bool(did_densify or did_prune),
            "did_densify": did_densify,
            "did_prune": did_prune,
            "num_before": int(self.model.num_gaussians),
            "num_after": int(self.model.num_gaussians),
            "num_added": 0,
            "num_pruned": 0,
            "aabb_changed": False,
        }

        window_steps = max(1, int(completed_step) - int(self.scheduler.window_start_step))
        effective_prune_cfg = cfg.prune
        if decision.stage == SmolTrainingStage.COMPACTION:
            prune_overrides: Dict[str, Any] = {}
            if (
                cfg.compaction_opacity_avg_mode is not None
                and cfg.compaction_opacity_avg_mode != cfg.prune.opacity_avg_mode
            ):
                prune_overrides["opacity_avg_mode"] = cfg.compaction_opacity_avg_mode
            if (
                cfg.compaction_opacity_threshold is not None
                and float(cfg.compaction_opacity_threshold) != float(cfg.prune.opacity_threshold)
            ):
                prune_overrides["opacity_threshold"] = float(cfg.compaction_opacity_threshold)
            if prune_overrides:
                effective_prune_cfg = dataclass_replace(cfg.prune, **prune_overrides)

        should_stage2_d1 = (
            decision.stage == SmolTrainingStage.DENSIFICATION
            and int(cfg.stage2_d1_interval) > 0
            and cfg.stage2_d1_prune.enabled
            and int(completed_step) >= int(cfg.stage2_d1_start_step)
            and int(completed_step) < int(cfg.schedule.densification_end)
            and (
                int(cfg.stage2_d1_stop_step) <= 0
                or int(completed_step) <= int(cfg.stage2_d1_stop_step)
            )
            and ((int(completed_step) - int(cfg.stage2_d1_start_step)) % int(cfg.stage2_d1_interval) == 0)
        )

        if should_stage2_d1:
            res_s2 = execute_stage3_d1_pruning(
                model=self.model,
                train_cameras=self.train_cameras,
                pipe=self.pipe,
                bg_color=self.bg_color,
                config=cfg.stage2_d1_prune,
                base_prune_config=effective_prune_cfg,
                use_prefilter=bool(cfg.use_prefilter),
                completed_step=completed_step,
                reset_opacity_stats=True,
                reset_visibility_window=True,
            )
            self.model.reset_adc_window_statistics(
                reset_grad=True,
                reset_opacity=False,
                reset_visibility_window=False,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            adc_event_summary.update(
                {
                    "triggered": True,
                    "did_densify": False,
                    "did_prune": True,
                    "num_after": int(res_s2["num_after"]),
                    "num_pruned": int(res_s2["num_pruned"]),
                    "stage2_d1_prune_event": res_s2,
                    "prune_stats": {
                        "out_of_bounds_count": int(res_s2.get("oob_count", 0)),
                        "invisible_only_count": int(res_s2.get("invisible_count", 0)),
                        "dead_pruned": int(res_s2.get("dead_pruned", 0)),
                        "active_pruned": int(res_s2.get("active_pruned", 0)),
                    },
                    "aabb_changed": False,
                }
            )
            self.scheduler.mark_adc_executed(
                completed_step=completed_step,
                did_densify=False,
                did_prune=True,
                reset_window=True,
            )
        elif did_densify and did_prune:
            res = densify_and_prune_gaussians(
                model=self.model,
                viewpoint_camera=cam,
                densify_config=cfg.densify,
                prune_config=effective_prune_cfg,
                generator=self.densify_generator,
                reset_grad_stats=True,
                reset_opacity_stats=True,
                reset_visibility_window=True,
                window_steps=window_steps,
                completed_step=completed_step,
            )
            adc_event_summary.update(
                {
                    "num_after": int(res["num_after"]),
                    "num_added": int(res["num_added"]),
                    "num_pruned": int(res["num_pruned"]),
                    "num_cloned": int(res.get("num_cloned", 0)),
                    "num_split_parents": int(res.get("num_split_parents", 0)),
                    "num_split_children": int(res.get("num_split_children", 0)),
                    "overlap_excluded_count": int(res["overlap_excluded_count"]),
                    "prune_stats": {
                        "low_opacity_only_count": res["prune_stats"]["low_opacity_only_count"],
                        "invisible_only_count": res["prune_stats"]["invisible_only_count"],
                        "both_conditions_count": res["prune_stats"]["both_conditions_count"],
                        "out_of_bounds_count": int(res["prune_stats"]["out_of_bounds_count"]),
                    },
                    "aabb_changed": bool(res["aabb_changed"]),
                }
            )
            self.scheduler.mark_adc_executed(
                completed_step=completed_step,
                did_densify=True,
                did_prune=True,
                reset_window=True,
            )
        elif did_densify:
            res = densify_gaussians(
                model=self.model,
                viewpoint_camera=cam,
                config=cfg.densify,
                generator=self.densify_generator,
                reset_grad_stats=True,
            )
            adc_event_summary.update(
                {
                    "num_after": int(res["num_after"]),
                    "num_added": int(res["num_added"]),
                    "aabb_changed": bool(res["aabb_changed"]),
                }
            )
            self.scheduler.mark_adc_executed(
                completed_step=completed_step,
                did_densify=True,
                did_prune=False,
                reset_window=True,
            )
        elif did_prune:
            if (
                decision.stage == SmolTrainingStage.COMPACTION
                and cfg.stage3_d1_prune.enabled
            ):
                if (
                    int(cfg.stage3_d1_prune.stop_step) > 0
                    and int(completed_step) > int(cfg.stage3_d1_prune.stop_step)
                ):
                    adc_event_summary.update(
                        {
                            "triggered": False,
                            "did_prune": False,
                            "stage3_d1_polish_skip": True,
                        }
                    )
                    self.scheduler.mark_adc_executed(
                        completed_step=completed_step,
                        did_densify=False,
                        did_prune=True,
                        reset_window=True,
                    )
                else:
                    res_s3 = execute_stage3_d1_pruning(
                        model=self.model,
                        train_cameras=self.train_cameras,
                        pipe=self.pipe,
                        bg_color=self.bg_color,
                        config=cfg.stage3_d1_prune,
                        base_prune_config=effective_prune_cfg,
                        use_prefilter=bool(cfg.use_prefilter),
                        completed_step=completed_step,
                        reset_opacity_stats=True,
                        reset_visibility_window=True,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    adc_event_summary.update(
                        {
                            "num_after": int(res_s3["num_after"]),
                            "num_pruned": int(res_s3["num_pruned"]),
                            "stage3_d1_prune_event": res_s3,
                            "prune_stats": {
                                "out_of_bounds_count": int(res_s3.get("oob_count", 0)),
                                "invisible_only_count": int(res_s3.get("invisible_count", 0)),
                                "dead_pruned": int(res_s3.get("dead_pruned", 0)),
                                "active_pruned": int(res_s3.get("active_pruned", 0)),
                            },
                            "aabb_changed": False,
                        }
                    )
                    self.scheduler.mark_adc_executed(
                        completed_step=completed_step,
                        did_densify=False,
                        did_prune=True,
                        reset_window=True,
                    )
            else:
                res = prune_gaussians_by_criteria(
                    model=self.model,
                    config=effective_prune_cfg,
                    reset_opacity_stats=True,
                    reset_visibility_window=True,
                    window_steps=window_steps,
                    completed_step=completed_step,
                )
                adc_event_summary.update(
                    {
                        "num_after": int(res["num_after"]),
                        "num_pruned": int(res["num_pruned"]),
                        "prune_stats": {
                            "low_opacity_only_count": res["low_opacity_only_count"],
                            "invisible_only_count": res["invisible_only_count"],
                            "both_conditions_count": res["both_conditions_count"],
                            "out_of_bounds_count": int(res["out_of_bounds_count"]),
                        },
                        "aabb_changed": bool(res["aabb_changed"]),
                    }
                )
                self.scheduler.mark_adc_executed(
                    completed_step=completed_step,
                    did_densify=False,
                    did_prune=True,
                    reset_window=True,
                )

        # J2. Optional deferred Sigma-invariant joint scale + rotation canonicalization.
        canonicalization_event: Optional[Dict[str, Any]] = None
        if (
            cfg.canonicalize_at_step is not None
            and int(cfg.canonicalize_at_step) > 0
            and int(completed_step) == int(cfg.canonicalize_at_step)
            and getattr(self.model, "scale_param_mode", "unordered_log") != "canonical_ordered"
        ):
            canonicalization_event = canonicalize_model_scales_and_rotations(
                model=self.model,
                train_cameras=self.train_cameras,
                distill_steps=int(cfg.canonicalize_distill_steps),
                rotation_mode=str(cfg.canonicalize_rotation_mode),
                min_log=float(cfg.log_scale_min),
                max_log=float(cfg.log_scale_max),
                max_log_aspect=float(cfg.log_scale_max_aspect),
                seed=int(cfg.seed),
            )

        # K. Geometry cache version & metadata snapshot.
        geom_version = int(self.model.geometry_cache_version)
        full_iter_time_ms = float((time.perf_counter() - t_iter0) * 1000.0)
        if collect_compression_metrics and torch.cuda.is_available():
            log_mem_alloc_mb: Optional[float] = float(
                torch.cuda.memory_allocated() / (1024.0 * 1024.0)
            )
            log_mem_peak_mb: Optional[float] = float(
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            )
            log_mem_resv_mb: Optional[float] = float(
                torch.cuda.memory_reserved() / (1024.0 * 1024.0)
            )
            log_mem_peak_resv_mb: Optional[float] = float(
                torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
            )
        else:
            log_mem_alloc_mb = None
            log_mem_peak_mb = None
            log_mem_resv_mb = None
            log_mem_peak_resv_mb = None

        # L. Advance global_step and construct structured stage log.
        self.global_step = completed_step
        next_decision = self.scheduler.get_stage_info(self.global_step)
        log_entry = {
            "global_step": int(self.global_step),
            "step_executed": int(step_idx),
            "current_stage": decision.stage_name,
            "next_stage": next_decision.stage_name,
            "entered_new_stage": bool(entered_new_stage),
            "num_gaussians": int(self.model.num_gaussians),
            "geometry_committed": bool(getattr(self.model, "geometry_committed", False)),
            "xyz_frozen": bool(getattr(self.model, "xyz_frozen", False)),
            "densification_enabled": bool(decision.enable_densification),
            "pruning_enabled": bool(decision.enable_pruning),
            "opacity_reg_enabled": bool(decision.enable_opacity_reg),
            "feature_compression_enabled": bool(decision.enable_feature_compression),
            "coordinate_compression_enabled": bool(decision.enable_coordinate_compression),
            "lambda_opacity": float(decision.lambda_opacity),
            "lambda_q": float(decision.lambda_q),
            "learning_rates": dict(lrs),
            "stat_window": {
                "start_step": int(self.scheduler.window_start_step),
                "current_step": int(self.global_step),
                "window_age": int(self.global_step - self.scheduler.window_start_step),
                "collect_grad": bool(decision.collect_grad),
                "collect_opacity": bool(decision.collect_opacity),
                "collect_visibility": bool(decision.collect_visibility),
            },
            "adc_event": adc_event_summary,
            "canonicalization_event": canonicalization_event,
            "camera_index": int(cam_idx),
            "clamped_log_scales": int(n_clamped_scales),
            "skipped_nonfinite_grad": bool(skipped_nonfinite_grad),
            "skipped_grad_spike": bool(skipped_grad_spike),
            "grad_clipped_groups": int(grad_clipped_groups),
            "losses": loss_scalars,
            "compression_metrics": compression_metrics,
            "iter_time_ms": full_iter_time_ms,
            "gpu_memory_allocated_mb": log_mem_alloc_mb,
            "gpu_memory_peak_mb": log_mem_peak_mb,
            "gpu_memory_reserved_mb": log_mem_resv_mb,
            "gpu_memory_peak_reserved_mb": log_mem_peak_resv_mb,
            "geometry_cache_version": geom_version,
        }
        self.history.append(log_entry)
        return log_entry

    def train_until(
        self,
        target_steps: int,
        checkpoint_steps: Optional[Set[int]] = None,
        checkpoint_dir: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Run training until `self.global_step == target_steps`, validating range upfront."""
        self.scheduler.validate_runnable_range(self.global_step, target_steps)
        ckpt_steps = set(checkpoint_steps) if checkpoint_steps is not None else set()
        run_logs: List[Dict[str, Any]] = []

        while self.global_step < target_steps:
            entry = self.run_single_iteration()
            run_logs.append(entry)
            if self.global_step in ckpt_steps and checkpoint_dir is not None:
                ckpt_path = os.path.join(
                    checkpoint_dir, f"stage_ckpt_step{self.global_step}.pth"
                )
                self.save_checkpoint(ckpt_path)

        return run_logs

    def capture_checkpoint(self) -> Dict[str, Any]:
        """Serialize complete resumable state across stages, optimizer, ADC stats, sampler, and RNG."""
        next_decision = self.scheduler.get_stage_info(self.global_step)
        cuda_rng_states = (
            [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        )
        return {
            "format_name": self.STAGE_CHECKPOINT_FORMAT,
            "format_version": self.STAGE_CHECKPOINT_VERSION,
            "global_step": int(self.global_step),
            "current_stage": next_decision.stage_name,
            "schedule_config": self.config.schedule.to_dict(),
            "model_state": self.model.capture(iteration=self.global_step),
            "scheduler_state": self.scheduler.state_dict(),
            "camera_sampler_state": self.camera_sampler.state_dict(),
            "trainer_guards": {
                "log_scale_min": float(self.config.log_scale_min),
                "log_scale_max": float(self.config.log_scale_max),
                "max_sampling_scale": (
                    None
                    if self.config.densify.max_sampling_scale is None
                    else float(self.config.densify.max_sampling_scale)
                ),
                "max_distance_from_center": (
                    None
                    if self.config.prune.max_distance_from_center is None
                    else float(self.config.prune.max_distance_from_center)
                ),
                "scene_center": [float(v) for v in self.config.prune.scene_center],
            },
            "rng_state": {
                "python_random": random.getstate(),
                "numpy_random": np.random.get_state(),
                "torch_cpu": torch.get_rng_state().cpu().clone(),
                "torch_cuda_all": cuda_rng_states,
                "densify_generator": self.densify_generator.get_state().cpu().clone(),
                "quant_generator": self.quant_generator.get_state().cpu().clone(),
            },
            "compression_state": self.scheduler.compression_hooks.state_dict(),
        }

    def save_checkpoint(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            mkdir_p(parent)
        torch.save(self.capture_checkpoint(), path)

    def restore_checkpoint(
        self,
        payload: Dict[str, Any],
        override_lambda_q: Optional[float] = None,
        override_schedule_config: Optional[SmolStageScheduleConfig] = None,
        override_lambda_opacity: Optional[float] = None,
    ) -> int:
        """Restore full trainer, model, optimizer, scheduler, sampler, and RNG state."""
        if not isinstance(payload, dict) or payload.get("format_name") != self.STAGE_CHECKPOINT_FORMAT:
            raise ValueError(
                f"Expected stage checkpoint dict with format_name={self.STAGE_CHECKPOINT_FORMAT!r}."
            )
        if int(payload.get("format_version", -1)) != self.STAGE_CHECKPOINT_VERSION:
            raise ValueError(
                f"Unsupported stage checkpoint format_version: {payload.get('format_version')!r}."
            )

        restored_iter = self.model.restore(payload["model_state"], training_args=None)
        saved_global_step = int(payload["global_step"])
        if restored_iter != saved_global_step:
            raise ValueError(
                f"Checkpoint global_step ({saved_global_step}) disagrees with "
                f"model iteration ({restored_iter})."
            )

        self.global_step = saved_global_step
        self.scheduler.load_state_dict(payload["scheduler_state"])
        if override_schedule_config is not None:
            self.scheduler.config = override_schedule_config
            self.config.schedule = override_schedule_config
        else:
            sched_dict = self.scheduler.config.to_dict()
            sched_changed = False
            if override_lambda_q is not None:
                lq_val = float(override_lambda_q)
                if not math.isfinite(lq_val) or lq_val < 0.0:
                    raise ValueError(f"override_lambda_q must be finite and >= 0, got {override_lambda_q}.")
                sched_dict["lambda_q"] = lq_val
                sched_changed = True
            if override_lambda_opacity is not None:
                lo_val = float(override_lambda_opacity)
                if not math.isfinite(lo_val) or lo_val < 0.0:
                    raise ValueError(
                        f"override_lambda_opacity must be finite and >= 0, got {override_lambda_opacity}."
                    )
                sched_dict["lambda_opacity"] = lo_val
                sched_changed = True
            if sched_changed:
                updated_sched = SmolStageScheduleConfig.from_dict(sched_dict)
                self.scheduler.config = updated_sched
                self.config.schedule = updated_sched
            else:
                self.config.schedule = self.scheduler.config
        self.config.opacity_reg.lambda_opacity = float(self.config.schedule.lambda_opacity)
        self.camera_sampler.load_state_dict(payload["camera_sampler_state"])
        guards = payload.get("trainer_guards")
        if isinstance(guards, dict):
            if "log_scale_min" in guards:
                self.config.log_scale_min = float(guards["log_scale_min"])
            if "log_scale_max" in guards:
                self.config.log_scale_max = float(guards["log_scale_max"])
            if "max_sampling_scale" in guards:
                raw_ms = guards["max_sampling_scale"]
                self.config.densify.max_sampling_scale = None if raw_ms is None else float(raw_ms)
            if "max_distance_from_center" in guards:
                raw_md = guards["max_distance_from_center"]
                self.config.prune.max_distance_from_center = None if raw_md is None else float(raw_md)
            if "scene_center" in guards:
                sc = tuple(float(v) for v in guards["scene_center"])
                if len(sc) != 3:
                    raise ValueError(f"Expected 3-element scene_center in trainer_guards, got {sc!r}")
                self.config.prune.scene_center = sc

        rng_state = payload["rng_state"]
        random.setstate(rng_state["python_random"])
        np.random.set_state(rng_state["numpy_random"])
        torch.set_rng_state(rng_state["torch_cpu"].cpu())
        if torch.cuda.is_available() and rng_state.get("torch_cuda_all"):
            cuda_states = [s.cpu() for s in rng_state["torch_cuda_all"]]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
        self.densify_generator.set_state(rng_state["densify_generator"].cpu())
        if "quant_generator" in rng_state:
            self.quant_generator.set_state(rng_state["quant_generator"].cpu())

        comp_state = payload.get("compression_state")
        if isinstance(comp_state, dict) and comp_state:
            self.scheduler.compression_hooks.load_state_dict(comp_state)

        self.model.validate_dynamic_state(check_optimizer=True)
        return self.global_step

    def load_checkpoint(
        self,
        path: str,
        override_lambda_q: Optional[float] = None,
        override_schedule_config: Optional[SmolStageScheduleConfig] = None,
        override_lambda_opacity: Optional[float] = None,
    ) -> int:
        payload = torch.load(path, map_location="cpu")
        return self.restore_checkpoint(
            payload,
            override_lambda_q=override_lambda_q,
            override_schedule_config=override_schedule_config,
            override_lambda_opacity=override_lambda_opacity,
        )
