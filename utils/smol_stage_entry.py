"""Smol-GS training entry used by train.py across Stages 1-5 and standalone `.zip` export/eval.

Supports:
  - Stage 1-3 pre-compression training (1..20,000 steps) without attaching compression hooks.
  - Full Stage 1-5 training (up to 35,000 steps) with Stage 4 Feature Compression,
    Stage 5 Coordinate Compression, `.zip` bitstream export, and isolated subprocess eval.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, TextIO

import numpy as np
import torch

from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.smol_gaussian_model import SmolGaussianModel, normalize_pos_encoding_mode
from utils.camera_utils import cameraList_from_camInfos
from utils.smol_adc import (
    SmolDensificationConfig,
    SmolOpacityRegularizationConfig,
    SmolPruningConfig,
    resolve_invisible_steps_threshold,
)
from utils.smol_depth_compactness import SmolDepthCompactnessConfig
from utils.smol_stage3_pruning import SmolStage3D1PruningConfig
from utils.smol_scheduler import (
    SmolCameraSampler,
    SmolStageScheduleConfig,
    SmolStageScheduler,
    SmolStageTrainer,
    SmolTrainerConfig,
    SmolTrainingStage,
)
from utils.system_utils import mkdir_p


PAPER_COMPACTION_END = 20_000
OFFICIAL_SCENE_NAME = "truck"


def assert_smol_stage123_target(target_steps: int, schedule: SmolStageScheduleConfig) -> None:
    """Reject any request that would execute unimplemented compression stages."""
    if isinstance(target_steps, bool) or not isinstance(target_steps, int):
        raise ValueError(f"smol_target_steps must be an int, got {target_steps!r}.")
    if target_steps < 1:
        raise ValueError(f"smol_target_steps must be >= 1, got {target_steps}.")
    if target_steps > int(schedule.compaction_end):
        raise NotImplementedError(
            f"smol_target_steps={target_steps} crosses the Stage 1-3 boundary "
            f"compaction_end={schedule.compaction_end}. Feature compression and coordinate "
            "compression are not implemented. Produce the real pre-compression checkpoint "
            f"with --smol_target_steps {schedule.compaction_end} before starting Stage 4."
        )


def assert_smol_target_steps(target_steps: int, schedule: SmolStageScheduleConfig) -> None:
    """Validate full Smol-GS target_steps in [1, coordinate_compression_end]."""
    if isinstance(target_steps, bool) or not isinstance(target_steps, int):
        raise ValueError(f"smol_target_steps must be an int, got {target_steps!r}.")
    if target_steps < 1:
        raise ValueError(f"smol_target_steps must be >= 1, got {target_steps}.")
    if target_steps > int(schedule.coordinate_compression_end):
        raise ValueError(
            f"smol_target_steps={target_steps} exceeds coordinate_compression_end="
            f"{schedule.coordinate_compression_end}."
        )


def resolve_stage123_positional_encoding(dataset: Any) -> str:
    """Select the octree encoding required by SmolStageTrainer.

    The ModelParams defaults keep the untouched HAC path on a placeholder encoding.
    Stage 1-3 training cannot run with that placeholder, so those defaults are mapped
    to the real Morton octree code. An explicit non-octree choice is rejected.
    """
    pe = str(getattr(dataset, "smol_positional_encoding", "none"))
    mode = str(getattr(dataset, "smol_pos_encoding_mode", "zero_placeholder"))
    placeholder = {"none", "zero_placeholder"}
    if pe in placeholder and mode in placeholder:
        return "octree"
    chosen = mode if pe in placeholder else pe
    normalized = normalize_pos_encoding_mode(chosen)
    if normalized != "octree_code":
        raise ValueError(
            "Stage 1-3 training requires Morton octree positional encoding. "
            f"Got smol_positional_encoding={pe!r}, smol_pos_encoding_mode={mode!r}."
        )
    return "octree"


def simulate_stage123_scheduler(
    num_steps: int,
    schedule: Optional[SmolStageScheduleConfig] = None,
) -> Dict[str, Any]:
    """Replay scheduler bookkeeping for a contiguous run from step 0 to num_steps.

    The replay calls the same stage-entry and ADC decisions as SmolStageTrainer,
    without rendering. Acceptance compares a 20k checkpoint against this result.
    """
    cfg = schedule if schedule is not None else SmolStageScheduleConfig()
    assert_smol_stage123_target(int(num_steps), cfg)
    sched = SmolStageScheduler(config=cfg)
    sched.validate_runnable_range(0, int(num_steps))
    managed = {
        SmolTrainingStage.WARMUP,
        SmolTrainingStage.DENSIFICATION,
        SmolTrainingStage.COMPACTION,
    }
    for step in range(int(num_steps)):
        decision = sched.validate_step_runnable(step)
        entered = sched.record_stage_entry_if_new(decision)
        if entered and decision.stage in managed:
            sched.window_start_step = int(decision.global_step)
        events = sched.evaluate_adc_events(decision, step + 1)
        if events["should_densify"] or events["should_prune"]:
            sched.mark_adc_executed(
                completed_step=step + 1,
                did_densify=bool(events["should_densify"]),
                did_prune=bool(events["should_prune"]),
                reset_window=True,
            )
    return sched.state_dict()


def simulate_camera_sampler(num_cameras: int, seed: int, num_steps: int) -> Dict[str, Any]:
    """Advance a fresh sampler by num_steps and return its checkpoint state."""
    sampler = SmolCameraSampler(num_cameras=int(num_cameras), seed=int(seed))
    for _ in range(int(num_steps)):
        sampler.next_index()
    return sampler.state_dict()


def _load_scene_info(dataset: Any) -> Any:
    source = dataset.source_path
    if os.path.exists(os.path.join(source, "sparse")):
        return sceneLoadTypeCallbacks["Colmap"](
            source, dataset.images, dataset.eval, dataset.lod
        )
    blender_meta = os.path.join(source, "transforms_train.json")
    if os.path.exists(blender_meta):
        return sceneLoadTypeCallbacks["Blender"](
            source, dataset.white_background, dataset.eval
        )
    raise FileNotFoundError(
        f"Unrecognized scene at {source}. Expected COLMAP sparse/ or transforms_train.json."
    )


def _atomic_torch_save(payload: Dict[str, Any], path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        mkdir_p(parent)
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(path)
    if parent:
        mkdir_p(parent)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, path)


def _git_head() -> Optional[str]:
    try:
        import subprocess

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


def _json_ready_log(
    entry: Dict[str, Any],
    test_psnr: Optional[float] = None,
) -> Dict[str, Any]:
    adc = entry["adc_event"]
    losses = entry.get("losses", {})
    return {
        "global_step": int(entry["global_step"]),
        "current_stage": entry["current_stage"],
        "next_stage": entry["next_stage"],
        "entered_new_stage": bool(entry["entered_new_stage"]),
        "num_gaussians": int(entry["num_gaussians"]),
        "geometry_committed": bool(entry.get("geometry_committed", False)),
        "xyz_frozen": bool(entry.get("xyz_frozen", False)),
        "densification_enabled": bool(entry["densification_enabled"]),
        "pruning_enabled": bool(entry["pruning_enabled"]),
        "opacity_reg_enabled": bool(entry["opacity_reg_enabled"]),
        "feature_compression_enabled": bool(entry["feature_compression_enabled"]),
        "coordinate_compression_enabled": bool(entry["coordinate_compression_enabled"]),
        "lambda_opacity": float(entry["lambda_opacity"]),
        "lambda_q": float(entry["lambda_q"]),
        "total_loss": float(losses["total_loss"]) if "total_loss" in losses else None,
        "recon_loss": float(losses["recon_loss"]) if "recon_loss" in losses else None,
        "l1_loss": losses.get("l1_loss"),
        "ssim_loss": losses.get("ssim_loss"),
        "opacity_loss": losses.get("opacity_loss"),
        "weighted_opacity_loss": losses.get("weighted_opacity_loss"),
        "rate_loss": losses.get("rate_loss"),
        "rate_f": losses.get("rate_f"),
        "rate_s": losses.get("rate_s"),
        "rate_r": losses.get("rate_r"),
        "weighted_rate_loss": losses.get("weighted_rate_loss"),
        "depth_var_loss": losses.get("depth_var_loss"),
        "weighted_depth_var_loss": losses.get("weighted_depth_var_loss"),
        "depth_rel_sigma_p50": losses.get("depth_rel_sigma_p50"),
        "train_psnr": losses.get("train_psnr"),
        "test_psnr": test_psnr,
        "learning_rate_xyz": float(entry["learning_rates"]["xyz"]),
        "learning_rates": {k: float(v) for k, v in entry.get("learning_rates", {}).items()},
        "iter_time_ms": entry.get("iter_time_ms"),
        "gpu_memory_allocated_mb": entry.get("gpu_memory_allocated_mb"),
        "gpu_memory_peak_mb": entry.get("gpu_memory_peak_mb"),
        "gpu_memory_reserved_mb": entry.get("gpu_memory_reserved_mb"),
        "gpu_memory_peak_reserved_mb": entry.get("gpu_memory_peak_reserved_mb"),
        "camera_index": int(entry["camera_index"]),
        "adc_triggered": bool(adc["triggered"]),
        "did_densify": bool(adc["did_densify"]),
        "did_prune": bool(adc["did_prune"]),
        "num_added": int(adc.get("num_added", 0)),
        "num_pruned": int(adc.get("num_pruned", 0)),
        "clamped_log_scales": int(entry.get("clamped_log_scales", 0)),
        "skipped_nonfinite_grad": bool(entry.get("skipped_nonfinite_grad", False)),
        "skipped_grad_spike": bool(entry.get("skipped_grad_spike", False)),
        "grad_clipped_groups": int(entry.get("grad_clipped_groups", 0)),
        "out_of_bounds_pruned": int(adc.get("prune_stats", {}).get("out_of_bounds_count", 0)),
        "stage2_d1_prune_event": adc.get("stage2_d1_prune_event"),
        "stage3_d1_prune_event": adc.get("stage3_d1_prune_event"),
        "geometry_cache_version": int(entry["geometry_cache_version"]),
    }


@torch.no_grad()
def _evaluate_test_psnr_preserving_rng(
    trainer: SmolStageTrainer,
    test_cams: Sequence[Any],
    pipe: Any,
    use_prefilter: bool,
) -> Optional[float]:
    """Evaluate average test PSNR without altering training RNG states or module modes."""
    if not test_cams:
        return None
    from gaussian_renderer.smol_renderer import render_smol
    from utils.image_utils import psnr
    from utils.smol_quantization import prepare_compression_batch

    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []

    was_dec_train = trainer.model.attribute_decoder.training
    ctx = trainer.model.entropy_context
    was_ctx_train = ctx.training if ctx is not None else None

    try:
        trainer.model.attribute_decoder.eval()
        override_f = None
        override_s = None
        override_r = None
        if (
            trainer.global_step > int(trainer.config.schedule.compaction_end)
            and ctx is not None
        ):
            ctx.eval()
            batch = prepare_compression_batch(
                model=trainer.model,
                mode="eval_hard",
                detach_coords=True,
                include_eq7_diagnostic=False,
                compute_stats=False,
                return_stats=False,
            )
            override_f = batch.quantized_feature
            override_s = batch.effective_scaling_controller
            override_r = batch.quantized_rotation

        psnr_vals: List[float] = []
        for cam in test_cams:
            pkg = render_smol(
                viewpoint_camera=cam,
                pc=trainer.model,
                pipe=pipe,
                bg_color=trainer.bg_color,
                use_prefilter=bool(use_prefilter),
                override_feature=override_f,
                override_scaling_controller=override_s,
                override_rotation=override_r,
                retain_grad=False,
            )
            rendered = torch.clamp(pkg["render"], 0.0, 1.0)
            gt = torch.clamp(cam.original_image.to(rendered.device), 0.0, 1.0)
            psnr_vals.append(float(psnr(rendered.unsqueeze(0), gt.unsqueeze(0)).mean().item()))
        return float(sum(psnr_vals) / len(psnr_vals))
    finally:
        trainer.model.attribute_decoder.train(was_dec_train)
        if ctx is not None and was_ctx_train is not None:
            ctx.train(was_ctx_train)
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_cpu_state)
        if cuda_states:
            torch.cuda.set_rng_state_all(cuda_states)


def build_stage123_model(
    dataset: Any,
    opt: Any,
    seed: int,
    opacity_chunk_size: int,
    mlp_oct_bias_init: Optional[float] = None,
    canonicalize_at_step: Optional[int] = None,
) -> tuple:
    """Create an empty Smol model and return it with the resolved positional encoding."""
    if opacity_chunk_size < 1:
        raise ValueError(f"smol_opacity_chunk_size must be >= 1, got {opacity_chunk_size}.")
    positional_encoding = resolve_stage123_positional_encoding(dataset)
    aabb_mode = str(getattr(dataset, "smol_aabb_update_mode", "dynamic"))
    if aabb_mode not in ("dynamic", "frozen"):
        raise ValueError(f"Unsupported smol_aabb_update_mode {aabb_mode!r}.")
    aabb_oob_policy = str(getattr(dataset, "smol_aabb_oob_policy", "raise"))
    octree_input_centered = bool(getattr(dataset, "smol_octree_input_centered", False))
    mlp_oct_activation = str(getattr(dataset, "smol_mlp_oct_activation", "relu"))
    mlp_oct_leaky_slope = float(getattr(dataset, "smol_mlp_oct_leaky_slope", 0.01))
    use_mlp_scaling = bool(getattr(dataset, "smol_use_mlp_scaling", True))
    use_explicit_rotation = bool(getattr(dataset, "smol_use_explicit_rotation", False))
    scale_param_mode = str(getattr(dataset, "smol_scale_param_mode", "unordered_log"))
    init_scale_param_mode = (
        "unordered_log"
        if (
            scale_param_mode == "canonical_ordered"
            and canonicalize_at_step is not None
            and int(canonicalize_at_step) > 0
        )
        else scale_param_mode
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = SmolGaussianModel(
        feat_dim=int(dataset.smol_feat_dim),
        feat_init_std=float(dataset.smol_feat_init_std),
        scale_xyz_lr_by_extent=bool(opt.smol_scale_xyz_lr_by_extent),
        octree_depth=int(dataset.smol_octree_depth),
        octree_embedding_dim=int(dataset.smol_octree_embedding_dim),
        pos_enc_dim=int(dataset.smol_pos_enc_dim),
        mlp_hidden_dim=int(dataset.smol_mlp_hidden_dim),
        octree_hidden_dim=int(dataset.smol_octree_hidden_dim),
        mlp_num_layers=int(dataset.smol_mlp_num_layers),
        positional_encoding=positional_encoding,
        aabb_update_mode=aabb_mode,
        aabb_oob_policy=aabb_oob_policy,
        octree_input_centered=octree_input_centered,
        mlp_oct_bias_init=mlp_oct_bias_init,
        mlp_oct_activation=mlp_oct_activation,
        mlp_oct_leaky_slope=mlp_oct_leaky_slope,
        use_mlp_scaling=use_mlp_scaling,
        use_explicit_rotation=use_explicit_rotation,
        scale_param_mode=init_scale_param_mode,
        device="cuda",
    )
    return model, positional_encoding


def _trainer_config(
    opt: Any,
    dataset: Any,
    seed: int,
    opacity_chunk_size: int,
    opacity_use_checkpoint: bool,
    num_train_cameras: int,
    scene_radius: float,
    scene_center: Sequence[float] = (0.0, 0.0, 0.0),
    use_prefilter: bool = True,
    lambda_q: float = 5e-4,
    lambda_opacity: float = 3e-7,
    opacity_detach_shared_mlps: bool = False,
    opacity_reg_mode: str = "full",
    opacity_reg_penalty: str = "l1",
    opacity_reg_cap_tau: float = 0.20,
    depth_compact_config: Optional[SmolDepthCompactnessConfig] = None,
    stage3_d1_prune_config: Optional[SmolStage3D1PruningConfig] = None,
    grad_clip_norm: float = 0.0,
    mlp_grad_clip_norm: float = 0.0,
    skip_nonfinite_grad: bool = False,
    log_scale_max: float = 5.0,
    log_scale_max_aspect: float = 0.0,
    grad_spike_skip_norm: float = 0.0,
    compaction_prune_interval: Optional[int] = None,
    opacity_avg_mode: str = "visible",
    compaction_min_opacity: Optional[float] = None,
    canonicalize_at_step: Optional[int] = None,
    canonicalize_distill_steps: int = 800,
    canonicalize_rotation_mode: str = "canonical_qw_max",
    scale_order_lambda: float = 0.0,
    scale_order_start_step: int = 500,
    scale_order_ramp_steps: int = 2000,
    densify_percent_dense: float = 0.01,
    stage2_d1_start_step: int = 2000,
    stage2_d1_interval: int = 1500,
    stage2_d1_stop_step: int = 12500,
    stage2_d1_prune_config: Optional[SmolStage3D1PruningConfig] = None,
) -> SmolTrainerConfig:
    radius = float(scene_radius)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"scene_radius must be finite and positive, got {scene_radius}.")
    center = tuple(float(v) for v in scene_center)
    if len(center) != 3 or not all(math.isfinite(v) for v in center):
        raise ValueError(f"scene_center must be 3 finite floats, got {scene_center!r}.")
    if opacity_avg_mode not in ("visible", "compaction_window_steps", "window_steps"):
        raise ValueError(
            "opacity_avg_mode must be 'visible', 'compaction_window_steps', or 'window_steps', "
            f"got {opacity_avg_mode!r}."
        )
    prune_avg_mode = "window_steps" if opacity_avg_mode == "window_steps" else "visible"
    compaction_avg_mode = (
        "window_steps" if opacity_avg_mode == "compaction_window_steps" else None
    )
    bg = (1.0, 1.0, 1.0) if bool(dataset.white_background) else (0.0, 0.0, 0.0)
    schedule = SmolStageScheduleConfig(
        lambda_ssim=float(opt.lambda_dssim),
        lambda_opacity=float(lambda_opacity),
        lambda_q=float(lambda_q),
        compaction_prune_interval=compaction_prune_interval,
    )
    return SmolTrainerConfig(
        schedule=schedule,
        densify=SmolDensificationConfig(
            gradient_threshold=float(opt.densify_grad_threshold),
            min_grad_observations=1,
            max_sampling_scale=0.25 * radius,
            percent_dense=float(densify_percent_dense),
            scene_extent=radius,
        ),
        prune=SmolPruningConfig(
            opacity_threshold=float(opt.min_opacity),
            invisible_steps_threshold=resolve_invisible_steps_threshold(int(num_train_cameras)),
            max_distance_from_center=100.0 * radius,
            scene_center=center,
            opacity_avg_mode=prune_avg_mode,
        ),
        opacity_reg=SmolOpacityRegularizationConfig(
            lambda_opacity=schedule.lambda_opacity,
            chunk_size=int(opacity_chunk_size),
            use_checkpoint=bool(opacity_use_checkpoint),
            mode=str(opacity_reg_mode),
            detach_shared_mlps=bool(opacity_detach_shared_mlps),
            penalty=str(opacity_reg_penalty),
            cap_tau=float(opacity_reg_cap_tau),
        ),
        depth_compact=(
            depth_compact_config
            if depth_compact_config is not None
            else SmolDepthCompactnessConfig()
        ),
        stage3_d1_prune=(
            stage3_d1_prune_config
            if stage3_d1_prune_config is not None
            else SmolStage3D1PruningConfig()
        ),
        stage2_d1_start_step=int(stage2_d1_start_step),
        stage2_d1_interval=int(stage2_d1_interval),
        stage2_d1_stop_step=int(stage2_d1_stop_step),
        stage2_d1_prune=(
            stage2_d1_prune_config
            if stage2_d1_prune_config is not None
            else SmolStage3D1PruningConfig(
                mode="d_l1_abs",
                threshold=2e-8,
                max_round_prune_frac=0.35,
                stop_step=int(stage2_d1_stop_step),
            )
        ),
        use_prefilter=bool(use_prefilter),
        grad_space="viewspace",
        bg_color=bg,
        seed=int(seed),
        require_octree_pe=True,
        log_scale_min=-12.0,
        log_scale_max=float(log_scale_max),
        log_scale_max_aspect=float(log_scale_max_aspect),
        grad_clip_norm=float(grad_clip_norm),
        mlp_grad_clip_norm=float(mlp_grad_clip_norm),
        skip_nonfinite_grad=bool(skip_nonfinite_grad),
        grad_spike_skip_norm=float(grad_spike_skip_norm),
        compaction_opacity_avg_mode=compaction_avg_mode,
        compaction_opacity_threshold=compaction_min_opacity,
        canonicalize_at_step=(
            None
            if (canonicalize_at_step is None or int(canonicalize_at_step) <= 0)
            else int(canonicalize_at_step)
        ),
        canonicalize_distill_steps=int(canonicalize_distill_steps),
        canonicalize_rotation_mode=str(canonicalize_rotation_mode),
        scale_order_lambda=float(scale_order_lambda),
        scale_order_start_step=int(scale_order_start_step),
        scale_order_ramp_steps=int(scale_order_ramp_steps),
    )


def _truncate_stage_log_for_resume(log_path: str, resume_step: int) -> int:
    """Drop stage_log.jsonl lines beyond resume_step to avoid duplicates after crash recovery."""
    if not os.path.exists(log_path):
        return 0
    kept_lines: List[str] = []
    dropped = 0
    with open(log_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if int(row["global_step"]) <= int(resume_step):
                kept_lines.append(stripped + "\n")
            else:
                dropped += 1
    tmp_path = log_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        handle.writelines(kept_lines)
    os.replace(tmp_path, log_path)
    return dropped


def _run_isolated_eval_zip(
    zip_path: str,
    dataset: Any,
    use_prefilter: bool,
    eval_protocol: str,
    out_json_path: str,
) -> Dict[str, Any]:
    """Decode & evaluate `zip_path` inside a clean temporary directory containing only the `.zip`."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory(prefix="smol_rd_eval_") as iso_dir:
        iso_zip = os.path.join(iso_dir, os.path.basename(zip_path))
        shutil.copy2(zip_path, iso_zip)
        iso_json = os.path.join(iso_dir, "isolated_eval.json")
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root

        cmd = [
            sys.executable,
            "-m",
            "utils.smol_package_codec",
            "eval-zip",
            "--zip-path",
            iso_zip,
            "--source-path",
            os.path.abspath(dataset.source_path),
            "--resolution",
            str(int(dataset.resolution)),
            "--images",
            str(getattr(dataset, "images", "images")),
            "--lod",
            str(int(getattr(dataset, "lod", 0))),
            "--eval-protocol",
            str(eval_protocol),
            "--out-json",
            iso_json,
            "--device",
            "cuda",
        ]
        if bool(getattr(dataset, "white_background", False)):
            cmd.append("--white_background")
        if bool(getattr(dataset, "eval", True)):
            cmd.append("--eval")
        else:
            cmd.append("--no_eval")
        if not bool(use_prefilter):
            cmd.append("--disable-prefilter")

        proc = subprocess.run(cmd, cwd=iso_dir, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Isolated eval-zip subprocess failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
            )
        shutil.copy2(iso_json, out_json_path)
        with open(out_json_path, "r", encoding="utf-8") as handle:
            return json.load(handle)


def run_smol_stage_training(
    cli_args: Any,
    dataset: Any,
    opt: Any,
    pipe: Any,
    logger: Any,
) -> str:
    """Train Smol-GS (Stage 1-3 or full Stage 1-5 + .zip export/eval) and return final checkpoint."""
    if not torch.cuda.is_available():
        raise RuntimeError("Smol-GS training requires CUDA.")
    if not getattr(dataset, "source_path", ""):
        raise ValueError("Smol training requires --source_path / -s.")
    if not getattr(dataset, "model_path", ""):
        raise ValueError("Smol training requires --model_path / -m.")

    seed = int(cli_args.smol_seed)
    target_steps = int(cli_args.smol_target_steps)
    log_interval = int(cli_args.smol_log_interval)
    eval_interval = int(getattr(cli_args, "smol_eval_interval", 0))
    ckpt_interval = int(cli_args.smol_checkpoint_interval)
    opacity_chunk = int(cli_args.smol_opacity_chunk_size)
    opacity_ckpt = bool(cli_args.smol_opacity_use_checkpoint)
    opacity_reg_mode = str(getattr(cli_args, "smol_opacity_reg_mode", "full"))
    opacity_detach_shared = bool(getattr(cli_args, "smol_opacity_reg_detach_shared_mlps", False))
    opacity_reg_penalty = str(getattr(cli_args, "smol_opacity_reg_penalty", "l1"))
    opacity_reg_cap_tau = float(getattr(cli_args, "smol_opacity_reg_cap_tau", 0.20))
    depth_compact_config = SmolDepthCompactnessConfig(
        lambda_depth_var=float(getattr(cli_args, "smol_depth_var_lambda", 0.0)),
        start_step=int(getattr(cli_args, "smol_depth_var_start_step", 15000)),
        end_step=int(getattr(cli_args, "smol_depth_var_end_step", 30000)),
        ramp_steps=int(getattr(cli_args, "smol_depth_var_ramp_steps", 500)),
        eps_rel=float(getattr(cli_args, "smol_depth_var_eps_rel", 0.05)),
        alpha_min=float(getattr(cli_args, "smol_depth_var_alpha_min", 0.90)),
        edge_sigma=float(getattr(cli_args, "smol_depth_var_edge_sigma", 0.10)),
        interval=int(getattr(cli_args, "smol_depth_var_interval", 4)),
    )
    stage3_d1_prune_config = SmolStage3D1PruningConfig(
        mode=str(getattr(cli_args, "smol_stage3_prune_mode", "opacity")),
        threshold=float(getattr(cli_args, "smol_stage3_d1_threshold", 0.0)),
        max_round_prune_frac=float(getattr(cli_args, "smol_stage3_d1_max_round_frac", 0.35)),
        stop_step=int(getattr(cli_args, "smol_stage3_d1_stop_step", 19500)),
        dead_d_l1_eps=float(getattr(cli_args, "smol_stage3_d1_dead_eps", 1e-10)),
    )
    densify_percent_dense = float(getattr(cli_args, "smol_densify_percent_dense", 0.01))
    stage2_d1_start_step = int(getattr(cli_args, "smol_stage2_d1_start_step", 2000))
    stage2_d1_interval = int(getattr(cli_args, "smol_stage2_d1_interval", 1500))
    stage2_d1_stop_step = int(getattr(cli_args, "smol_stage2_d1_stop_step", 12500))
    stage2_d1_prune_config = SmolStage3D1PruningConfig(
        mode=("d_l1_abs" if stage2_d1_interval > 0 else "opacity"),
        threshold=float(getattr(cli_args, "smol_stage2_d1_threshold", 2e-8)),
        max_round_prune_frac=float(getattr(cli_args, "smol_stage2_d1_max_round_frac", 0.35)),
        stop_step=int(stage2_d1_stop_step),
        dead_d_l1_eps=float(getattr(cli_args, "smol_stage3_d1_dead_eps", 1e-10)),
    )
    grad_clip_norm = float(getattr(cli_args, "smol_grad_clip_norm", 0.0))
    mlp_grad_clip_norm = float(getattr(cli_args, "smol_mlp_grad_clip_norm", 0.0))
    skip_nonfinite_grad = bool(getattr(cli_args, "smol_skip_nonfinite_grad", False))
    log_scale_max_aspect = float(getattr(cli_args, "smol_log_scale_max_aspect", 0.0))
    grad_spike_skip_norm = float(getattr(cli_args, "smol_grad_spike_skip_norm", 0.0))
    explicit_log_scale_max = getattr(cli_args, "smol_log_scale_max", None)
    effective_log_scale_max = (
        5.0 if explicit_log_scale_max is None else float(explicit_log_scale_max)
    )
    use_prefilter = not bool(getattr(cli_args, "smol_disable_prefilter", False))
    lambda_opacity = float(getattr(cli_args, "smol_lambda_opacity", 3e-7))
    lambda_q = float(getattr(cli_args, "smol_lambda_q", 5e-4))
    mlp_dtype = str(getattr(cli_args, "smol_mlp_dtype", "float16"))
    dedup_policy = str(getattr(cli_args, "smol_dedup_policy", "first"))
    export_zip_flag = not bool(getattr(cli_args, "smol_no_export_zip", False))
    eval_protocol = str(getattr(cli_args, "smol_eval_protocol", "both"))
    raw_cpi = getattr(cli_args, "smol_compaction_prune_interval", None)
    compaction_prune_interval = None if raw_cpi is None else int(raw_cpi)
    opacity_avg_mode = str(getattr(cli_args, "smol_opacity_avg_mode", "visible"))
    rate_loss_norm_mode = str(getattr(cli_args, "smol_rate_loss_norm_mode", "per_splat"))
    raw_ref_ch = getattr(cli_args, "smol_rate_loss_ref_channels", None)
    rate_loss_ref_channels = None if raw_ref_ch is None else int(raw_ref_ch)
    raw_nll_start = getattr(cli_args, "smol_feature_nll_start_step", None)
    feature_nll_start_step = None if raw_nll_start is None else int(raw_nll_start)
    raw_q_f = getattr(cli_args, "smol_q_base_feature", None)
    q_base_feature = None if raw_q_f is None else float(raw_q_f)
    raw_q_s = getattr(cli_args, "smol_q_base_scaling", None)
    q_base_scaling = None if raw_q_s is None else float(raw_q_s)
    raw_q_r = getattr(cli_args, "smol_q_base_rotation", None)
    q_base_rotation = None if raw_q_r is None else float(raw_q_r)
    gmm_components = int(getattr(cli_args, "smol_gmm_components", 1))
    entropy_context_mode = str(getattr(cli_args, "smol_entropy_context_mode", "global_gmm"))
    pos_hidden_dim = int(getattr(cli_args, "smol_pos_hidden_dim", 16))
    cross_k = int(getattr(cli_args, "smol_cross_k", 8))
    cross_attn_mode = str(getattr(cli_args, "smol_cross_attn_mode", "maha_kernel"))
    hier_feature_context = bool(getattr(cli_args, "smol_hier_feature_context", False))
    hier_detach_ref_feat = bool(getattr(cli_args, "smol_hier_detach_ref_feat", False))
    hier_local_rot_frame = bool(getattr(cli_args, "smol_hier_local_rot_frame", False))
    topology_refresh_interval = int(getattr(cli_args, "smol_topology_refresh_interval", 500))
    disable_scu = bool(getattr(cli_args, "smol_disable_scu", False))
    entropy_update_interval = (
        1 if disable_scu else int(getattr(cli_args, "smol_entropy_update_interval", 1))
    )
    entropy_dense_warmup_steps = int(getattr(cli_args, "smol_entropy_dense_warmup_steps", 200))
    entropy_stride_scale_lambda = bool(getattr(cli_args, "smol_entropy_stride_scale_lambda", True))
    entropy_step_recon_scale = bool(getattr(cli_args, "smol_entropy_step_recon_scale", True))
    entropy_scu_cached_rot_mode = str(getattr(cli_args, "smol_scu_cached_rot_mode", "local_d2"))
    rotation_canon_domain = str(getattr(cli_args, "smol_rotation_canon_domain", "o24"))
    use_explicit_rotation = bool(getattr(dataset, "smol_use_explicit_rotation", False))
    scale_step_mode = str(getattr(cli_args, "smol_scale_step_mode", "shared"))
    raw_q_s1 = getattr(cli_args, "smol_q_base_s1", None)
    q_base_s1 = None if raw_q_s1 is None else float(raw_q_s1)
    raw_q_delta = getattr(cli_args, "smol_q_base_delta", None)
    q_base_delta = None if raw_q_delta is None else float(raw_q_delta)
    raw_oct_bias = getattr(cli_args, "smol_mlp_oct_bias_init", None)
    mlp_oct_bias_init = None if raw_oct_bias is None else float(raw_oct_bias)
    override_lr_on_resume = bool(getattr(cli_args, "smol_override_lr_on_resume", False))
    raw_cmo = getattr(cli_args, "smol_compaction_min_opacity", None)
    compaction_min_opacity = None if raw_cmo is None else float(raw_cmo)
    raw_canon_step = getattr(cli_args, "smol_canonicalize_at_step", 0)
    canonicalize_at_step = (
        None if (raw_canon_step is None or int(raw_canon_step) <= 0) else int(raw_canon_step)
    )
    canonicalize_distill_steps = int(getattr(cli_args, "smol_canonicalize_distill_steps", 800))
    canonicalize_rotation_mode = str(
        getattr(cli_args, "smol_canonicalize_rotation_mode", "canonical_qw_max")
    )
    scale_order_lambda = float(getattr(cli_args, "smol_scale_order_lambda", 0.0))
    scale_order_start_step = int(getattr(cli_args, "smol_scale_order_start_step", 500))
    scale_order_ramp_steps = int(getattr(cli_args, "smol_scale_order_ramp_steps", 2000))
    if log_interval < 1:
        raise ValueError(f"smol_log_interval must be >= 1, got {log_interval}.")
    if ckpt_interval < 0:
        raise ValueError(f"smol_checkpoint_interval must be >= 0, got {ckpt_interval}.")

    model_path = dataset.model_path
    ckpt_dir = os.path.join(model_path, "checkpoints")
    log_path = os.path.join(model_path, "stage_log.jsonl")
    progress_path = os.path.join(model_path, "progress.json")
    manifest_path = os.path.join(model_path, "smol_run_manifest.json")
    rd_summary_path = os.path.join(model_path, "rd_summary.json")
    mkdir_p(ckpt_dir)
    mkdir_p(model_path)

    with open(os.path.join(model_path, "cfg_args"), "w", encoding="utf-8") as cfg_handle:
        cfg_handle.write(repr(cli_args))
        cfg_handle.write("\n")

    logger.info("Loading scene %s", dataset.source_path)
    scene_info = _load_scene_info(dataset)
    # Camera order is the dataset order. SmolCameraSampler owns the shuffle and is checkpointed.
    train_cams = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
    test_cams = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)
    if len(train_cams) < 1:
        raise RuntimeError("Scene has no training cameras.")
    spatial_lr_scale = float(scene_info.nerf_normalization["radius"])
    scene_center = tuple(float(-v) for v in scene_info.nerf_normalization["translate"])

    config = _trainer_config(
        opt=opt,
        dataset=dataset,
        seed=seed,
        opacity_chunk_size=opacity_chunk,
        opacity_use_checkpoint=opacity_ckpt,
        num_train_cameras=len(train_cams),
        scene_radius=spatial_lr_scale,
        scene_center=scene_center,
        use_prefilter=use_prefilter,
        lambda_q=lambda_q,
        lambda_opacity=lambda_opacity,
        opacity_detach_shared_mlps=opacity_detach_shared,
        opacity_reg_mode=opacity_reg_mode,
        opacity_reg_penalty=opacity_reg_penalty,
        opacity_reg_cap_tau=opacity_reg_cap_tau,
        depth_compact_config=depth_compact_config,
        stage3_d1_prune_config=stage3_d1_prune_config,
        grad_clip_norm=grad_clip_norm,
        mlp_grad_clip_norm=mlp_grad_clip_norm,
        skip_nonfinite_grad=skip_nonfinite_grad,
        log_scale_max=effective_log_scale_max,
        log_scale_max_aspect=log_scale_max_aspect,
        grad_spike_skip_norm=grad_spike_skip_norm,
        compaction_prune_interval=compaction_prune_interval,
        opacity_avg_mode=opacity_avg_mode,
        compaction_min_opacity=compaction_min_opacity,
        canonicalize_at_step=canonicalize_at_step,
        canonicalize_distill_steps=canonicalize_distill_steps,
        canonicalize_rotation_mode=canonicalize_rotation_mode,
        scale_order_lambda=scale_order_lambda,
        scale_order_start_step=scale_order_start_step,
        scale_order_ramp_steps=scale_order_ramp_steps,
        densify_percent_dense=densify_percent_dense,
        stage2_d1_start_step=stage2_d1_start_step,
        stage2_d1_interval=stage2_d1_interval,
        stage2_d1_stop_step=stage2_d1_stop_step,
        stage2_d1_prune_config=stage2_d1_prune_config,
    )
    assert_smol_target_steps(target_steps, config.schedule)
    enable_full_compression = target_steps > int(config.schedule.compaction_end)
    compression_hooks = None
    if enable_full_compression:
        from utils.smol_coordinate_compression import (
            SmolCoordinateCompressionConfig,
            SmolCoordinateCompressionHooks,
        )
        from utils.smol_entropy_model import (
            DEFAULT_Q_BASE_FEATURE,
            DEFAULT_Q_BASE_ROTATION,
            DEFAULT_Q_BASE_SCALING,
            SmolEntropyContextConfig,
            SmolProbabilityMLPConfig,
        )
        from utils.smol_quantization import SmolQuantizationConfig

        resolved_q_f = (
            DEFAULT_Q_BASE_FEATURE if q_base_feature is None else float(q_base_feature)
        )
        resolved_q_s = (
            DEFAULT_Q_BASE_SCALING if q_base_scaling is None else float(q_base_scaling)
        )
        resolved_q_r = (
            DEFAULT_Q_BASE_ROTATION if q_base_rotation is None else float(q_base_rotation)
        )
        resolved_lr_start = (
            max(int(config.schedule.compaction_end), int(feature_nll_start_step))
            if feature_nll_start_step is not None
            else int(config.schedule.compaction_end)
        )
        compression_hooks = SmolCoordinateCompressionHooks(
            SmolCoordinateCompressionConfig(
                quant_config=SmolQuantizationConfig(
                    rate_loss_norm_mode=rate_loss_norm_mode,
                    rate_loss_ref_channels=rate_loss_ref_channels,
                ),
                entropy_context_config=SmolEntropyContextConfig(
                    mlp_config=SmolProbabilityMLPConfig(
                        feat_dim=int(dataset.smol_feat_dim),
                        q_base_feature=resolved_q_f,
                        q_base_scaling=resolved_q_s,
                        scale_step_mode=scale_step_mode,
                        q_base_s1=q_base_s1,
                        q_base_delta=q_base_delta,
                        rotation_dim=(3 if use_explicit_rotation else 0),
                        q_base_rotation=resolved_q_r,
                        gmm_components=gmm_components,
                    ),
                    lr_start_step=resolved_lr_start,
                    context_mode=entropy_context_mode,
                    pos_hidden_dim=pos_hidden_dim,
                    topology_refresh_interval=topology_refresh_interval,
                    cross_k=cross_k,
                    cross_attn_mode=cross_attn_mode,
                    hier_feature_context=hier_feature_context,
                    hier_detach_ref_feat=hier_detach_ref_feat,
                    hier_local_rot_frame=hier_local_rot_frame,
                ),
                feature_nll_start_step=feature_nll_start_step,
                rotation_canon_domain=rotation_canon_domain,
                entropy_update_interval=entropy_update_interval,
                entropy_stride_scale_lambda=entropy_stride_scale_lambda,
                entropy_step_recon_scale=entropy_step_recon_scale,
                entropy_scu_cached_rot_mode=entropy_scu_cached_rot_mode,
                entropy_dense_warmup_steps=entropy_dense_warmup_steps,
                entropy_stage5_start_step=(
                    int(config.schedule.feature_compression_end)
                    if entropy_update_interval > 1
                    else None
                ),
                entropy_target_steps=(int(target_steps) if entropy_update_interval > 1 else None),
                octree_depth=int(dataset.smol_octree_depth),
                dedup_policy=dedup_policy,
                freeze_xyz=True,
            )
        )

    logger.info(
        "Smol training entry: target_steps=%d, compaction_end=%d, coord_end=%d, seed=%d, "
        "lambda_opacity=%.6g, lambda_q=%.6g, mlp_dtype=%s, dedup_policy=%s, prefilter=%s, "
        "opacity_reg_mode=%s, opacity_detach_shared_mlps=%s, grad_clip_norm=%.4g, "
        "mlp_grad_clip_norm=%.4g, skip_nonfinite_grad=%s, grad_spike_skip_norm=%.4g, "
        "log_scale_max=%.3f, log_scale_max_aspect=%.3f",
        target_steps,
        config.schedule.compaction_end,
        config.schedule.coordinate_compression_end,
        seed,
        lambda_opacity,
        lambda_q,
        mlp_dtype,
        dedup_policy,
        use_prefilter,
        opacity_reg_mode,
        opacity_detach_shared,
        grad_clip_norm,
        mlp_grad_clip_norm,
        skip_nonfinite_grad,
        grad_spike_skip_norm,
        effective_log_scale_max,
        log_scale_max_aspect,
    )
    logger.info(
        "Cameras: train=%d test=%d, resolution=%s, white_background=%s, scene_radius=%.6f, scene_center=%s",
        len(train_cams),
        len(test_cams),
        dataset.resolution,
        bool(dataset.white_background),
        spatial_lr_scale,
        [round(v, 3) for v in scene_center],
    )

    model, positional_encoding = build_stage123_model(
        dataset=dataset,
        opt=opt,
        seed=seed,
        opacity_chunk_size=opacity_chunk,
        mlp_oct_bias_init=mlp_oct_bias_init,
        canonicalize_at_step=canonicalize_at_step,
    )
    init_generator = torch.Generator(device="cuda").manual_seed(seed + 42)
    model.create_from_pcd(
        scene_info.point_cloud,
        spatial_lr_scale=spatial_lr_scale,
        generator=init_generator,
    )
    model.training_setup(opt)
    init_gaussians = int(model.num_gaussians)
    logger.info(
        "Initialized %d abstract Gaussians, positional_encoding=%s, aabb_update_mode=%s, "
        "log_scale=[%.1f, %.1f] init_log=[%.3f, %.3f], max_sampling_scale=%.3f, "
        "max_distance_from_center=%.3f, invisible_steps_threshold=%d",
        init_gaussians,
        positional_encoding,
        model.aabb_update_mode,
        config.log_scale_min,
        config.log_scale_max,
        float(model._scaling_controller.detach().min().item()),
        float(model._scaling_controller.detach().max().item()),
        float(config.densify.max_sampling_scale),
        float(config.prune.max_distance_from_center),
        int(config.prune.invisible_steps_threshold),
    )

    trainer = SmolStageTrainer(
        model,
        train_cams,
        pipe,
        config,
        compression_hooks=compression_hooks,
    )
    resumed_from = None
    prior_elapsed = 0.0
    if cli_args.start_checkpoint:
        resumed_from = os.path.abspath(cli_args.start_checkpoint)
        if not os.path.isfile(resumed_from):
            raise FileNotFoundError(f"start_checkpoint not found: {resumed_from}")
        prior_manifest_path = os.path.join(os.path.dirname(os.path.dirname(resumed_from)), "smol_run_manifest.json")
        if os.path.isfile(prior_manifest_path):
            with open(prior_manifest_path, "r", encoding="utf-8") as handle:
                prior_manifest = json.load(handle)
            _check_resume_manifest(
                prior_manifest,
                dataset,
                seed,
                positional_encoding,
                config,
                allow_log_scale_max_override=(explicit_log_scale_max is not None),
            )
            if os.path.abspath(prior_manifest.get("model_path", "")) == os.path.abspath(model_path):
                prior_elapsed = float(prior_manifest.get("elapsed_sec", 0.0))
        fresh_compression_cfg = (
            copy.deepcopy(compression_hooks.config) if compression_hooks is not None else None
        )
        restored = trainer.load_checkpoint(
            resumed_from,
            override_lambda_q=(lambda_q if enable_full_compression else None),
        )
        # Preserve CLI Stage 4-5 compression hook config when resuming before Stage 4 has started.
        if (
            compression_hooks is not None
            and fresh_compression_cfg is not None
            and restored <= int(trainer.scheduler.config.compaction_end)
            and trainer.model.entropy_context is None
        ):
            compression_hooks.config = fresh_compression_cfg
            trainer.scheduler.compression_hooks = compression_hooks
        sched_patch: Dict[str, Any] = {}
        if compaction_prune_interval is not None:
            sched_patch["compaction_prune_interval"] = int(compaction_prune_interval)
        if restored < int(trainer.scheduler.config.compaction_end):
            sched_patch["lambda_opacity"] = float(lambda_opacity)
        if sched_patch:
            updated_sched = SmolStageScheduleConfig.from_dict(
                {**trainer.scheduler.config.to_dict(), **sched_patch}
            )
            trainer.scheduler.config = updated_sched
            trainer.config.schedule = updated_sched
        trainer.config.opacity_reg.lambda_opacity = float(trainer.config.schedule.lambda_opacity)
        if override_lr_on_resume:
            new_lr_cfgs = trainer.model._build_lr_configs(opt)
            for gname, gcfg in new_lr_cfgs.items():
                trainer.model._lr_configs[gname] = dict(gcfg)
                trainer.model._lr_schedulers[gname] = trainer.model._build_lr_scheduler(gcfg)
            applied_lrs = trainer.model.update_learning_rate(trainer.global_step)
            logger.info(
                "Rebuilt base LR schedulers from CLI args on resume (step=%d): %s",
                trainer.global_step,
                {k: f"{v:.3e}" for k, v in applied_lrs.items()},
            )
        logger.info(
            "Active Stage 3 / ablation pruning overrides: compaction_prune_interval=%s, opacity_avg_mode=%s (prune=%s, compaction=%s), lambda_opacity=%.6g, min_opacity=%.6g, compaction_min_opacity=%s",
            trainer.scheduler.config.compaction_prune_interval,
            opacity_avg_mode,
            trainer.config.prune.opacity_avg_mode,
            trainer.config.compaction_opacity_avg_mode,
            float(trainer.config.schedule.lambda_opacity),
            float(trainer.config.prune.opacity_threshold),
            trainer.config.compaction_opacity_threshold,
        )
        if explicit_log_scale_max is not None:
            trainer.config.log_scale_max = float(effective_log_scale_max)
            n_clamped_resume = trainer.model.project_log_scaling_controller(
                min_log=float(trainer.config.log_scale_min),
                max_log=float(trainer.config.log_scale_max),
                max_log_aspect=float(trainer.config.log_scale_max_aspect),
            )
            logger.info(
                "Applied log_scale_max override %.3f after resume (clamped %d elements).",
                float(trainer.config.log_scale_max),
                n_clamped_resume,
            )
        logger.info(
            "Restored Smol checkpoint %s at global_step=%d (lambda_q=%.6g)",
            resumed_from,
            restored,
            float(trainer.config.schedule.lambda_q),
        )

    if trainer.global_step > target_steps:
        raise ValueError(
            f"Checkpoint global_step={trainer.global_step} is already past target_steps={target_steps}."
        )
    trainer.scheduler.validate_runnable_range(trainer.global_step, target_steps)

    milestones = {
        int(config.schedule.warmup_end),
        int(config.schedule.densification_end),
        int(config.schedule.compaction_end),
        int(config.schedule.feature_compression_end),
        int(config.schedule.coordinate_compression_end),
        int(target_steps),
    }
    milestones = {step for step in milestones if trainer.global_step < step <= target_steps}
    rolling_ckpt: Optional[str] = None
    final_ckpt = os.path.join(ckpt_dir, f"stage_ckpt_step{target_steps}.pth")
    if trainer.global_step > 0 and os.path.exists(log_path):
        dropped_log_lines = _truncate_stage_log_for_resume(log_path, trainer.global_step)
        if dropped_log_lines:
            logger.info(
                "Truncated %d post-resume log entries beyond global_step=%d in %s",
                dropped_log_lines,
                trainer.global_step,
                log_path,
            )
        log_mode = "a"
    else:
        log_mode = "w"
    started = time.perf_counter()
    status = "running"
    log_handle: Optional[TextIO] = open(log_path, log_mode, encoding="utf-8")

    def save_checkpoint(step: int, rolling: bool) -> str:
        nonlocal rolling_ckpt
        path = os.path.join(ckpt_dir, f"stage_ckpt_step{step}.pth")
        _atomic_torch_save(trainer.capture_checkpoint(), path)
        with open(os.path.join(ckpt_dir, "LATEST.txt"), "w", encoding="utf-8") as handle:
            handle.write(path + "\n")
        if rolling_ckpt and rolling_ckpt != path and os.path.isfile(rolling_ckpt):
            os.remove(rolling_ckpt)
        rolling_ckpt = path if (rolling and step not in milestones) else None
        logger.info("Saved checkpoint global_step=%d -> %s", step, path)
        return path

    def emit_progress(last_entry: Optional[Dict[str, Any]], state: str) -> None:
        elapsed = prior_elapsed + (time.perf_counter() - started)
        done = int(trainer.global_step)
        step_rate = (done - json_manifest_start) / max(1e-6, time.perf_counter() - started)
        remaining = max(0, target_steps - done)
        eta = remaining / step_rate if step_rate > 0 else None
        latest_path = os.path.join(ckpt_dir, "LATEST.txt")
        latest = None
        if os.path.isfile(latest_path):
            with open(latest_path, "r", encoding="utf-8") as handle:
                latest = handle.read().strip() or None
        last_losses = last_entry.get("losses", {}) if last_entry is not None else {}
        payload = {
            "status": state,
            "global_step": done,
            "target_steps": int(target_steps),
            "num_gaussians": int(trainer.model.num_gaussians),
            "elapsed_sec": float(elapsed),
            "steps_per_sec": float(step_rate),
            "eta_sec": None if eta is None else float(eta),
            "current_stage": None if last_entry is None else last_entry.get("current_stage"),
            "total_loss": last_losses.get("total_loss"),
            "peak_gpu_memory_mb": float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)),
            "latest_checkpoint": latest,
        }
        _write_json(progress_path, payload)

    json_manifest_start = int(trainer.global_step)
    skipped_nonfinite_steps = 0
    skipped_grad_spike_steps = 0
    last_entry: Optional[Dict[str, Any]] = None
    last_logged_entry: Optional[Dict[str, Any]] = None
    try:
        if trainer.global_step == 0:
            logger.info(
                "Smol schedule: warmup_end=%d densification_end=%d compaction_end=%d "
                "feature_compression_end=%d coordinate_compression_end=%d target_steps=%d.",
                config.schedule.warmup_end,
                config.schedule.densification_end,
                config.schedule.compaction_end,
                config.schedule.feature_compression_end,
                config.schedule.coordinate_compression_end,
                target_steps,
            )
        while trainer.global_step < target_steps:
            next_step = trainer.global_step + 1
            collect_comp = (
                (next_step % log_interval == 0)
                or (next_step in milestones)
                or (
                    stage2_d1_interval > 0
                    and next_step >= stage2_d1_start_step
                    and next_step < int(config.schedule.densification_end)
                    and (stage2_d1_stop_step <= 0 or next_step <= stage2_d1_stop_step)
                    and ((next_step - stage2_d1_start_step) % stage2_d1_interval == 0)
                )
                or (
                    next_step
                    in (
                        int(config.schedule.compaction_end) + 1,
                        int(config.schedule.feature_compression_end) + 1,
                    )
                )
            )
            entry = trainer.run_single_iteration(collect_compression_metrics=collect_comp)
            if entry.get("skipped_nonfinite_grad"):
                skipped_nonfinite_steps += 1
            if entry.get("skipped_grad_spike"):
                skipped_grad_spike_steps += 1
            last_entry = entry
            losses = entry["losses"]
            step = int(entry["global_step"])
            if "total_loss" in losses:
                loss_value = float(losses["total_loss"])
                if not np.isfinite(loss_value):
                    raise RuntimeError(
                        f"Non-finite total_loss at global_step={step}: {loss_value}"
                    )
                test_psnr_val: Optional[float] = None
                if (
                    eval_interval > 0
                    and len(test_cams) > 0
                    and (step % eval_interval == 0 or step in milestones)
                ):
                    test_psnr_val = _evaluate_test_psnr_preserving_rng(
                        trainer=trainer,
                        test_cams=test_cams,
                        pipe=pipe,
                        use_prefilter=bool(config.use_prefilter),
                    )
                    logger.info(
                        "step %d/%d [EVAL] test_psnr=%.4f dB (%d views)",
                        step,
                        target_steps,
                        test_psnr_val,
                        len(test_cams),
                    )
                last_logged_entry = entry
                record = _json_ready_log(entry, test_psnr=test_psnr_val)
                assert log_handle is not None
                log_handle.write(json.dumps(record, sort_keys=True) + "\n")
            canon_evt = entry.get("canonicalization_event")
            if isinstance(canon_evt, dict) and canon_evt.get("applied"):
                logger.info(
                    "step %d/%d [CANONICALIZE] mode=%s N=%d permuted=%.1f%% old_rot_norm=%.2f "
                    "post_qw_max=%.1f%% cov_loss=%.5f col_loss=%.5f opa_loss=%.5f elapsed=%.1fs",
                    step,
                    target_steps,
                    canon_evt.get("rotation_mode"),
                    int(canon_evt.get("num_gaussians", 0)),
                    float(canon_evt.get("pct_permuted", 0.0)),
                    float(canon_evt.get("old_rot_out_norm", 0.0)),
                    float(canon_evt.get("pct_post_qw_max", 0.0)),
                    float(canon_evt.get("final_cov_loss", 0.0)),
                    float(canon_evt.get("final_color_loss", 0.0)),
                    float(canon_evt.get("final_opacity_loss", 0.0)),
                    float(canon_evt.get("elapsed_sec", 0.0)),
                )
            for evt_tag, evt_key in (
                ("STAGE2_D1_PRUNE", "stage2_d1_prune_event"),
                ("STAGE3_D1_PRUNE", "stage3_d1_prune_event"),
            ):
                d1_evt = entry.get("adc_event", {}).get(evt_key)
                if isinstance(d1_evt, dict) and d1_evt.get("triggered"):
                    logger.info(
                        "step %d/%d [%s] mode=%s thr=%.3e N: %d -> %d (-%d: dead=%d, active=%d/%d cap=%s) "
                        "train_l1=%.5f train_psnr=%.3f kept_score(p10=%.2e,p50=%.2e) scan=%.1fs",
                        step,
                        target_steps,
                        evt_tag,
                        d1_evt.get("mode"),
                        float(d1_evt.get("threshold", 0.0)),
                        int(d1_evt.get("num_before", 0)),
                        int(d1_evt.get("num_after", 0)),
                        int(d1_evt.get("num_pruned", 0)),
                        int(d1_evt.get("dead_pruned", 0)),
                        int(d1_evt.get("active_pruned", 0)),
                        int(d1_evt.get("active_below_threshold", 0)),
                        bool(d1_evt.get("cap_hit", False)),
                        float(d1_evt.get("train_l1", 0.0)),
                        float(d1_evt.get("train_psnr", 0.0)),
                        float(d1_evt.get("score_p10_kept", 0.0)),
                        float(d1_evt.get("score_p50_kept", 0.0)),
                        float(d1_evt.get("scan_seconds", 0.0)),
                    )
            should_log = (
                "total_loss" in losses
                and (
                    step % log_interval == 0
                    or entry["entered_new_stage"]
                    or entry["adc_event"]["triggered"]
                    or step == target_steps
                )
            )
            if should_log:
                log_handle.flush()
                rate_str = (
                    f" rate={float(losses['rate_loss']):.4f}"
                    if losses.get("rate_loss") is not None
                    else ""
                )
                logger.info(
                    "step %d/%d stage=%s N=%d loss=%.6f%s xyz_lr=%.6e added=%d pruned=%d",
                    step,
                    target_steps,
                    entry["current_stage"],
                    entry["num_gaussians"],
                    float(losses["total_loss"]),
                    rate_str,
                    float(entry["learning_rates"]["xyz"]),
                    int(entry["adc_event"].get("num_added", 0)),
                    int(entry["adc_event"].get("num_pruned", 0)),
                )
                emit_progress(entry, "running")
            trainer.history.clear()
            hit_interval = ckpt_interval > 0 and step % ckpt_interval == 0
            if step in milestones or hit_interval:
                save_checkpoint(step, rolling=hit_interval and step not in milestones)
        status = "completed"
    except Exception:
        status = "interrupted"
        logger.exception("Smol training interrupted at global_step=%d", trainer.global_step)
        raise
    finally:
        if log_handle is not None:
            log_handle.flush()
            log_handle.close()
        elapsed = prior_elapsed + (time.perf_counter() - started)
        entered_stages = list(trainer.scheduler.entered_stages)
        manifest = {
            "task": "smol_full_pipeline" if enable_full_compression else "smol_stage123",
            "status": status,
            "scene": os.path.abspath(dataset.source_path),
            "model_path": os.path.abspath(model_path),
            "resolution": int(dataset.resolution) if not isinstance(dataset.resolution, str) else dataset.resolution,
            "eval": bool(dataset.eval),
            "white_background": bool(dataset.white_background),
            "seed": int(seed),
            "target_steps": int(target_steps),
            "global_step": int(trainer.global_step),
            "lambda_opacity": float(trainer.config.schedule.lambda_opacity),
            "lambda_q": float(trainer.config.schedule.lambda_q),
            "min_opacity": float(trainer.config.prune.opacity_threshold),
            "override_lr_on_resume": bool(override_lr_on_resume),
            "mlp_dtype": mlp_dtype,
            "dedup_policy": dedup_policy,
            "checkpoint": os.path.abspath(final_ckpt) if status == "completed" else None,
            "resumed_from": resumed_from,
            "num_gaussians": int(trainer.model.num_gaussians),
            "init_gaussians": int(init_gaussians),
            "num_train_cameras": int(len(train_cams)),
            "num_test_cameras": int(len(test_cams)),
            "positional_encoding": positional_encoding,
            "aabb_update_mode": model.aabb_update_mode,
            "aabb_oob_policy": model.aabb_oob_policy,
            "octree_input_centered": bool(model.octree_input_centered),
            "mlp_oct_bias_init": mlp_oct_bias_init,
            "mlp_oct_activation": str(model.mlp_oct_activation),
            "mlp_oct_leaky_slope": float(model.mlp_oct_leaky_slope),
            "use_mlp_scaling": bool(model.use_mlp_scaling),
            "use_explicit_rotation": bool(model.use_explicit_rotation),
            "rotation_param_mode": str(model.rotation_param_mode),
            "rotation_canon_domain": str(rotation_canon_domain),
            "scale_param_mode": str(model.scale_param_mode),
            "canonicalize_at_step": canonicalize_at_step,
            "canonicalize_distill_steps": int(canonicalize_distill_steps),
            "canonicalize_rotation_mode": str(canonicalize_rotation_mode),
            "scale_step_mode": str(scale_step_mode),
            "compaction_prune_interval": trainer.scheduler.config.compaction_prune_interval,
            "opacity_avg_mode": opacity_avg_mode,
            "compaction_min_opacity": compaction_min_opacity,
            "rate_loss_norm_mode": rate_loss_norm_mode,
            "rate_loss_ref_channels": rate_loss_ref_channels,
            "feature_nll_start_step": feature_nll_start_step,
            "q_base_feature": q_base_feature,
            "q_base_scaling": q_base_scaling,
            "q_base_rotation": q_base_rotation,
            "gmm_components": int(gmm_components),
            "entropy_context_mode": str(entropy_context_mode),
            "pos_hidden_dim": int(pos_hidden_dim),
            "topology_refresh_interval": int(topology_refresh_interval),
            "q_base_s1": q_base_s1,
            "q_base_delta": q_base_delta,
            "use_prefilter": bool(config.use_prefilter),
            "opacity_use_checkpoint": bool(opacity_ckpt),
            "opacity_chunk_size": int(opacity_chunk),
            "opacity_reg_mode": opacity_reg_mode,
            "opacity_reg_detach_shared_mlps": bool(opacity_detach_shared),
            "invisible_steps_threshold": int(config.prune.invisible_steps_threshold),
            "log_scale_min": float(config.log_scale_min),
            "log_scale_max": float(trainer.config.log_scale_max),
            "grad_clip_norm": float(grad_clip_norm),
            "mlp_grad_clip_norm": float(mlp_grad_clip_norm),
            "skip_nonfinite_grad": bool(skip_nonfinite_grad),
            "skipped_nonfinite_grad_steps": int(skipped_nonfinite_steps),
            "grad_spike_skip_norm": float(grad_spike_skip_norm),
            "skipped_grad_spike_steps": int(skipped_grad_spike_steps),
            "log_scale_max_aspect": float(log_scale_max_aspect),
            "max_sampling_scale": (
                None
                if config.densify.max_sampling_scale is None
                else float(config.densify.max_sampling_scale)
            ),
            "max_distance_from_center": (
                None
                if config.prune.max_distance_from_center is None
                else float(config.prune.max_distance_from_center)
            ),
            "scene_center": [float(v) for v in config.prune.scene_center],
            "schedule": trainer.config.schedule.to_dict(),
            "elapsed_sec": float(elapsed),
            "peak_gpu_memory_mb": float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)),
            "peak_gpu_memory_reserved_mb": float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)),
            "densify_mode": "3dgs_clone_split",
            "densify_percent_dense": float(densify_percent_dense),
            "stage2_d1_start_step": int(stage2_d1_start_step),
            "stage2_d1_interval": int(stage2_d1_interval),
            "stage2_d1_stop_step": int(stage2_d1_stop_step),
            "stage2_d1_threshold": float(stage2_d1_prune_config.threshold) if stage2_d1_interval > 0 else 0.0,
            "depth_var_lambda": float(depth_compact_config.lambda_depth_var),
            "depth_var_interval": int(depth_compact_config.interval),
            "sparse_stage123_log": True,
            "feature_compression_entered": "FEATURE_COMPRESSION" in entered_stages,
            "coordinate_compression_entered": "COORDINATE_COMPRESSION" in entered_stages,
            "geometry_committed": bool(trainer.model.geometry_committed),
            "git_head": _git_head(),
            "stage_log": os.path.abspath(log_path),
            "zip_path": None,
            "rd_summary_path": None,
            "test_metrics": None,
        }
        final_global_step = int(trainer.global_step)
        progress_emitted = False
        _write_json(manifest_path, manifest)
        if status == "completed" and trainer.model.geometry_committed and export_zip_flag:
            try:
                from utils.smol_package_codec import export_smol_package

                zip_out_path = os.path.join(model_path, f"smol_model_{mlp_dtype}.zip")
                logger.info("Exporting standalone Smol-GS .zip package -> %s", zip_out_path)
                enc_out = export_smol_package(
                    model=trainer.model,
                    zip_path=zip_out_path,
                    mlp_dtype=mlp_dtype,
                    return_int_cdf_hashes=True,
                )
                manifest["zip_path"] = os.path.abspath(zip_out_path)
                rd_summary: Dict[str, Any] = {
                    "scene": os.path.abspath(dataset.source_path),
                    "model_path": os.path.abspath(model_path),
                    "global_step": int(trainer.global_step),
                    "lambda_opacity": float(trainer.config.schedule.lambda_opacity),
                    "lambda_q": float(trainer.config.schedule.lambda_q),
                    "mlp_dtype": mlp_dtype,
                    "num_gaussians": int(trainer.model.num_gaussians),
                    "zip_path": os.path.abspath(zip_out_path),
                    "size_breakdown": enc_out["size_breakdown"],
                    "nll_summary": enc_out["nll_summary"],
                    "encode_timings": enc_out["timings"],
                    "isolated_eval": None,
                }
                if len(test_cams) > 0:
                    num_test_views = len(test_cams)
                    emit_progress(last_logged_entry if last_logged_entry is not None else last_entry, status)
                    progress_emitted = True
                    # Release parent GPU tensors and CUDA cache blocks before spawning the isolated eval subprocess.
                    enc_out = None
                    train_cams = []
                    test_cams = []
                    scene_info = None
                    compression_hooks = None
                    trainer = None
                    model = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()
                    iso_eval_json = os.path.join(model_path, f"isolated_eval_{mlp_dtype}.json")
                    logger.info(
                        "Running isolated subprocess eval-zip on %d test views (%s)...",
                        num_test_views,
                        eval_protocol,
                    )
                    iso_res = _run_isolated_eval_zip(
                        zip_path=zip_out_path,
                        dataset=dataset,
                        use_prefilter=bool(config.use_prefilter),
                        eval_protocol=eval_protocol,
                        out_json_path=iso_eval_json,
                    )
                    rd_summary["isolated_eval"] = iso_res["evaluation"]
                    rd_summary["decode_timings"] = iso_res["decode_timings"]
                    rd_summary["decode_memory"] = iso_res["decode_memory"]
                    manifest["test_metrics"] = {
                        "num_views": int(iso_res["evaluation"]["num_views"]),
                        "psnr": float(iso_res["evaluation"]["psnr"]),
                        "ssim": float(iso_res["evaluation"]["ssim"]),
                        "lpips": float(iso_res["evaluation"]["lpips"]),
                        "png_uint8_metrics": iso_res["evaluation"].get("png_uint8_metrics"),
                        "rendering_fps": float(iso_res["evaluation"]["rendering_fps"]),
                    }
                _write_json(rd_summary_path, rd_summary)
                manifest["rd_summary_path"] = os.path.abspath(rd_summary_path)
                _write_json(manifest_path, manifest)
            except Exception:
                logger.exception("Package export / isolated evaluation failed after checkpoint was saved.")
        elif status == "completed" and len(test_cams) > 0:
            try:
                logger.info("Evaluating %d test views at global_step=%d", len(test_cams), final_global_step)
                manifest["test_metrics"] = evaluate_test_views(
                    trainer.model,
                    test_cams,
                    pipe,
                    trainer.bg_color,
                    use_prefilter=bool(config.use_prefilter),
                )
                _write_json(manifest_path, manifest)
            except Exception:
                logger.exception("Test-view evaluation failed after the checkpoint was saved.")
        if not progress_emitted:
            emit_progress(last_logged_entry if last_logged_entry is not None else last_entry, status)

    logger.info(
        "Smol training finished at global_step=%d. Checkpoint: %s",
        final_global_step,
        final_ckpt,
    )
    return final_ckpt


def _check_resume_manifest(
    manifest: Dict[str, Any],
    dataset: Any,
    seed: int,
    positional_encoding: str,
    config: Optional[SmolTrainerConfig] = None,
    allow_log_scale_max_override: bool = False,
) -> None:
    scene = os.path.abspath(manifest["scene"])
    if scene != os.path.abspath(dataset.source_path):
        raise ValueError(
            f"Resume scene mismatch: checkpoint manifest has {scene}, "
            f"current source is {os.path.abspath(dataset.source_path)}."
        )
    if int(manifest["resolution"]) != int(dataset.resolution):
        raise ValueError(
            f"Resume resolution mismatch: manifest {manifest['resolution']} vs {dataset.resolution}."
        )
    if int(manifest["seed"]) != int(seed):
        raise ValueError(f"Resume seed mismatch: manifest {manifest['seed']} vs {seed}.")
    if bool(manifest["eval"]) != bool(dataset.eval):
        raise ValueError("Resume eval split mismatch. Use the same --eval setting as the original run.")
    if bool(manifest.get("white_background", False)) != bool(dataset.white_background):
        raise ValueError("Resume white_background mismatch.")
    if manifest.get("positional_encoding") != positional_encoding:
        raise ValueError(
            f"Resume positional encoding mismatch: {manifest.get('positional_encoding')} vs {positional_encoding}."
        )
    if "use_mlp_scaling" in manifest and bool(manifest["use_mlp_scaling"]) != bool(
        getattr(dataset, "smol_use_mlp_scaling", True)
    ):
        raise ValueError(
            f"Resume use_mlp_scaling mismatch: {manifest['use_mlp_scaling']} vs "
            f"{getattr(dataset, 'smol_use_mlp_scaling', True)}."
        )
    if "use_explicit_rotation" in manifest and bool(manifest["use_explicit_rotation"]) != bool(
        getattr(dataset, "smol_use_explicit_rotation", False)
    ):
        raise ValueError(
            f"Resume use_explicit_rotation mismatch: {manifest['use_explicit_rotation']} vs "
            f"{getattr(dataset, 'smol_use_explicit_rotation', False)}."
        )
    if "scale_param_mode" in manifest and str(manifest["scale_param_mode"]) != str(
        getattr(dataset, "smol_scale_param_mode", "unordered_log")
    ):
        deferred_canon = (
            config is not None
            and config.canonicalize_at_step is not None
            and int(config.canonicalize_at_step) > 0
            and str(manifest["scale_param_mode"]) == "unordered_log"
            and str(getattr(dataset, "smol_scale_param_mode", "unordered_log")) == "canonical_ordered"
        )
        if not deferred_canon:
            raise ValueError(
                f"Resume scale_param_mode mismatch: {manifest['scale_param_mode']} vs "
                f"{getattr(dataset, 'smol_scale_param_mode', 'unordered_log')}."
            )
    if config is not None:
        if "use_prefilter" in manifest and bool(manifest["use_prefilter"]) != bool(config.use_prefilter):
            raise ValueError(
                f"Resume use_prefilter mismatch: {manifest['use_prefilter']} vs {config.use_prefilter}."
            )
        for key, current_val in (
            ("log_scale_min", config.log_scale_min),
            ("log_scale_max", config.log_scale_max),
            ("max_sampling_scale", config.densify.max_sampling_scale),
            ("max_distance_from_center", config.prune.max_distance_from_center),
        ):
            if key == "log_scale_max" and allow_log_scale_max_override:
                continue
            if key not in manifest:
                continue
            saved_val = manifest[key]
            if (saved_val is None) != (current_val is None):
                raise ValueError(f"Resume {key} mismatch: {saved_val} vs {current_val}.")
            if saved_val is not None and not math.isclose(
                float(saved_val), float(current_val), rel_tol=1e-6, abs_tol=1e-9
            ):
                raise ValueError(f"Resume {key} mismatch: {saved_val} vs {current_val}.")


@torch.no_grad()
def evaluate_test_views(
    model: SmolGaussianModel,
    test_cams: Sequence[Any],
    pipe: Any,
    bg_color: torch.Tensor,
    use_prefilter: bool = True,
) -> Dict[str, float]:
    """Render every test camera and report PSNR, SSIM, and LPIPS."""
    import lpips

    from gaussian_renderer.smol_renderer import render_smol
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    lpips_fn = lpips.LPIPS(net="vgg").to(model.device).eval()
    psnr_vals: List[float] = []
    ssim_vals: List[float] = []
    lpips_vals: List[float] = []
    for cam in test_cams:
        pkg = render_smol(cam, model, pipe, bg_color, use_prefilter=bool(use_prefilter), retain_grad=False)
        rendered = torch.clamp(pkg["render"], 0.0, 1.0)
        gt = torch.clamp(cam.original_image.to(rendered.device), 0.0, 1.0)
        psnr_vals.append(float(psnr(rendered.unsqueeze(0), gt.unsqueeze(0)).mean().item()))
        ssim_vals.append(float(ssim(rendered, gt).item()))
        lp_val = lpips_fn(rendered.unsqueeze(0) * 2.0 - 1.0, gt.unsqueeze(0) * 2.0 - 1.0)
        lpips_vals.append(float(lp_val.mean().item()))
    return {
        "num_views": int(len(test_cams)),
        "psnr": float(sum(psnr_vals) / max(1, len(psnr_vals))),
        "ssim": float(sum(ssim_vals) / max(1, len(ssim_vals))),
        "lpips": float(sum(lpips_vals) / max(1, len(lpips_vals))),
    }
