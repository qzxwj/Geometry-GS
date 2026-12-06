"""Smol-GS Stage 1-3 training entry used by train.py.

This module runs the existing SmolStageTrainer through Warm-up, Densification, and
Compaction, then stops at the feature-compression boundary. It does not implement
Stage 4 or Stage 5. A checkpoint saved at global_step == compaction_end has completed
exactly that many optimizer steps and has not entered feature compression.
"""

from __future__ import annotations

import json
import math
import os
import random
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


def _json_ready_log(entry: Dict[str, Any]) -> Dict[str, Any]:
    adc = entry["adc_event"]
    return {
        "global_step": int(entry["global_step"]),
        "current_stage": entry["current_stage"],
        "next_stage": entry["next_stage"],
        "entered_new_stage": bool(entry["entered_new_stage"]),
        "num_gaussians": int(entry["num_gaussians"]),
        "densification_enabled": bool(entry["densification_enabled"]),
        "pruning_enabled": bool(entry["pruning_enabled"]),
        "opacity_reg_enabled": bool(entry["opacity_reg_enabled"]),
        "feature_compression_enabled": bool(entry["feature_compression_enabled"]),
        "coordinate_compression_enabled": bool(entry["coordinate_compression_enabled"]),
        "lambda_opacity": float(entry["lambda_opacity"]),
        "lambda_q": float(entry["lambda_q"]),
        "total_loss": float(entry["losses"]["total_loss"]),
        "recon_loss": float(entry["losses"]["recon_loss"]),
        "opacity_loss": entry["losses"]["opacity_loss"],
        "learning_rate_xyz": float(entry["learning_rates"]["xyz"]),
        "camera_index": int(entry["camera_index"]),
        "adc_triggered": bool(adc["triggered"]),
        "did_densify": bool(adc["did_densify"]),
        "did_prune": bool(adc["did_prune"]),
        "num_added": int(adc.get("num_added", 0)),
        "num_pruned": int(adc.get("num_pruned", 0)),
        "clamped_log_scales": int(entry.get("clamped_log_scales", 0)),
        "out_of_bounds_pruned": int(adc.get("prune_stats", {}).get("out_of_bounds_count", 0)),
        "geometry_cache_version": int(entry["geometry_cache_version"]),
    }


def build_stage123_model(
    dataset: Any,
    opt: Any,
    seed: int,
    opacity_chunk_size: int,
) -> tuple:
    """Create an empty Smol model and return it with the resolved positional encoding."""
    if opacity_chunk_size < 1:
        raise ValueError(f"smol_opacity_chunk_size must be >= 1, got {opacity_chunk_size}.")
    positional_encoding = resolve_stage123_positional_encoding(dataset)
    aabb_mode = str(getattr(dataset, "smol_aabb_update_mode", "dynamic"))
    if aabb_mode not in ("dynamic", "frozen"):
        raise ValueError(f"Unsupported smol_aabb_update_mode {aabb_mode!r}.")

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
) -> SmolTrainerConfig:
    radius = float(scene_radius)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"scene_radius must be finite and positive, got {scene_radius}.")
    center = tuple(float(v) for v in scene_center)
    if len(center) != 3 or not all(math.isfinite(v) for v in center):
        raise ValueError(f"scene_center must be 3 finite floats, got {scene_center!r}.")
    bg = (1.0, 1.0, 1.0) if bool(dataset.white_background) else (0.0, 0.0, 0.0)
    schedule = SmolStageScheduleConfig(lambda_ssim=float(opt.lambda_dssim))
    return SmolTrainerConfig(
        schedule=schedule,
        densify=SmolDensificationConfig(
            gradient_threshold=float(opt.densify_grad_threshold),
            min_grad_observations=1,
            max_sampling_scale=2.0 * radius,
        ),
        prune=SmolPruningConfig(
            opacity_threshold=float(opt.min_opacity),
            invisible_steps_threshold=resolve_invisible_steps_threshold(int(num_train_cameras)),
            max_distance_from_center=100.0 * radius,
            scene_center=center,
        ),
        opacity_reg=SmolOpacityRegularizationConfig(
            lambda_opacity=schedule.lambda_opacity,
            chunk_size=int(opacity_chunk_size),
            use_checkpoint=bool(opacity_use_checkpoint),
            mode="full",
        ),
        use_prefilter=bool(use_prefilter),
        grad_space="viewspace",
        bg_color=bg,
        seed=int(seed),
        require_octree_pe=True,
        log_scale_min=-12.0,
        log_scale_max=5.0,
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


def run_smol_stage_training(
    cli_args: Any,
    dataset: Any,
    opt: Any,
    pipe: Any,
    logger: Any,
) -> str:
    """Train Stage 1-3 from train.py and return the final checkpoint path."""
    if not torch.cuda.is_available():
        raise RuntimeError("Smol Stage 1-3 training requires CUDA.")
    if not getattr(dataset, "source_path", ""):
        raise ValueError("Smol training requires --source_path / -s.")
    if not getattr(dataset, "model_path", ""):
        raise ValueError("Smol training requires --model_path / -m.")

    seed = int(cli_args.smol_seed)
    target_steps = int(cli_args.smol_target_steps)
    log_interval = int(cli_args.smol_log_interval)
    ckpt_interval = int(cli_args.smol_checkpoint_interval)
    opacity_chunk = int(cli_args.smol_opacity_chunk_size)
    opacity_ckpt = bool(cli_args.smol_opacity_use_checkpoint)
    use_prefilter = not bool(getattr(cli_args, "smol_disable_prefilter", False))
    if log_interval < 1:
        raise ValueError(f"smol_log_interval must be >= 1, got {log_interval}.")
    if ckpt_interval < 0:
        raise ValueError(f"smol_checkpoint_interval must be >= 0, got {ckpt_interval}.")

    model_path = dataset.model_path
    ckpt_dir = os.path.join(model_path, "checkpoints")
    log_path = os.path.join(model_path, "stage_log.jsonl")
    progress_path = os.path.join(model_path, "progress.json")
    manifest_path = os.path.join(model_path, "smol_run_manifest.json")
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
    )
    assert_smol_stage123_target(target_steps, config.schedule)

    logger.info(
        "Smol Stage 1-3 entry: target_steps=%d, compaction_end=%d, seed=%d, prefilter=%s, octree PE required.",
        target_steps,
        config.schedule.compaction_end,
        seed,
        use_prefilter,
    )
    logger.info(
        "Cameras: train=%d test=%d, resolution=%s, scene_radius=%.6f, scene_center=%s",
        len(train_cams),
        len(test_cams),
        dataset.resolution,
        spatial_lr_scale,
        [round(v, 3) for v in scene_center],
    )

    model, positional_encoding = build_stage123_model(
        dataset=dataset,
        opt=opt,
        seed=seed,
        opacity_chunk_size=opacity_chunk,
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

    trainer = SmolStageTrainer(model, train_cams, pipe, config)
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
            _check_resume_manifest(prior_manifest, dataset, seed, positional_encoding, config)
            prior_elapsed = float(prior_manifest.get("elapsed_sec", 0.0))
        restored = trainer.load_checkpoint(resumed_from)
        logger.info("Restored Smol checkpoint %s at global_step=%d", resumed_from, restored)

    if trainer.global_step > target_steps:
        raise ValueError(
            f"Checkpoint global_step={trainer.global_step} is already past target_steps={target_steps}."
        )
    trainer.scheduler.validate_runnable_range(trainer.global_step, target_steps)

    milestones = {
        int(config.schedule.warmup_end),
        int(config.schedule.densification_end),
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
        payload = {
            "status": state,
            "global_step": done,
            "target_steps": int(target_steps),
            "num_gaussians": int(trainer.model.num_gaussians),
            "elapsed_sec": float(elapsed),
            "steps_per_sec": float(step_rate),
            "eta_sec": None if eta is None else float(eta),
            "current_stage": None if last_entry is None else last_entry.get("current_stage"),
            "total_loss": None if last_entry is None else last_entry["losses"]["total_loss"],
            "peak_gpu_memory_mb": float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)),
            "latest_checkpoint": latest,
        }
        _write_json(progress_path, payload)

    json_manifest_start = int(trainer.global_step)
    last_entry: Optional[Dict[str, Any]] = None
    try:
        if trainer.global_step == 0:
            logger.info(
                "Stage 1-3 schedule: warmup_end=%d densification_end=%d compaction_end=%d. "
                "Stopping at %d leaves feature compression unentered.",
                config.schedule.warmup_end,
                config.schedule.densification_end,
                config.schedule.compaction_end,
                target_steps,
            )
        while trainer.global_step < target_steps:
            entry = trainer.run_single_iteration()
            last_entry = entry
            loss_value = float(entry["losses"]["total_loss"])
            if not np.isfinite(loss_value):
                raise RuntimeError(
                    f"Non-finite total_loss at global_step={entry['global_step']}: {loss_value}"
                )
            record = _json_ready_log(entry)
            assert log_handle is not None
            log_handle.write(json.dumps(record, sort_keys=True) + "\n")
            step = int(entry["global_step"])
            should_log = (
                step % log_interval == 0
                or entry["entered_new_stage"]
                or entry["adc_event"]["triggered"]
                or step == target_steps
            )
            if should_log:
                log_handle.flush()
                logger.info(
                    "step %d/%d stage=%s N=%d loss=%.6f xyz_lr=%.6e added=%d pruned=%d",
                    step,
                    target_steps,
                    entry["current_stage"],
                    entry["num_gaussians"],
                    loss_value,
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
        logger.exception("Smol Stage 1-3 training interrupted at global_step=%d", trainer.global_step)
        raise
    finally:
        if log_handle is not None:
            log_handle.flush()
            log_handle.close()
        elapsed = prior_elapsed + (time.perf_counter() - started)
        manifest = {
            "task": "smol_stage123",
            "status": status,
            "scene": os.path.abspath(dataset.source_path),
            "model_path": os.path.abspath(model_path),
            "resolution": int(dataset.resolution) if not isinstance(dataset.resolution, str) else dataset.resolution,
            "eval": bool(dataset.eval),
            "white_background": bool(dataset.white_background),
            "seed": int(seed),
            "target_steps": int(target_steps),
            "global_step": int(trainer.global_step),
            "checkpoint": os.path.abspath(final_ckpt) if status == "completed" else None,
            "resumed_from": resumed_from,
            "num_gaussians": int(trainer.model.num_gaussians),
            "init_gaussians": int(init_gaussians),
            "num_train_cameras": int(len(train_cams)),
            "num_test_cameras": int(len(test_cams)),
            "positional_encoding": positional_encoding,
            "aabb_update_mode": model.aabb_update_mode,
            "use_prefilter": bool(config.use_prefilter),
            "opacity_use_checkpoint": bool(opacity_ckpt),
            "opacity_chunk_size": int(opacity_chunk),
            "invisible_steps_threshold": int(config.prune.invisible_steps_threshold),
            "log_scale_min": float(config.log_scale_min),
            "log_scale_max": float(config.log_scale_max),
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
            "schedule": config.schedule.to_dict(),
            "elapsed_sec": float(elapsed),
            "peak_gpu_memory_mb": float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)),
            "feature_compression_entered": False,
            "git_head": _git_head(),
            "stage_log": os.path.abspath(log_path),
            "test_metrics": None,
        }
        _write_json(manifest_path, manifest)
        if status == "completed" and len(test_cams) > 0:
            try:
                logger.info("Evaluating %d test views at global_step=%d", len(test_cams), trainer.global_step)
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
        emit_progress(last_entry, status)

    logger.info(
        "Stage 1-3 finished at global_step=%d. Feature compression was not executed. Checkpoint: %s",
        trainer.global_step,
        final_ckpt,
    )
    return final_ckpt


def _check_resume_manifest(
    manifest: Dict[str, Any],
    dataset: Any,
    seed: int,
    positional_encoding: str,
    config: Optional[SmolTrainerConfig] = None,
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
