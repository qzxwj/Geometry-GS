"""Independent acceptance for a real Smol-GS Stage 1-3 20k checkpoint.

The checker loads the file from disk in a fresh process, rebuilds the trainer from
the scene named by the manifest, and refuses a checkpoint whose optimizer, sampler,
or scheduler bookkeeping is inconsistent with 20,000 executed Stage 1-3 steps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.smol_attribute_decoder import build_augmented_feature, compute_viewing_information
from scene.smol_gaussian_model import SmolGaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.smol_scheduler import SmolStageTrainer
from utils.smol_stage_entry import (
    PAPER_COMPACTION_END,
    _trainer_config,
    build_stage123_model,
    evaluate_test_views,
    simulate_camera_sampler,
    simulate_stage123_scheduler,
)
from utils.system_utils import mkdir_p


TABLE_A5 = {
    "xyz": {"lr_init": 2e-4, "lr_final": 1e-5, "max_steps": 30000},
    "feature": {"lr_init": 7.5e-3, "lr_final": 7.5e-3, "max_steps": 30000},
    "scaling_controller": {"lr_init": 1e-2, "lr_final": 2e-3, "max_steps": 30000},
    "mlp_opacity": {"lr_init": 2e-3, "lr_final": 2e-5, "max_steps": 30000},
    "mlp_color": {"lr_init": 8e-3, "lr_final": 5e-5, "max_steps": 30000},
    "mlp_rotation": {"lr_init": 4e-3, "lr_final": 4e-3, "max_steps": 30000},
    "mlp_scaling": {"lr_init": 4e-3, "lr_final": 4e-3, "max_steps": 30000},
    "mlp_oct": {"lr_init": 8e-3, "lr_final": 8e-3, "max_steps": 30000},
}

# Tightened floors to reject degraded runs (e.g. over-pruned background < 24.4 dB).
PSNR_FLOOR = 24.5
SSIM_FLOOR = 0.85
MIN_GAUSSIANS = 10_000


def _fail(errors: List[str], message: str) -> None:
    errors.append(message)


def _brief_mismatch(name: str, got: Any, expected: Any) -> str:
    if type(got) != type(expected):
        return f"{name} type {type(got).__name__} vs {type(expected).__name__}"
    if isinstance(got, dict) and isinstance(expected, dict):
        parts: List[str] = []
        for key in sorted(set(got) | set(expected), key=str):
            if key not in got:
                parts.append(f"{key} missing")
            elif key not in expected:
                parts.append(f"{key} unexpected")
            elif got[key] != expected[key]:
                child = _brief_mismatch(str(key), got[key], expected[key])
                parts.append(child)
        return f"{name}: " + "; ".join(parts[:8])
    got_text = repr(got)
    expected_text = repr(expected)
    if len(got_text) > 180:
        got_text = got_text[:180] + "..."
    if len(expected_text) > 180:
        expected_text = expected_text[:180] + "..."
    return f"{name} got {got_text} expected {expected_text}"


def _near(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def _check_cpu_payload(payload: Dict[str, Any], errors: List[str]) -> None:
    if payload.get("format_name") != "smol_gs_stage_checkpoint":
        _fail(errors, f"format_name={payload.get('format_name')!r}")
    if int(payload.get("format_version", -1)) != 1:
        _fail(errors, f"stage format_version={payload.get('format_version')!r}")
    if int(payload.get("global_step", -1)) != PAPER_COMPACTION_END:
        _fail(errors, f"global_step={payload.get('global_step')!r}, expected {PAPER_COMPACTION_END}")
    if payload.get("current_stage") != "FEATURE_COMPRESSION":
        _fail(
            errors,
            "current_stage at global_step 20000 must name the next stage FEATURE_COMPRESSION, "
            f"got {payload.get('current_stage')!r}",
        )

    model_state = payload.get("model_state")
    if not isinstance(model_state, dict):
        _fail(errors, "model_state missing")
        return
    if model_state.get("format_name") != "smol_gs_abstract_gaussian":
        _fail(errors, f"model format_name={model_state.get('format_name')!r}")
    if int(model_state.get("format_version", -1)) != 3:
        _fail(errors, f"model format_version={model_state.get('format_version')!r}")
    if model_state.get("decoder_version") != "smol_gs_v3_step3":
        _fail(errors, f"decoder_version={model_state.get('decoder_version')!r}")
    if int(model_state.get("iteration", -1)) != PAPER_COMPACTION_END:
        _fail(errors, f"model iteration={model_state.get('iteration')!r}")
    config = model_state.get("config", {})
    if config.get("pos_encoding_mode") != "octree_code":
        _fail(errors, f"pos_encoding_mode={config.get('pos_encoding_mode')!r}")
    if config.get("aabb_update_mode") != "dynamic":
        _fail(errors, f"aabb_update_mode={config.get('aabb_update_mode')!r}")
    params = model_state.get("params", {})
    for name in ("xyz", "feature", "scaling_controller"):
        tensor = params.get(name)
        if not torch.is_tensor(tensor):
            _fail(errors, f"missing param {name}")
            continue
        if not bool(torch.isfinite(tensor).all().item()):
            _fail(errors, f"param {name} contains NaN or Inf")
    xyz = params.get("xyz")
    if torch.is_tensor(xyz):
        n_pts = int(xyz.shape[0])
        if n_pts < MIN_GAUSSIANS:
            _fail(errors, f"num_gaussians={n_pts} is below the collapse floor {MIN_GAUSSIANS}")
    lr_configs = model_state.get("lr_configs", {})
    for name, expected in TABLE_A5.items():
        got = lr_configs.get(name)
        if not isinstance(got, dict):
            _fail(errors, f"missing lr config {name}")
            continue
        for key, value in expected.items():
            if not _near(got[key], value, tol=1e-6):
                _fail(errors, f"lr_configs[{name}][{key}]={got[key]} expected {value}")
    groups = model_state.get("optimizer", {}).get("param_groups", [])
    names = [g.get("name") for g in groups]
    if set(names) != set(TABLE_A5):
        _fail(errors, f"optimizer groups {names}")

    scheduler_state = payload.get("scheduler_state")
    expected_sched = simulate_stage123_scheduler(PAPER_COMPACTION_END)
    if scheduler_state != expected_sched:
        _fail(errors, "scheduler_state does not match a full uninterrupted Stage 1-3 replay")
        _fail(errors, _brief_mismatch("scheduler", scheduler_state, expected_sched))
    sampler = payload.get("camera_sampler_state", {})
    if "num_cameras" in sampler and "seed" in sampler:
        expected_sampler = simulate_camera_sampler(
            int(sampler["num_cameras"]),
            int(sampler["seed"]),
            PAPER_COMPACTION_END,
        )
        for key in ("num_cameras", "seed", "epoch", "cursor"):
            if sampler.get(key) != expected_sampler.get(key):
                _fail(errors, f"camera sampler {key}={sampler.get(key)!r}, expected {expected_sampler.get(key)!r}")
        if sampler.get("order") != expected_sampler.get("order"):
            _fail(errors, "camera sampler order is not the order after exactly 20000 draws")
        if sampler.get("rng_state") != expected_sampler.get("rng_state"):
            _fail(errors, "camera sampler rng_state is not the state after exactly 20000 draws")
    else:
        _fail(errors, "camera sampler state is incomplete")


def _adam_step(value: Any) -> int:
    if torch.is_tensor(value):
        return int(value.item())
    return int(value)


def _mean_opacity(model: SmolGaussianModel, camera: Any) -> float:
    decoder = model.attribute_decoder
    cam_center = camera.camera_center.to(device=model.device, dtype=model._xyz.dtype)
    octree_code = model.compute_octree_positional_code()
    total = 0.0
    count = 0
    chunk = 262144
    with torch.no_grad():
        for start in range(0, model.num_gaussians, chunk):
            end = min(start + chunk, model.num_gaussians)
            xyz = model._xyz[start:end]
            feat = model._feature[start:end]
            code = octree_code[start:end]
            vdir, vdist = compute_viewing_information(xyz, cam_center, eps=decoder.view_eps)
            oct_emb, _ = decoder.resolve_octree_embedding(
                num_gaussians=xyz.shape[0],
                dtype=feat.dtype,
                device=feat.device,
                pos_encoding_mode=model.pos_encoding_mode,
                octree_code=code,
            )
            aug = build_augmented_feature(feat, vdir, vdist, oct_emb)
            opacity = torch.abs(decoder.mlp_opacity(aug)).squeeze(-1)
            total += float(opacity.sum().item())
            count += int(opacity.numel())
    return total / max(1, count)


def accept_checkpoint(checkpoint_path: str, manifest_path: str) -> Dict[str, Any]:
    errors: List[str] = []
    payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint is not a dict: {type(payload).__name__}")
    _check_cpu_payload(payload, errors)

    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("status") != "completed":
        _fail(errors, f"manifest status={manifest.get('status')!r}")
    if int(manifest.get("global_step", -1)) != PAPER_COMPACTION_END:
        _fail(errors, f"manifest global_step={manifest.get('global_step')!r}")
    if int(manifest.get("target_steps", -1)) != PAPER_COMPACTION_END:
        _fail(errors, f"manifest target_steps={manifest.get('target_steps')!r}")
    if os.path.abspath(manifest.get("checkpoint", "")) != os.path.abspath(checkpoint_path):
        _fail(errors, "manifest checkpoint path does not point at the file being checked")
    scene = manifest.get("scene", "")
    if not scene or not os.path.isdir(scene):
        _fail(errors, f"manifest scene is not a directory: {scene}")
    if os.path.basename(os.path.normpath(scene)) != "truck":
        _fail(errors, f"official 20k acceptance expects the tandt/truck scene, got {scene}")
    if int(manifest.get("resolution", -1)) != 2:
        _fail(errors, f"official 20k acceptance expects resolution 2, got {manifest.get('resolution')}")
    if not bool(manifest.get("eval", False)):
        _fail(errors, "official 20k acceptance expects the eval split")

    log_path = manifest.get("stage_log")
    clamped_log_scales_total = 0
    clamped_log_scales_steps = 0
    out_of_bounds_pruned_total = 0
    if not log_path or not os.path.isfile(log_path):
        _fail(errors, "stage_log.jsonl missing")
    else:
        saw_500 = False
        saw_15000 = False
        saw_20000 = False
        compression_on = False
        expected_step = 1
        step_mismatch = False
        warmup_init_n = manifest.get("init_gaussians")
        warmup_n_changed = False
        row_count = 0
        with open(log_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row_count += 1
                row = json.loads(line)
                step = int(row["global_step"])
                if step != expected_step and not step_mismatch:
                    step_mismatch = True
                    _fail(errors, f"stage_log.jsonl non-contiguous or duplicate step: got {step}, expected {expected_step}")
                expected_step += 1
                if 1 <= step <= 500 and warmup_init_n is not None:
                    if int(row["num_gaussians"]) != int(warmup_init_n):
                        warmup_n_changed = True
                clamped_here = int(row.get("clamped_log_scales", 0))
                if clamped_here > 0:
                    clamped_log_scales_total += clamped_here
                    clamped_log_scales_steps += 1
                out_of_bounds_pruned_total += int(row.get("out_of_bounds_pruned", 0))
                if row.get("feature_compression_enabled") or row.get("coordinate_compression_enabled"):
                    compression_on = True
                if step == 501 and row.get("current_stage") == "DENSIFICATION" and row.get("entered_new_stage"):
                    saw_500 = True
                if step == 15001 and row.get("current_stage") == "COMPACTION" and row.get("entered_new_stage"):
                    saw_15000 = True
                if step == PAPER_COMPACTION_END:
                    saw_20000 = True
                    if row.get("current_stage") != "COMPACTION":
                        _fail(errors, f"log step 20000 stage={row.get('current_stage')!r}")
        if row_count != PAPER_COMPACTION_END:
            _fail(errors, f"stage_log.jsonl row_count={row_count}, expected {PAPER_COMPACTION_END}")
        if warmup_n_changed:
            _fail(errors, f"Warm-up steps 1..500 mutated num_gaussians away from init_gaussians={warmup_init_n}")
        if compression_on:
            _fail(errors, "stage log enabled feature or coordinate compression")
        if not (saw_500 and saw_15000 and saw_20000):
            _fail(
                errors,
                "stage log boundary records missing: "
                f"densify_entry={saw_500} compaction_entry={saw_15000} final={saw_20000}",
            )

    metrics = None
    mean_opacity = None
    blocked = None
    if not errors:
        parser = argparse.ArgumentParser()
        lp = ModelParams(parser)
        op = OptimizationParams(parser)
        pp = PipelineParams(parser)
        cmd = ["-s", scene, "-m", manifest["model_path"], "--eval", "--resolution", "2"]
        if manifest.get("white_background"):
            cmd.append("--white_background")
        args = parser.parse_args(cmd)
        dataset = lp.extract(args)
        opt = op.extract(args)
        pipe = pp.extract(args)
        scene_info = sceneLoadTypeCallbacks["Colmap"](
            dataset.source_path, dataset.images, dataset.eval, dataset.lod
        )
        train_cams = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
        test_cams = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)
        if len(train_cams) != int(payload["camera_sampler_state"]["num_cameras"]):
            _fail(errors, "reloaded training-camera count does not match the checkpoint sampler")
        if len(test_cams) < 1:
            _fail(errors, "truck eval split produced no test cameras")
        expected_init_pts = len(scene_info.point_cloud.points)
        if int(manifest.get("init_gaussians", -1)) != expected_init_pts:
            _fail(
                errors,
                f"manifest init_gaussians={manifest.get('init_gaussians')!r} != raw SfM count {expected_init_pts}",
            )

        scene_radius = float(scene_info.nerf_normalization["radius"])
        scene_center = tuple(float(-v) for v in scene_info.nerf_normalization["translate"])
        use_prefilter = bool(manifest.get("use_prefilter", True))

        model, _ = build_stage123_model(
            dataset=dataset,
            opt=opt,
            seed=int(manifest["seed"]),
            opacity_chunk_size=int(manifest.get("opacity_chunk_size", 262144)),
        )
        init_gen = torch.Generator(device="cuda").manual_seed(int(manifest["seed"]) + 42)
        model.create_from_pcd(
            scene_info.point_cloud,
            spatial_lr_scale=scene_radius,
            generator=init_gen,
        )
        model.training_setup(opt)
        config = _trainer_config(
            opt=opt,
            dataset=dataset,
            seed=int(manifest["seed"]),
            opacity_chunk_size=int(manifest.get("opacity_chunk_size", 262144)),
            opacity_use_checkpoint=bool(manifest.get("opacity_use_checkpoint", False)),
            num_train_cameras=len(train_cams),
            scene_radius=scene_radius,
            scene_center=scene_center,
            use_prefilter=use_prefilter,
        )
        trainer = SmolStageTrainer(model, train_cams, pipe, config)
        restored = trainer.load_checkpoint(checkpoint_path)
        if restored != PAPER_COMPACTION_END or trainer.global_step != PAPER_COMPACTION_END:
            _fail(errors, f"cold load restored global_step={restored}")
        trainer.model.validate_dynamic_state(check_optimizer=True)

        for group in trainer.model.optimizer.param_groups:
            for param in group["params"]:
                state = trainer.model.optimizer.state.get(param)
                if not state or "step" not in state:
                    _fail(errors, f"Optimizer group {group['name']} is missing Adam step")
                    continue
                observed = _adam_step(state["step"])
                if observed != PAPER_COMPACTION_END:
                    _fail(errors, f"Group {group['name']} Adam step={observed}, expected {PAPER_COMPACTION_END}")

        for group in trainer.model.optimizer.param_groups:
            name = group["name"]
            expected_lr = trainer.scheduler.expected_eq9_lr(
                lr_init=float(trainer.model._lr_configs[name]["lr_init"]),
                lr_end=float(trainer.model._lr_configs[name]["lr_final"]),
                global_step=PAPER_COMPACTION_END,
                max_steps=int(trainer.model._lr_configs[name]["max_steps"]),
            )
            if not math.isclose(float(group["lr"]), expected_lr, rel_tol=1e-7, abs_tol=1e-12):
                _fail(errors, f"LR {name}={group['lr']} expected Eq9 {expected_lr}")

        xyz_before = trainer.model._xyz.detach().clone()
        try:
            trainer.run_single_iteration()
            blocked = False
            _fail(errors, "step 20000 executed instead of raising NotImplementedError")
        except NotImplementedError:
            blocked = True
        if trainer.global_step != PAPER_COMPACTION_END:
            _fail(errors, f"blocked step changed global_step to {trainer.global_step}")
        if not torch.equal(trainer.model._xyz, xyz_before):
            _fail(errors, "blocked step mutated xyz")

        if not errors:
            metrics = evaluate_test_views(
                trainer.model,
                test_cams,
                pipe,
                trainer.bg_color,
                use_prefilter=bool(trainer.config.use_prefilter),
            )
            if metrics["psnr"] < PSNR_FLOOR:
                _fail(errors, f"test PSNR {metrics['psnr']:.4f} < {PSNR_FLOOR}")
            if metrics["ssim"] < SSIM_FLOOR:
                _fail(errors, f"test SSIM {metrics['ssim']:.4f} < {SSIM_FLOOR}")
            mean_opacity = _mean_opacity(trainer.model, test_cams[0])
            if mean_opacity < 1e-3:
                _fail(errors, f"mean opacity {mean_opacity} indicates collapse")

    model_state = payload.get("model_state") if isinstance(payload, dict) else None
    params_dict = model_state.get("params", {}) if isinstance(model_state, dict) else {}
    xyz = params_dict.get("xyz")
    sc = params_dict.get("scaling_controller")
    guards = payload.get("trainer_guards", {}) if isinstance(payload, dict) else {}
    log_s_max_bound = float(guards.get("log_scale_max", manifest.get("log_scale_max", 5.0)))
    log_s_min_bound = float(guards.get("log_scale_min", manifest.get("log_scale_min", -12.0)))
    log_s_at_max = int((sc >= log_s_max_bound - 1e-4).sum().item()) if torch.is_tensor(sc) else -1
    log_s_at_min = int((sc <= log_s_min_bound + 1e-4).sum().item()) if torch.is_tensor(sc) else -1
    scheduler_state = payload.get("scheduler_state") if isinstance(payload, dict) else None
    entered_stages = list(scheduler_state.get("entered_stages", [])) if isinstance(scheduler_state, dict) else []
    report = {
        "checkpoint": os.path.abspath(checkpoint_path),
        "manifest": os.path.abspath(manifest_path),
        "passed": len(errors) == 0,
        "errors": errors,
        "global_step": int(payload.get("global_step", -1)) if isinstance(payload, dict) else -1,
        "num_gaussians": int(xyz.shape[0]) if torch.is_tensor(xyz) else -1,
        "entered_stages": entered_stages,
        "feature_compression_executed": "FEATURE_COMPRESSION" in entered_stages,
        "next_step_blocked": blocked,
        "test_metrics": metrics,
        "mean_opacity": mean_opacity,
        "clamped_log_scales_total": int(clamped_log_scales_total),
        "clamped_log_scales_steps": int(clamped_log_scales_steps),
        "out_of_bounds_pruned_total": int(out_of_bounds_pruned_total),
        "log_s_at_max_count": log_s_at_max,
        "log_s_at_min_count": log_s_at_min,
        "psnr_floor": PSNR_FLOOR,
        "ssim_floor": SSIM_FLOOR,
    }
    report_path = os.path.join(os.path.dirname(os.path.dirname(checkpoint_path)), "acceptance_20k.json")
    mkdir_p(os.path.dirname(report_path))
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    report["report_path"] = report_path
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    args = parser.parse_args()
    report = accept_checkpoint(args.checkpoint, args.manifest)
    print(json.dumps({k: report[k] for k in ("passed", "errors", "test_metrics", "num_gaussians", "report_path")}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
