"""Unified Rate-Distortion (RD) Experiment & Provenance Manager (Step 7.2).

Loads configs/rd_protocol/*.yaml, enforces cross-method fairness constraints,
builds exact CLI invocations for HAC++ and Smol-GS, initializes unique traceable
experiment directories (`exp_config.resolved.json` + `registry.jsonl`),
packages HAC++ artifacts equivalently for fair byte-size comparison, and
normalizes completed runs into unified RD CSV/JSON tables.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_DIR = os.path.join(REPO_ROOT, "configs", "rd_protocol")
SUPPORTED_METHODS = ("hac_plus", "smol_gs", "geometry_gs_step1", "geometry_gs")
SMOL_LIKE_METHODS = ("smol_gs", "geometry_gs_step1", "geometry_gs")
EXPERIMENT_SUBDIRS = ("checkpoints", "compressed", "metrics", "logs", "renders")


def _read_yaml(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing RD protocol config file: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}.")
    return data


def _atomic_write_json(path: str, payload: Any) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def load_rd_protocol(config_dir: str = DEFAULT_CONFIG_DIR) -> Dict[str, Any]:
    """Load and cross-validate protocol.yaml, datasets.yaml, and method YAML configs."""
    abs_dir = os.path.abspath(config_dir)
    protocol = _read_yaml(os.path.join(abs_dir, "protocol.yaml"))
    datasets_doc = _read_yaml(os.path.join(abs_dir, "datasets.yaml"))
    hac_doc = _read_yaml(os.path.join(abs_dir, "methods", "hac_plus.yaml"))
    smol_doc = _read_yaml(os.path.join(abs_dir, "methods", "smol_gs.yaml"))
    methods_map: Dict[str, Any] = {
        "hac_plus": hac_doc,
        "smol_gs": smol_doc,
    }
    step1_yaml = os.path.join(abs_dir, "methods", "geometry_gs_step1.yaml")
    if os.path.isfile(step1_yaml):
        methods_map["geometry_gs_step1"] = _read_yaml(step1_yaml)
    geom_yaml = os.path.join(abs_dir, "methods", "geometry_gs.yaml")
    if os.path.isfile(geom_yaml):
        methods_map["geometry_gs"] = _read_yaml(geom_yaml)

    datasets = datasets_doc.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("datasets.yaml must define a non-empty 'datasets' mapping.")

    for ds_name, ds_cfg in datasets.items():
        for req in ("type", "source_root", "scenes", "images", "resolution", "white_background", "eval", "lod"):
            if req not in ds_cfg:
                raise ValueError(f"Dataset {ds_name!r} missing required key {req!r}.")
        if ds_cfg["type"] not in ("colmap", "blender"):
            raise ValueError(f"Dataset {ds_name!r} has invalid type {ds_cfg['type']!r}.")
        if not ds_cfg["scenes"]:
            raise ValueError(f"Dataset {ds_name!r} has empty scenes list.")

    for m_name, m_doc in methods_map.items():
        if "method" not in m_doc or "fixed_params" not in m_doc or "rate_points" not in m_doc:
            raise ValueError(f"Method config {m_name!r} missing 'method', 'fixed_params', or 'rate_points'.")
        if not m_doc["rate_points"]:
            raise ValueError(f"Method config {m_name!r} defines no rate_points.")

    for ds_name in datasets:
        if ds_name not in hac_doc.get("dataset_params", {}):
            raise ValueError(f"hac_plus.yaml missing dataset_params for dataset {ds_name!r}.")

    return {
        "config_dir": abs_dir,
        "protocol": protocol,
        "datasets": datasets,
        "methods": methods_map,
    }


def resolve_scene_settings(
    bundle: Dict[str, Any],
    dataset_name: str,
    scene_name: str,
    resolution_mode: str = "protocol_default",
    resolution_override: Optional[int] = None,
    images_override: Optional[str] = None,
    white_background_override: Optional[bool] = None,
) -> Dict[str, Any]:
    """Resolve locked dataset/scene camera, resolution, split, and background parameters."""
    datasets = bundle["datasets"]
    if dataset_name not in datasets:
        raise KeyError(f"Unknown dataset {dataset_name!r}. Valid: {sorted(datasets.keys())}")
    ds = datasets[dataset_name]
    if scene_name not in ds["scenes"]:
        raise KeyError(f"Unknown scene {scene_name!r} in dataset {dataset_name!r}. Valid: {ds['scenes']}")
    if resolution_mode not in ("protocol_default", "standard_3dgs", "hac_1600cap"):
        raise ValueError(f"Unsupported resolution_mode {resolution_mode!r}.")

    images_dir = str(ds["images"])
    resolution = int(ds["resolution"])
    ov = (ds.get("scene_overrides") or {}).get(scene_name, {})
    if resolution_mode == "protocol_default":
        if "images" in ov:
            images_dir = str(ov["images"])
        if "resolution" in ov:
            resolution = int(ov["resolution"])
    elif resolution_mode == "standard_3dgs":
        if "standard_3dgs_images" in ov:
            images_dir = str(ov["standard_3dgs_images"])
        elif "images" in ov:
            images_dir = str(ov["images"])
        if "standard_3dgs_resolution" in ov:
            resolution = int(ov["standard_3dgs_resolution"])
        elif "resolution" in ov:
            resolution = int(ov["resolution"])
    # For resolution_mode == "hac_1600cap", keep dataset-level ds["images"] and ds["resolution"].

    if images_override is not None:
        images_dir = str(images_override)
    if resolution_override is not None:
        resolution = int(resolution_override)

    white_bg = bool(ds["white_background"]) if white_background_override is None else bool(white_background_override)
    source_path = os.path.abspath(os.path.join(REPO_ROOT, str(ds["source_root"]), scene_name))
    scene_profile = ov.get("scene_profile")

    return {
        "dataset": dataset_name,
        "scene": scene_name,
        "scene_profile": (None if scene_profile is None else str(scene_profile)),
        "tier": int(ds.get("tier", 1)),
        "type": str(ds["type"]),
        "source_path": source_path,
        "images": images_dir,
        "resolution": int(resolution),
        "resolution_mode": str(resolution_mode),
        "white_background": bool(white_bg),
        "eval": bool(ds["eval"]),
        "lod": int(ds["lod"]),
        "split_rule": str(ds.get("split_rule", "")),
    }


def resolve_experiment_config(
    bundle: Dict[str, Any],
    method: str,
    dataset_name: str,
    scene_name: str,
    rate_point: str,
    seed: Optional[int] = None,
    start_checkpoint: Optional[str] = None,
    target_steps_override: Optional[int] = None,
    resolution_mode: str = "protocol_default",
    resolution_override: Optional[int] = None,
    images_override: Optional[str] = None,
    white_background_override: Optional[bool] = None,
) -> Dict[str, Any]:
    """Produce a fully resolved, self-contained experiment specification."""
    if method not in SUPPORTED_METHODS:
        raise KeyError(f"Unsupported method {method!r}. Expected one of {SUPPORTED_METHODS}.")

    proto = bundle["protocol"]
    m_doc = bundle["methods"][method]
    rate_points = m_doc["rate_points"]
    if rate_point not in rate_points:
        raise KeyError(f"Unknown rate_point {rate_point!r} for method {method!r}. Valid: {list(rate_points.keys())}")

    resolved_seed = int(proto["seed"]) if seed is None else int(seed)
    scene_cfg = resolve_scene_settings(
        bundle=bundle,
        dataset_name=dataset_name,
        scene_name=scene_name,
        resolution_mode=resolution_mode,
        resolution_override=resolution_override,
        images_override=images_override,
        white_background_override=white_background_override,
    )
    fixed = dict(m_doc["fixed_params"])
    scene_profile = scene_cfg.get("scene_profile")
    profile_overrides = (m_doc.get("scene_profile_overrides") or {}).get(scene_profile, {}) if scene_profile else {}
    if profile_overrides:
        fixed.update(profile_overrides)
    rp_cfg = dict(rate_points[rate_point])

    method_resolved: Dict[str, Any] = {
        "name": str(m_doc["method"]["name"]),
        "representation": str(m_doc["method"]["representation"]),
        "fixed_params": fixed,
        "scene_profile": scene_profile,
        "scene_profile_overrides": dict(profile_overrides),
        "rate_point": str(rate_point),
        "rate_params": rp_cfg,
    }
    if method == "hac_plus":
        ds_p = dict(m_doc["dataset_params"][dataset_name])
        lmbda = float(rp_cfg["lmbda"])
        mask_lr_final = float(ds_p["mask_lr_final_base"]) * lmbda / 0.001
        if "mask_lr_final_cap" in ds_p:
            mask_lr_final = min(mask_lr_final, float(ds_p["mask_lr_final_cap"]))
        ds_p["mask_lr_final"] = float(mask_lr_final)
        method_resolved["dataset_params"] = ds_p
    else:
        if target_steps_override is not None:
            fixed["smol_target_steps"] = int(target_steps_override)
        method_resolved["start_checkpoint"] = (
            os.path.abspath(start_checkpoint) if start_checkpoint else None
        )

    return {
        "protocol_version": str(proto["protocol_version"]),
        "seed": resolved_seed,
        "evaluation": dict(proto["evaluation"]),
        "size_accounting": dict(proto["size_accounting"]),
        "scene_config": scene_cfg,
        "method_config": method_resolved,
    }


def build_train_command(
    resolved_config: Dict[str, Any],
    exp_dir: str,
    python_executable: Optional[str] = None,
) -> List[str]:
    """Construct exact `train.py` CLI arguments for a resolved experiment config."""
    py = python_executable or sys.executable
    sc = resolved_config["scene_config"]
    mc = resolved_config["method_config"]
    fixed = mc["fixed_params"]
    rp = mc["rate_params"]
    rep = mc["representation"]

    cmd: List[str] = [
        py,
        os.path.join(REPO_ROOT, "train.py"),
        "--representation",
        rep,
        "-s",
        sc["source_path"],
        "-m",
        os.path.abspath(exp_dir),
        "--images",
        str(sc["images"]),
        "-r",
        str(int(sc["resolution"])),
        "--lod",
        str(int(sc["lod"])),
    ]
    if sc["white_background"]:
        cmd.append("--white_background")
    if sc["eval"]:
        cmd.append("--eval")
    else:
        cmd.append("--no_eval")

    if rep == "hac":
        dp = mc["dataset_params"]
        cmd.extend(
            [
                "--iterations",
                str(int(fixed["iterations"])),
                "--voxel_size",
                str(float(dp["voxel_size"])),
                "--update_init_factor",
                str(int(dp["update_init_factor"])),
                "--n_features",
                str(int(fixed["n_features"])),
                "--log2",
                str(int(fixed["log2"])),
                "--log2_2D",
                str(int(fixed["log2_2D"])),
                "--lmbda",
                str(float(rp["lmbda"])),
                "--mask_lr_final",
                str(float(dp["mask_lr_final"])),
            ]
        )
        for ti in fixed.get("test_iterations", [30000]):
            cmd.extend(["--test_iterations", str(int(ti))])
        for si in fixed.get("save_iterations", [30000]):
            cmd.extend(["--save_iterations", str(int(si))])
    else:
        cmd.extend(
            [
                "--smol_seed",
                str(int(resolved_config["seed"])),
                "--smol_target_steps",
                str(int(fixed["smol_target_steps"])),
                "--smol_checkpoint_interval",
                str(int(fixed["smol_checkpoint_interval"])),
                "--smol_log_interval",
                str(int(fixed["smol_log_interval"])),
                "--smol_feat_dim",
                str(int(fixed["smol_feat_dim"])),
                "--smol_feat_init_std",
                str(float(fixed["smol_feat_init_std"])),
                "--smol_octree_depth",
                str(int(fixed["smol_octree_depth"])),
                "--smol_octree_embedding_dim",
                str(int(fixed["smol_octree_embedding_dim"])),
                "--smol_mlp_hidden_dim",
                str(int(fixed["smol_mlp_hidden_dim"])),
                "--smol_octree_hidden_dim",
                str(int(fixed["smol_octree_hidden_dim"])),
                "--smol_mlp_num_layers",
                str(int(fixed["smol_mlp_num_layers"])),
                "--smol_lambda_opacity",
                str(float(rp["smol_lambda_opacity"])),
                "--smol_lambda_q",
                str(float(rp["smol_lambda_q"])),
                "--smol_mlp_dtype",
                str(fixed["smol_mlp_dtype"]),
                "--smol_dedup_policy",
                str(fixed["smol_dedup_policy"]),
                "--smol_eval_protocol",
                str(fixed["smol_eval_protocol"]),
            ]
        )
        if fixed.get("smol_opacity_reg_mode") is not None:
            cmd.extend(["--smol_opacity_reg_mode", str(fixed["smol_opacity_reg_mode"])])
        if fixed.get("smol_opacity_use_checkpoint"):
            cmd.append("--smol_opacity_use_checkpoint")
        if fixed.get("smol_opacity_chunk_size") is not None and int(fixed["smol_opacity_chunk_size"]) > 0:
            cmd.extend(["--smol_opacity_chunk_size", str(int(fixed["smol_opacity_chunk_size"]))])
        if fixed.get("smol_grad_clip_norm") is not None and float(fixed["smol_grad_clip_norm"]) > 0.0:
            cmd.extend(["--smol_grad_clip_norm", str(float(fixed["smol_grad_clip_norm"]))])
        if fixed.get("smol_mlp_grad_clip_norm") is not None and float(fixed["smol_mlp_grad_clip_norm"]) > 0.0:
            cmd.extend(["--smol_mlp_grad_clip_norm", str(float(fixed["smol_mlp_grad_clip_norm"]))])
        if fixed.get("smol_skip_nonfinite_grad"):
            cmd.append("--smol_skip_nonfinite_grad")
        if fixed.get("smol_grad_spike_skip_norm") is not None and float(fixed["smol_grad_spike_skip_norm"]) > 0.0:
            cmd.extend(["--smol_grad_spike_skip_norm", str(float(fixed["smol_grad_spike_skip_norm"]))])
        if fixed.get("smol_log_scale_max") is not None:
            cmd.extend(["--smol_log_scale_max", str(float(fixed["smol_log_scale_max"]))])
        if fixed.get("smol_log_scale_max_aspect") is not None and float(fixed["smol_log_scale_max_aspect"]) > 0.0:
            cmd.extend(["--smol_log_scale_max_aspect", str(float(fixed["smol_log_scale_max_aspect"]))])

        def _opt(key: str) -> Any:
            return rp[key] if key in rp else fixed.get(key)

        compaction_prune_interval = _opt("smol_compaction_prune_interval")
        if compaction_prune_interval is not None and int(compaction_prune_interval) > 0:
            cmd.extend(["--smol_compaction_prune_interval", str(int(compaction_prune_interval))])
        opacity_avg_mode = _opt("smol_opacity_avg_mode")
        if opacity_avg_mode is not None:
            cmd.extend(["--smol_opacity_avg_mode", str(opacity_avg_mode)])
        compaction_min_opacity = _opt("smol_compaction_min_opacity")
        if compaction_min_opacity is not None:
            cmd.extend(["--smol_compaction_min_opacity", str(float(compaction_min_opacity))])
        rate_loss_norm_mode = _opt("smol_rate_loss_norm_mode")
        if rate_loss_norm_mode is not None:
            cmd.extend(["--smol_rate_loss_norm_mode", str(rate_loss_norm_mode)])
        feature_nll_start_step = _opt("smol_feature_nll_start_step")
        if feature_nll_start_step is not None:
            cmd.extend(["--smol_feature_nll_start_step", str(int(feature_nll_start_step))])
        q_base_feature = _opt("smol_q_base_feature")
        if q_base_feature is not None:
            cmd.extend(["--smol_q_base_feature", str(float(q_base_feature))])
        q_base_scaling = _opt("smol_q_base_scaling")
        if q_base_scaling is not None:
            cmd.extend(["--smol_q_base_scaling", str(float(q_base_scaling))])
        use_mlp_scaling = _opt("smol_use_mlp_scaling")
        if use_mlp_scaling is False:
            cmd.append("--no_smol_use_mlp_scaling")
        scale_param_mode = _opt("smol_scale_param_mode")
        if scale_param_mode is not None:
            cmd.extend(["--smol_scale_param_mode", str(scale_param_mode)])
        scale_step_mode = _opt("smol_scale_step_mode")
        if scale_step_mode is not None:
            cmd.extend(["--smol_scale_step_mode", str(scale_step_mode)])
        q_base_s1 = _opt("smol_q_base_s1")
        if q_base_s1 is not None:
            cmd.extend(["--smol_q_base_s1", str(float(q_base_s1))])
        q_base_delta = _opt("smol_q_base_delta")
        if q_base_delta is not None:
            cmd.extend(["--smol_q_base_delta", str(float(q_base_delta))])
        canon_step = _opt("smol_canonicalize_at_step")
        if canon_step is not None and int(canon_step) > 0:
            cmd.extend(["--smol_canonicalize_at_step", str(int(canon_step))])
        canon_distill = _opt("smol_canonicalize_distill_steps")
        if canon_distill is not None:
            cmd.extend(["--smol_canonicalize_distill_steps", str(int(canon_distill))])
        canon_rot_mode = _opt("smol_canonicalize_rotation_mode")
        if canon_rot_mode is not None:
            cmd.extend(["--smol_canonicalize_rotation_mode", str(canon_rot_mode)])
        scale_order_lambda = _opt("smol_scale_order_lambda")
        if scale_order_lambda is not None and float(scale_order_lambda) > 0.0:
            cmd.extend(["--smol_scale_order_lambda", str(float(scale_order_lambda))])
        scale_order_start = _opt("smol_scale_order_start_step")
        if scale_order_start is not None:
            cmd.extend(["--smol_scale_order_start_step", str(int(scale_order_start))])
        scale_order_ramp = _opt("smol_scale_order_ramp_steps")
        if scale_order_ramp is not None:
            cmd.extend(["--smol_scale_order_ramp_steps", str(int(scale_order_ramp))])
        aabb_update_mode = _opt("smol_aabb_update_mode")
        if aabb_update_mode is not None:
            cmd.extend(["--smol_aabb_update_mode", str(aabb_update_mode)])
        aabb_oob_policy = _opt("smol_aabb_oob_policy")
        if aabb_oob_policy is not None:
            cmd.extend(["--smol_aabb_oob_policy", str(aabb_oob_policy)])
        if _opt("smol_octree_input_centered"):
            cmd.append("--smol_octree_input_centered")
        mlp_oct_bias_init = _opt("smol_mlp_oct_bias_init")
        if mlp_oct_bias_init is not None:
            cmd.extend(["--smol_mlp_oct_bias_init", str(float(mlp_oct_bias_init))])
        mlp_oct_activation = _opt("smol_mlp_oct_activation")
        if mlp_oct_activation is not None:
            cmd.extend(["--smol_mlp_oct_activation", str(mlp_oct_activation)])
        mlp_oct_leaky_slope = _opt("smol_mlp_oct_leaky_slope")
        if mlp_oct_leaky_slope is not None:
            cmd.extend(["--smol_mlp_oct_leaky_slope", str(float(mlp_oct_leaky_slope))])
        if _opt("smol_scale_xyz_lr_by_extent"):
            cmd.append("--smol_scale_xyz_lr_by_extent")
        densify_grad_threshold = _opt("densify_grad_threshold")
        if densify_grad_threshold is not None:
            cmd.extend(["--densify_grad_threshold", str(float(densify_grad_threshold))])
        if _opt("smol_no_export_zip"):
            cmd.append("--smol_no_export_zip")
        if _opt("smol_use_explicit_rotation"):
            cmd.append("--smol_use_explicit_rotation")
        rot_canon_domain = _opt("smol_rotation_canon_domain")
        if rot_canon_domain is not None:
            cmd.extend(["--smol_rotation_canon_domain", str(rot_canon_domain)])
        q_base_rotation = _opt("smol_q_base_rotation")
        if q_base_rotation is not None:
            cmd.extend(["--smol_q_base_rotation", str(float(q_base_rotation))])
        rate_loss_ref_ch = _opt("smol_rate_loss_ref_channels")
        if rate_loss_ref_ch is not None:
            cmd.extend(["--smol_rate_loss_ref_channels", str(int(rate_loss_ref_ch))])
        opacity_reg_penalty = _opt("smol_opacity_reg_penalty")
        if opacity_reg_penalty is not None:
            cmd.extend(["--smol_opacity_reg_penalty", str(opacity_reg_penalty)])
        opacity_reg_cap_tau = _opt("smol_opacity_reg_cap_tau")
        if opacity_reg_cap_tau is not None:
            cmd.extend(["--smol_opacity_reg_cap_tau", str(float(opacity_reg_cap_tau))])
        depth_var_lambda = _opt("smol_depth_var_lambda")
        if depth_var_lambda is not None and float(depth_var_lambda) > 0.0:
            cmd.extend(["--smol_depth_var_lambda", str(float(depth_var_lambda))])
            for dv_key, dv_cast in (
                ("smol_depth_var_start_step", int),
                ("smol_depth_var_end_step", int),
                ("smol_depth_var_ramp_steps", int),
                ("smol_depth_var_eps_rel", float),
                ("smol_depth_var_alpha_min", float),
                ("smol_depth_var_edge_sigma", float),
            ):
                dv_val = _opt(dv_key)
                if dv_val is not None:
                    cmd.extend([f"--{dv_key}", str(dv_cast(dv_val))])
        gmm_components = _opt("smol_gmm_components")
        if gmm_components is not None and int(gmm_components) > 1:
            cmd.extend(["--smol_gmm_components", str(int(gmm_components))])
        stage3_prune_mode = _opt("smol_stage3_prune_mode")
        if stage3_prune_mode is not None and str(stage3_prune_mode) != "opacity":
            cmd.extend(["--smol_stage3_prune_mode", str(stage3_prune_mode)])
            for s3_key, s3_cast in (
                ("smol_stage3_d1_threshold", float),
                ("smol_stage3_d1_max_round_frac", float),
                ("smol_stage3_d1_stop_step", int),
                ("smol_stage3_d1_dead_eps", float),
            ):
                s3_val = _opt(s3_key)
                if s3_val is not None:
                    cmd.extend([f"--{s3_key}", str(s3_cast(s3_val))])
        if mc.get("start_checkpoint"):
            cmd.extend(["--start_checkpoint", str(mc["start_checkpoint"])])

    return cmd


def generate_exp_id(
    resolved_config: Dict[str, Any],
    timestamp: Optional[datetime.datetime] = None,
) -> str:
    """Generate a unique, deterministic-prefix experiment identifier with timestamp & config hash."""
    now = timestamp if timestamp is not None else datetime.datetime.now(datetime.timezone.utc)
    ts_str = now.strftime("%Y%m%d_%H%M%S")
    sc = resolved_config["scene_config"]
    mc = resolved_config["method_config"]
    seed = int(resolved_config["seed"])
    canonical_bytes = json.dumps(resolved_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest8 = hashlib.sha256(canonical_bytes).hexdigest()[:8]
    safe_rp = re.sub(r"[^A-Za-z0-9._-]+", "_", str(mc["rate_point"]))
    return f"{ts_str}_{mc['name']}_{sc['dataset']}_{sc['scene']}_{safe_rp}_s{seed}_{digest8}"


def collect_environment_provenance() -> Dict[str, Any]:
    """Capture git revision, Python/PyTorch/CUDA versions, and host GPU metadata."""
    def _git_out(args: List[str]) -> Optional[str]:
        try:
            out = subprocess.check_output(
                ["git"] + args,
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            return out.strip()
        except Exception:
            return None

    git_head = _git_out(["rev-parse", "HEAD"])
    git_dirty_raw = _git_out(["status", "--porcelain", "--untracked-files=no"])
    gpu_name = None
    torch_ver = None
    cuda_ver = None
    try:
        import torch

        torch_ver = str(torch.__version__)
        cuda_ver = str(torch.version.cuda)
        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "gpu_name": gpu_name,
        "git_head": git_head,
        "git_dirty": bool(git_dirty_raw) if git_dirty_raw is not None else None,
        "tmc3_path": shutil.which("tmc3"),
    }


def prepare_experiment_dir(
    exp_root: str,
    exp_id: str,
    resolved_config: Dict[str, Any],
    command: Sequence[str],
    registry_file: Optional[str] = None,
    mode: str = "run",
) -> Dict[str, str]:
    """Create structured experiment subdirectories, write resolved config, and append registry."""
    exp_dir = os.path.abspath(os.path.join(exp_root, exp_id))
    paths = {"exp_dir": exp_dir}
    for sub in EXPERIMENT_SUBDIRS:
        sub_path = os.path.join(exp_dir, sub)
        os.makedirs(sub_path, exist_ok=True)
        paths[sub] = sub_path

    provenance = collect_environment_provenance()
    resolved_payload = {
        "exp_id": exp_id,
        "mode": mode,
        "resolved_config": resolved_config,
        "command": list(command),
        "provenance": provenance,
        "paths": paths,
    }
    cfg_path = os.path.join(exp_dir, "exp_config.resolved.json")
    _atomic_write_json(cfg_path, resolved_payload)
    paths["resolved_config_json"] = cfg_path

    reg_path = os.path.abspath(
        registry_file if registry_file is not None else os.path.join(exp_root, "registry.jsonl")
    )
    reg_parent = os.path.dirname(reg_path)
    if reg_parent:
        os.makedirs(reg_parent, exist_ok=True)
    reg_row = {
        "exp_id": exp_id,
        "timestamp_utc": provenance["timestamp_utc"],
        "mode": mode,
        "method": resolved_config["method_config"]["name"],
        "dataset": resolved_config["scene_config"]["dataset"],
        "scene": resolved_config["scene_config"]["scene"],
        "rate_point": resolved_config["method_config"]["rate_point"],
        "seed": int(resolved_config["seed"]),
        "exp_dir": exp_dir,
        "git_head": provenance["git_head"],
    }
    with open(reg_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(reg_row, sort_keys=True) + "\n")
    paths["registry_file"] = reg_path
    return paths


def package_hac_bitstreams_for_fair_size(
    model_path: str,
    out_zip: str,
    iteration: int = 30_000,
    compresslevel: int = 6,
) -> Dict[str, Any]:
    """Package HAC++ `bitstreams/` and MLP weights (`checkpoint.pth`) into an equivalent `.zip`."""
    abs_model = os.path.abspath(model_path)
    bitstreams_dir = os.path.join(abs_model, "bitstreams")
    if not os.path.isdir(bitstreams_dir):
        raise FileNotFoundError(f"HAC++ bitstreams directory not found: {bitstreams_dir}")
    mlp_ckpt = os.path.join(abs_model, "point_cloud", f"iteration_{int(iteration)}", "checkpoint.pth")
    if not os.path.isfile(mlp_ckpt):
        raise FileNotFoundError(f"HAC++ MLP checkpoint not found: {mlp_ckpt}")

    files_to_pack: List[Tuple[str, str]] = []
    for root, _, fnames in os.walk(bitstreams_dir):
        for fname in sorted(fnames):
            full = os.path.join(root, fname)
            rel = os.path.relpath(full, abs_model)
            files_to_pack.append((rel, full))
    if not files_to_pack:
        raise ValueError(f"No bitstream files found under {bitstreams_dir}")
    files_to_pack.append(("mlp_checkpoint.pth", mlp_ckpt))
    files_to_pack.sort(key=lambda item: item[0])

    abs_zip = os.path.abspath(out_zip)
    os.makedirs(os.path.dirname(abs_zip), exist_ok=True)
    tmp_zip = abs_zip + ".tmp"
    fixed_dt = (2026, 1, 1, 0, 0, 0)
    uncompressed_bytes = 0
    bitstream_raw_bytes = 0
    mlp_raw_bytes = 0

    with zipfile.ZipFile(
        tmp_zip,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=int(compresslevel),
    ) as zf:
        for arcname, src_path in files_to_pack:
            with open(src_path, "rb") as handle:
                blob = handle.read()
            sz = len(blob)
            uncompressed_bytes += sz
            if arcname == "mlp_checkpoint.pth":
                mlp_raw_bytes += sz
            else:
                bitstream_raw_bytes += sz
            zi = zipfile.ZipInfo(filename=arcname, date_time=fixed_dt)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, blob, compress_type=zipfile.ZIP_DEFLATED, compresslevel=int(compresslevel))
    os.replace(tmp_zip, abs_zip)

    final_zip_bytes = int(os.path.getsize(abs_zip))
    return {
        "zip_path": abs_zip,
        "num_files": len(files_to_pack),
        "bitstream_raw_bytes": int(bitstream_raw_bytes),
        "mlp_checkpoint_raw_bytes": int(mlp_raw_bytes),
        "uncompressed_bytes": int(uncompressed_bytes),
        "final_zip_bytes": final_zip_bytes,
        "final_zip_mb_decimal": float(final_zip_bytes) / 1e6,
        "final_zip_mib": float(final_zip_bytes) / float(1024 * 1024),
    }


def _parse_hac_outputs_log(log_path: str) -> Dict[str, Optional[float]]:
    if not os.path.isfile(log_path):
        return {"num_gaussians": None, "rendering_fps": None}
    num_gaussians: Optional[float] = None
    rendering_fps: Optional[float] = None
    with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    m_fps = re.findall(r"Test FPS:\s*([0-9]+(?:\.[0-9]+)?)", text)
    if m_fps:
        rendering_fps = float(m_fps[-1])
    m_pts = re.findall(r"total_points[^0-9]*([0-9]+)", text)
    if m_pts:
        num_gaussians = float(int(m_pts[-1]))
    return {"num_gaussians": num_gaussians, "rendering_fps": rendering_fps}


def normalize_run_metrics(exp_dir: str, method: Optional[str] = None) -> Dict[str, Any]:
    """Read raw outputs in `exp_dir` and write unified `metrics/rd_metrics.json`."""
    abs_exp = os.path.abspath(exp_dir)
    cfg_path = os.path.join(abs_exp, "exp_config.resolved.json")
    cfg_data: Dict[str, Any] = {}
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as handle:
            cfg_data = json.load(handle)

    resolved_cfg = cfg_data.get("resolved_config", {})
    sc = resolved_cfg.get("scene_config", {})
    mc = resolved_cfg.get("method_config", {})
    resolved_method = method or mc.get("name")
    if resolved_method not in SUPPORTED_METHODS:
        raise ValueError(f"Cannot infer valid method for {abs_exp}: got {resolved_method!r}")

    exp_id = str(cfg_data.get("exp_id", os.path.basename(abs_exp)))

    if resolved_method in SMOL_LIKE_METHODS:
        rd_sum_path = os.path.join(abs_exp, "rd_summary.json")
        nozip_eval_path = os.path.join(abs_exp, "metrics", "nozip_rd_eval.json")
        if os.path.isfile(rd_sum_path):
            with open(rd_sum_path, "r", encoding="utf-8") as handle:
                rd_sum = json.load(handle)
            sb = rd_sum["size_breakdown"]
            ev = rd_sum.get("isolated_eval") or {}
            png_ev = ev.get("png_uint8_metrics") or {}
            zip_bytes = int(sb["final_zip"]["bytes"])
            uncomp_bytes = int(sb["components_uncompressed"]["uncompressed_package_total"]["bytes"])
            row: Dict[str, Any] = {
                "exp_id": exp_id,
                "method": resolved_method,
                "dataset": sc.get("dataset"),
                "scene": sc.get("scene"),
                "rate_point": mc.get("rate_point"),
                "seed": resolved_cfg.get("seed", 0),
                "resolution": sc.get("resolution"),
                "images": sc.get("images"),
                "white_background": sc.get("white_background"),
                "num_gaussians": int(rd_sum["num_gaussians"]),
                "size_bytes_final_zip": zip_bytes,
                "size_bytes_uncompressed": uncomp_bytes,
                "size_mb_decimal": float(zip_bytes) / 1e6,
                "size_mib": float(zip_bytes) / float(1024 * 1024),
                "psnr_f32": ev.get("psnr"),
                "ssim_f32": ev.get("ssim"),
                "lpips_f32": ev.get("lpips"),
                "psnr_png_u8": png_ev.get("psnr"),
                "ssim_png_u8": png_ev.get("ssim"),
                "lpips_png_u8": png_ev.get("lpips"),
                "rendering_fps": ev.get("rendering_fps"),
                "zip_path": rd_sum.get("zip_path"),
            }
        elif os.path.isfile(nozip_eval_path):
            with open(nozip_eval_path, "r", encoding="utf-8") as handle:
                nz = json.load(handle)
            sa = nz["size_accounting"]
            em = nz["metrics"]
            bitstream_bytes = int(sa["total_bitstream_bytes"])
            row = {
                "exp_id": exp_id,
                "method": resolved_method,
                "dataset": sc.get("dataset"),
                "scene": sc.get("scene"),
                "rate_point": mc.get("rate_point"),
                "seed": resolved_cfg.get("seed", 0),
                "resolution": sc.get("resolution"),
                "images": sc.get("images"),
                "white_background": sc.get("white_background"),
                "num_gaussians": int(nz["num_gaussians"]),
                "size_bytes_final_zip": None,
                "size_bytes_bitstream": bitstream_bytes,
                "size_bytes_uncompressed": bitstream_bytes,
                "size_mb_decimal": float(bitstream_bytes) / 1e6,
                "size_mib": float(bitstream_bytes) / float(1024 * 1024),
                "psnr_f32": em.get("psnr_f32"),
                "ssim_f32": em.get("ssim_f32"),
                "lpips_f32": em.get("lpips_vgg_norm_true_f32"),
                "inria_lpips_f32": em.get("inria_lpips_vgg_f32"),
                "psnr_png_u8": em.get("psnr_u8"),
                "ssim_png_u8": em.get("ssim_u8"),
                "lpips_png_u8": em.get("lpips_vgg_norm_true_u8"),
                "inria_lpips_png_u8": em.get("inria_lpips_vgg_u8"),
                "rendering_fps": em.get("rendering_fps"),
                "zip_path": None,
            }
        else:
            raise FileNotFoundError(
                f"Missing Smol-GS rd_summary.json or metrics/nozip_rd_eval.json in {abs_exp}"
            )
    else:
        res_path = os.path.join(abs_exp, "results.json")
        if not os.path.isfile(res_path):
            raise FileNotFoundError(f"Missing HAC++ results.json in {abs_exp}")
        with open(res_path, "r", encoding="utf-8") as handle:
            res_json = json.load(handle)
        method_key = next(iter(res_json.keys()))
        m_vals = res_json[method_key]
        m_iter = re.search(r"(\d+)$", method_key)
        iter_num = int(m_iter.group(1)) if m_iter else 30_000
        pack_zip = os.path.join(abs_exp, "compressed", "hac_package.zip")
        pack_info = package_hac_bitstreams_for_fair_size(abs_exp, pack_zip, iteration=iter_num)
        log_info = _parse_hac_outputs_log(os.path.join(abs_exp, "outputs.log"))
        zip_bytes = int(pack_info["final_zip_bytes"])
        row = {
            "exp_id": exp_id,
            "method": "hac_plus",
            "dataset": sc.get("dataset"),
            "scene": sc.get("scene"),
            "rate_point": mc.get("rate_point"),
            "seed": resolved_cfg.get("seed", 0),
            "resolution": sc.get("resolution"),
            "images": sc.get("images"),
            "white_background": sc.get("white_background"),
            "num_gaussians": int(log_info["num_gaussians"]) if log_info["num_gaussians"] is not None else None,
            "size_bytes_final_zip": zip_bytes,
            "size_bytes_uncompressed": int(pack_info["uncompressed_bytes"]),
            "size_mb_decimal": float(zip_bytes) / 1e6,
            "size_mib": float(zip_bytes) / float(1024 * 1024),
            "psnr_f32": None,
            "ssim_f32": None,
            "lpips_f32": None,
            "psnr_png_u8": float(m_vals["PSNR"]),
            "ssim_png_u8": float(m_vals["SSIM"]),
            "lpips_png_u8": float(m_vals["LPIPS"]),
            "rendering_fps": log_info["rendering_fps"],
            "zip_path": pack_info["zip_path"],
        }

    out_metrics_path = os.path.join(abs_exp, "metrics", "rd_metrics.json")
    _atomic_write_json(out_metrics_path, row)
    return row


def summarize_experiments(
    experiments_root: str,
    out_csv: Optional[str] = None,
    out_json: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Aggregate normalized `metrics/rd_metrics.json` across `experiments_root`."""
    abs_root = os.path.abspath(experiments_root)
    rows: List[Dict[str, Any]] = []
    if os.path.isdir(abs_root):
        for entry in sorted(os.listdir(abs_root)):
            exp_dir = os.path.join(abs_root, entry)
            if not os.path.isdir(exp_dir):
                continue
            metrics_file = os.path.join(exp_dir, "metrics", "rd_metrics.json")
            if os.path.isfile(metrics_file):
                with open(metrics_file, "r", encoding="utf-8") as handle:
                    rows.append(json.load(handle))

    rows.sort(
        key=lambda r: (
            str(r.get("dataset") or ""),
            str(r.get("scene") or ""),
            str(r.get("method") or ""),
            int(r.get("size_bytes_final_zip") or r.get("size_bytes_bitstream") or r.get("size_bytes_uncompressed") or 0),
        )
    )

    if out_json:
        _atomic_write_json(out_json, rows)
    if out_csv:
        parent = os.path.dirname(os.path.abspath(out_csv))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fieldnames = [
            "exp_id",
            "method",
            "dataset",
            "scene",
            "rate_point",
            "seed",
            "resolution",
            "images",
            "white_background",
            "num_gaussians",
            "size_bytes_final_zip",
            "size_bytes_uncompressed",
            "size_mb_decimal",
            "size_mib",
            "psnr_png_u8",
            "ssim_png_u8",
            "lpips_png_u8",
            "psnr_f32",
            "ssim_f32",
            "lpips_f32",
            "rendering_fps",
            "zip_path",
        ]
        tmp_csv = out_csv + ".tmp"
        with open(tmp_csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k) for k in fieldnames})
        os.replace(tmp_csv, out_csv)

    return rows


def _cmd_validate(args: argparse.Namespace) -> int:
    bundle = load_rd_protocol(args.config_dir)
    tmc3_path = shutil.which("tmc3")
    ds_status: Dict[str, Any] = {}
    for ds_name, ds_cfg in bundle["datasets"].items():
        ds_root = os.path.abspath(os.path.join(REPO_ROOT, str(ds_cfg["source_root"])))
        present_scenes = [
            s for s in ds_cfg["scenes"] if os.path.isdir(os.path.join(ds_root, s))
        ]
        ds_status[ds_name] = {
            "source_root": ds_root,
            "num_configured_scenes": len(ds_cfg["scenes"]),
            "num_available_scenes": len(present_scenes),
            "available_scenes": present_scenes,
        }
    report = {
        "status": "valid",
        "protocol_version": bundle["protocol"]["protocol_version"],
        "config_dir": bundle["config_dir"],
        "methods": {
            k: list(v["rate_points"].keys()) for k, v in bundle["methods"].items()
        },
        "tmc3_available": tmc3_path is not None,
        "tmc3_path": tmc3_path,
        "datasets": ds_status,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    bundle = load_rd_protocol(args.config_dir)
    ds_cfg = bundle["datasets"][args.dataset]
    scenes = args.scenes if args.scenes else list(ds_cfg["scenes"])
    m_doc = bundle["methods"][args.method]
    rate_points = args.rate_points if args.rate_points else list(m_doc["rate_points"].keys())

    plan_rows: List[Dict[str, Any]] = []
    for scene in scenes:
        for rp in rate_points:
            rcfg = resolve_experiment_config(
                bundle=bundle,
                method=args.method,
                dataset_name=args.dataset,
                scene_name=scene,
                rate_point=rp,
                seed=args.seed,
                start_checkpoint=args.start_checkpoint,
                resolution_mode=args.resolution_mode,
            )
            exp_id = generate_exp_id(rcfg)
            exp_dir = os.path.abspath(
                os.path.join(REPO_ROOT, bundle["protocol"]["output_root"], exp_id)
            )
            cmd = build_train_command(rcfg, exp_dir=exp_dir)
            plan_rows.append(
                {
                    "exp_id": exp_id,
                    "scene": scene,
                    "rate_point": rp,
                    "exp_dir": exp_dir,
                    "command": " ".join(cmd),
                }
            )
    print(json.dumps(plan_rows, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    bundle = load_rd_protocol(args.config_dir)
    rcfg = resolve_experiment_config(
        bundle=bundle,
        method=args.method,
        dataset_name=args.dataset,
        scene_name=args.scene,
        rate_point=args.rate_point,
        seed=args.seed,
        start_checkpoint=args.start_checkpoint,
        target_steps_override=args.target_steps,
        resolution_mode=args.resolution_mode,
    )
    exp_root = os.path.abspath(
        args.output_root
        if args.output_root
        else os.path.join(REPO_ROOT, bundle["protocol"]["output_root"])
    )
    exp_id = generate_exp_id(rcfg)
    exp_dir = os.path.join(exp_root, exp_id)
    cmd = build_train_command(rcfg, exp_dir=exp_dir)
    reg_file = os.path.join(exp_root, "registry.jsonl")
    paths = prepare_experiment_dir(
        exp_root=exp_root,
        exp_id=exp_id,
        resolved_config=rcfg,
        command=cmd,
        registry_file=reg_file,
        mode=("dry_run" if args.dry_run else "run"),
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_prepared",
                    "exp_id": exp_id,
                    "paths": paths,
                    "command": " ".join(cmd),
                },
                indent=2,
            )
        )
        return 0

    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Experiment {exp_id} failed with return code {proc.returncode}.")
    metrics = normalize_run_metrics(exp_dir, method=args.method)
    print(json.dumps({"status": "completed", "exp_id": exp_id, "metrics": metrics}, indent=2))
    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    bundle = load_rd_protocol(args.config_dir)
    exp_root = os.path.abspath(
        args.experiments_root
        if args.experiments_root
        else os.path.join(REPO_ROOT, bundle["protocol"]["output_root"])
    )
    rows = summarize_experiments(exp_root, out_csv=args.out_csv, out_json=args.out_json)
    print(json.dumps({"num_experiments": len(rows), "rows": rows}, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Smol-GS / HAC++ Unified RD Experiment Manager.")
    parser.add_argument("--config-dir", default=DEFAULT_CONFIG_DIR)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate", help="Validate YAML protocol configs and environment readiness.")

    p_plan = sub.add_parser("plan", help="Print resolved experiment commands without running.")
    p_plan.add_argument("--method", choices=list(SUPPORTED_METHODS), required=True)
    p_plan.add_argument("--dataset", required=True)
    p_plan.add_argument("--scenes", nargs="+", default=None)
    p_plan.add_argument("--rate-points", nargs="+", default=None)
    p_plan.add_argument("--seed", type=int, default=None)
    p_plan.add_argument("--start-checkpoint", default=None)
    p_plan.add_argument("--resolution-mode", choices=["protocol_default", "standard_3dgs", "hac_1600cap"], default="protocol_default")

    p_run = sub.add_parser("run", help="Prepare and optionally execute a single RD experiment.")
    p_run.add_argument("--method", choices=list(SUPPORTED_METHODS), required=True)
    p_run.add_argument("--dataset", required=True)
    p_run.add_argument("--scene", required=True)
    p_run.add_argument("--rate-point", required=True)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--output-root", default=None)
    p_run.add_argument("--start-checkpoint", default=None)
    p_run.add_argument("--target-steps", type=int, default=None)
    p_run.add_argument("--resolution-mode", choices=["protocol_default", "standard_3dgs", "hac_1600cap"], default="protocol_default")
    p_run.add_argument("--dry-run", action="store_true", default=False)

    p_sum = sub.add_parser("summarize", help="Aggregate normalized RD metrics into CSV/JSON.")
    p_sum.add_argument("--experiments-root", default=None)
    p_sum.add_argument("--out-csv", default=None)
    p_sum.add_argument("--out-json", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        return _cmd_validate(args)
    if args.cmd == "plan":
        return _cmd_plan(args)
    if args.cmd == "run":
        return _cmd_run(args)
    return _cmd_summarize(args)


if __name__ == "__main__":
    raise SystemExit(main())
