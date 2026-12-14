"""Resumable Mip-NeRF 360 Geometry-GS Runner (Exact In-Memory Bitstream + Dual-LPIPS).

Uses `utils.rd_experiment_manager` and `configs/rd_protocol/methods/geometry_gs.yaml`
to train and evaluate Geometry-GS (Reproduced Smol-GS v3 baseline + 5 core innovations):
  1. Explicit physical log-scale decoupling (no MLP_s, q_base_scaling=0.04)
  2. Explicit static rotation decoupling + O24 Classical Rodrigues coding (v_rp, q_base_rotation=0.08)
  3. Single-layer surface compactness along rays (exp_cap tau=0.20 + depth_var lambda=0.002)
  4. 2-Component GMM entropy model across features, scales, and rotations
  5. Scene-unified exact CUDA leave-one-out D_L1 compaction pruning (9e-8) + rate reallocation

For reproducing the unmodified Smol-GS v3 baseline, use `scripts/run_mipnerf360_smol_nozip.py`.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.rd_experiment_manager import (  # noqa: E402
    build_train_command,
    load_rd_protocol,
    normalize_run_metrics,
    prepare_experiment_dir,
    resolve_experiment_config,
)

DEFAULT_SCENES = [
    "kitchen",
    "room",
    "bicycle",
    "garden",
    "stump",
    "flowers",
    "treehill",
    "bonsai",
    "counter",
]

# Reproduced Smol-GS v3 Phase-6 baseline reference (results/smol_gs_mipnerf360/phase6_all9_table.csv)
SMOL_V3_REPRO_REF = {
    "garden":   {"kind": "outdoor", "images": "images_4", "psnr": 27.5514, "ssim": 0.8602, "inria_lpips": 0.1335, "size_mb": 10.689234, "num_gaussians": 1058622, "fps": 61.57},
    "bicycle":  {"kind": "outdoor", "images": "images_4", "psnr": 25.2181, "ssim": 0.7596, "inria_lpips": 0.2557, "size_mb": 7.832784,  "num_gaussians": 766193,  "fps": 78.67},
    "stump":    {"kind": "outdoor", "images": "images_4", "psnr": 26.6495, "ssim": 0.7722, "inria_lpips": 0.2500, "size_mb": 5.907513,  "num_gaussians": 549326,  "fps": 89.80},
    "flowers":  {"kind": "outdoor", "images": "images_4", "psnr": 21.5753, "ssim": 0.5980, "inria_lpips": 0.3648, "size_mb": 8.735297,  "num_gaussians": 861409,  "fps": 83.34},
    "treehill": {"kind": "outdoor", "images": "images_4", "psnr": 23.3749, "ssim": 0.6455, "inria_lpips": 0.3535, "size_mb": 7.736344,  "num_gaussians": 757057,  "fps": 75.64},
    "kitchen":  {"kind": "indoor",  "images": "images_2", "psnr": 31.2621, "ssim": 0.9210, "inria_lpips": 0.1433, "size_mb": 3.777255,  "num_gaussians": 364916,  "fps": 78.86},
    "room":     {"kind": "indoor",  "images": "images_2", "psnr": 31.9768, "ssim": 0.9178, "inria_lpips": 0.2312, "size_mb": 2.817824,  "num_gaussians": 270818,  "fps": 112.97},
    "bonsai":   {"kind": "indoor",  "images": "images_2", "psnr": 32.8306, "ssim": 0.9419, "inria_lpips": 0.2159, "size_mb": 4.069577,  "num_gaussians": 424399,  "fps": 105.56},
    "counter":  {"kind": "indoor",  "images": "images_2", "psnr": 29.5204, "ssim": 0.9064, "inria_lpips": 0.2147, "size_mb": 3.597940,  "num_gaussians": 333553,  "fps": 93.96},
}


def _now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(str(path)).free / float(1024 ** 3)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


TRAINING_CURVE_FIELDS = [
    "iteration",
    "stage",
    "total_loss",
    "recon_loss",
    "l1_loss",
    "ssim_loss",
    "weighted_opacity_loss",
    "weighted_depth_var_loss",
    "weighted_rate_loss",
    "train_psnr",
    "test_psnr",
    "num_gaussians",
    "num_added",
    "num_pruned",
    "iter_time_ms",
]


def _extract_training_curve_rows(stage_log_path: Path) -> List[Dict[str, Any]]:
    """Extract iteration-wise loss, PSNR, Gaussian count, and step timing from stage_log.jsonl."""
    rows: List[Dict[str, Any]] = []
    if not stage_log_path.is_file():
        return rows
    with open(stage_log_path, "r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            rows.append(
                {
                    "iteration": int(rec["global_step"]),
                    "stage": str(rec.get("current_stage", "")),
                    "total_loss": rec.get("total_loss"),
                    "recon_loss": rec.get("recon_loss"),
                    "l1_loss": rec.get("l1_loss"),
                    "ssim_loss": rec.get("ssim_loss"),
                    "weighted_opacity_loss": rec.get("weighted_opacity_loss"),
                    "weighted_depth_var_loss": rec.get("weighted_depth_var_loss"),
                    "weighted_rate_loss": rec.get("weighted_rate_loss"),
                    "train_psnr": rec.get("train_psnr"),
                    "test_psnr": rec.get("test_psnr"),
                    "num_gaussians": int(rec["num_gaussians"]) if rec.get("num_gaussians") is not None else None,
                    "num_added": int(rec.get("num_added", 0) or 0),
                    "num_pruned": int(rec.get("num_pruned", 0) or 0),
                    "iter_time_ms": rec.get("iter_time_ms"),
                }
            )
    rows.sort(key=lambda r: int(r["iteration"]))
    return rows


def export_training_curve_csv(stage_log_path: Path, out_csv_path: Path) -> List[Dict[str, Any]]:
    """Export per-iteration loss, PSNR, and Gaussian count curve from stage_log.jsonl to CSV."""
    rows = _extract_training_curve_rows(stage_log_path)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = Path(str(out_csv_path) + ".tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRAINING_CURVE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row[k]) for k in TRAINING_CURVE_FIELDS})
    os.replace(tmp_csv, out_csv_path)
    return rows


def _collect_record(scene: str, exp_dir: Path, rcfg: Dict[str, Any]) -> Dict[str, Any]:
    ev = json.loads((exp_dir / "metrics/nozip_rd_eval.json").read_text(encoding="utf-8"))
    manifest = json.loads((exp_dir / "smol_run_manifest.json").read_text(encoding="utf-8"))
    em = ev["metrics"]
    sa = ev["size_accounting"]
    ref = SMOL_V3_REPRO_REF[scene]
    n_pts = int(ev["num_gaussians"])
    size_mb = float(sa["size_mb_decimal"])
    sc = rcfg["scene_config"]
    fp = rcfg["method_config"]["fixed_params"]
    rp = rcfg["method_config"]["rate_params"]
    elapsed_sec = float(manifest.get("elapsed_sec") or 0.0)
    curve_csv_path = exp_dir / "metrics/training_curve.csv"
    curve_rows = export_training_curve_csv(exp_dir / "stage_log.jsonl", curve_csv_path)

    def _opt(key: str) -> Any:
        return rp[key] if key in rp else fp.get(key)

    return {
        "scene": scene,
        "kind": ref["kind"],
        "scene_profile": sc.get("scene_profile"),
        "images": sc["images"],
        "rate_point": rcfg["method_config"]["rate_point"],
        "gmm_components": int(_opt("smol_gmm_components") or 1),
        "stage3_prune_mode": str(_opt("smol_stage3_prune_mode") or "opacity"),
        "stage3_d1_threshold": float(_opt("smol_stage3_d1_threshold") or 0.0),
        "lambda_q": float(rp["smol_lambda_q"]),
        "num_gaussians": n_pts,
        "total_bitstream_bytes": int(sa["total_bitstream_bytes"]),
        "size_mb_decimal": size_mb,
        "bps": float(sa["bits_per_splat"]["raw_bitstream_total"]),
        "bps_breakdown": dict(sa["bits_per_splat"]),
        "components_bytes": dict(sa["components_bytes"]),
        "psnr_f32": float(em["psnr_f32"]),
        "psnr_u8": float(em["psnr_u8"]),
        "ssim_f32": float(em["ssim_f32"]),
        "ssim_u8": float(em["ssim_u8"]),
        "inria_lpips_vgg_f32": float(em["inria_lpips_vgg_f32"]),
        "inria_lpips_vgg_u8": float(em["inria_lpips_vgg_u8"]),
        "lpips_vgg_norm_true_f32": float(em["lpips_vgg_norm_true_f32"]),
        "lpips_vgg_norm_true_u8": float(em["lpips_vgg_norm_true_u8"]),
        "rendering_fps": float(em["rendering_fps"]),
        "train_time_sec": elapsed_sec,
        "train_time_min": elapsed_sec / 60.0,
        "training_curve_csv": str(curve_csv_path),
        "training_curve_points": len(curve_rows),
        "skipped_nonfinite_grad_steps": int(manifest.get("skipped_nonfinite_grad_steps", 0)),
        "smol_v3_repro_ref": ref,
        "delta_vs_smol_v3_repro": {
            "psnr_db": float(em["psnr_f32"]) - float(ref["psnr"]),
            "ssim": float(em["ssim_f32"]) - float(ref["ssim"]),
            "inria_lpips": float(em["inria_lpips_vgg_f32"]) - float(ref["inria_lpips"]),
            "size_mb": size_mb - float(ref["size_mb"]),
            "size_pct": (size_mb - float(ref["size_mb"])) / float(ref["size_mb"]) * 100.0,
            "fps_pct": (float(em["rendering_fps"]) - float(ref["fps"])) / float(ref["fps"]) * 100.0,
        },
    }


def _group_avg(records: Dict[str, Dict[str, Any]], names: List[str]) -> Dict[str, Any]:
    present = [n for n in names if n in records]
    if not present:
        return {"count": 0, "total": len(names), "scenes": names}
    recs = [records[n] for n in present]
    mean = lambda vals: float(sum(vals) / len(vals))
    ours = {
        "num_gaussians": mean([r["num_gaussians"] for r in recs]),
        "size_mb_decimal": mean([r["size_mb_decimal"] for r in recs]),
        "bps": mean([r["bps"] for r in recs]),
        "psnr_f32": mean([r["psnr_f32"] for r in recs]),
        "psnr_u8": mean([r["psnr_u8"] for r in recs]),
        "ssim_f32": mean([r["ssim_f32"] for r in recs]),
        "inria_lpips_f32": mean([r["inria_lpips_vgg_f32"] for r in recs]),
        "lpips_vgg_norm_true_f32": mean([r["lpips_vgg_norm_true_f32"] for r in recs]),
        "rendering_fps": mean([r["rendering_fps"] for r in recs]),
        "train_time_sec": mean([r["train_time_sec"] for r in recs]),
        "train_time_min": mean([r["train_time_min"] for r in recs]),
        "total_train_time_sec": float(sum(r["train_time_sec"] for r in recs)),
        "total_train_time_min": float(sum(r["train_time_min"] for r in recs)),
    }
    ref = {
        "psnr": mean([SMOL_V3_REPRO_REF[n]["psnr"] for n in present]),
        "ssim": mean([SMOL_V3_REPRO_REF[n]["ssim"] for n in present]),
        "inria_lpips": mean([SMOL_V3_REPRO_REF[n]["inria_lpips"] for n in present]),
        "size_mb": mean([SMOL_V3_REPRO_REF[n]["size_mb"] for n in present]),
        "fps": mean([SMOL_V3_REPRO_REF[n]["fps"] for n in present]),
    }
    return {
        "count": len(present),
        "total": len(names),
        "scenes": present,
        "geometry_gs": ours,
        "smol_v3_repro_ref": ref,
        "delta_vs_smol_v3_repro": {
            "psnr_db": ours["psnr_f32"] - ref["psnr"],
            "ssim": ours["ssim_f32"] - ref["ssim"],
            "inria_lpips": ours["inria_lpips_f32"] - ref["inria_lpips"],
            "size_mb": ours["size_mb_decimal"] - ref["size_mb"],
            "size_pct": (ours["size_mb_decimal"] - ref["size_mb"]) / ref["size_mb"] * 100.0,
            "fps_pct": (ours["rendering_fps"] - ref["fps"]) / ref["fps"] * 100.0,
        },
    }


def _write_summary(exp_root: Path, records: Dict[str, Dict[str, Any]], rate_point: str) -> None:
    core3 = ["kitchen", "room", "bicycle"]
    indoor = ["bonsai", "counter", "kitchen", "room"]
    outdoor = ["garden", "bicycle", "stump", "treehill", "flowers"]
    summary = {
        "generated_at_local": _now_str(),
        "method": "geometry_gs",
        "rate_point": rate_point,
        "completed_count": len(records),
        "eval_mode": "in_memory_bitstream_nozip",
        "scenes": records,
        "group_averages": {
            "core_3": _group_avg(records, core3),
            "indoor_4": _group_avg(records, indoor),
            "outdoor_5": _group_avg(records, outdoor),
            "all_9": _group_avg(records, outdoor + indoor),
        },
    }
    _atomic_write_json(exp_root / "geometry_gs_mipnerf360_summary.json", summary)

    csv_path = exp_root / "geometry_gs_mipnerf360_table.csv"
    fields = [
        "scene", "kind", "images", "rate_point", "gmm_components", "stage3_prune_mode",
        "stage3_d1_threshold", "lambda_q", "num_gaussians", "size_mb_decimal", "bps",
        "psnr_f32", "psnr_u8", "ssim_f32", "inria_lpips_vgg_f32",
        "lpips_vgg_norm_true_f32", "rendering_fps", "train_time_sec", "train_time_min",
    ]
    tmp_csv = Path(str(csv_path) + ".tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sc in DEFAULT_SCENES:
            if sc in records:
                writer.writerow({k: records[sc][k] for k in fields})
    os.replace(tmp_csv, csv_path)

    # Mirror per-scene training curves and write combined multi-scene training_curves_all.csv
    curves_dir = exp_root / "training_curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    combined_csv = exp_root / "training_curves_all.csv"
    combined_fields = ["scene"] + TRAINING_CURVE_FIELDS
    tmp_combined = Path(str(combined_csv) + ".tmp")
    with open(tmp_combined, "w", encoding="utf-8", newline="") as ch:
        cwriter = csv.DictWriter(ch, fieldnames=combined_fields)
        cwriter.writeheader()
        for sc in DEFAULT_SCENES:
            if sc not in records:
                continue
            src_curve = Path(records[sc]["training_curve_csv"])
            if not src_curve.is_file():
                continue
            dst_curve = curves_dir / f"{sc}_training_curve.csv"
            shutil.copyfile(src_curve, dst_curve)
            with open(src_curve, "r", encoding="utf-8", newline="") as sh:
                for row in csv.DictReader(sh):
                    row["scene"] = sc
                    cwriter.writerow({k: row.get(k, "") for k in combined_fields})
    os.replace(tmp_combined, combined_csv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Mip-NeRF 360 Geometry-GS experiments via rd_experiment_manager (exact bitstream eval)."
    )
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES, choices=DEFAULT_SCENES)
    parser.add_argument("--rate-point", default="geometry_base")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", default=str(REPO_ROOT / "experiments/geometry_gs_mipnerf360"))
    parser.add_argument("--eval-interval", type=int, default=2500)
    parser.add_argument("--keep-checkpoints", action="store_true", default=False)
    parser.add_argument("--min-free-gb", type=float, default=14.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    exp_root = Path(os.path.abspath(args.output_root))
    logs_dir = exp_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    eval_script = REPO_ROOT / "scripts/eval_geometry_gs.py"
    bundle = load_rd_protocol()

    records: Dict[str, Dict[str, Any]] = {}
    for scene in args.scenes:
        exp_id = f"geometry_gs_{args.rate_point}_{scene}_s{args.seed}"
        exp_dir = exp_root / exp_id
        nozip_path = exp_dir / "metrics/nozip_rd_eval.json"
        manifest_path = exp_dir / "smol_run_manifest.json"
        ck35 = exp_dir / "checkpoints/stage_ckpt_step35000.pth"

        rcfg = resolve_experiment_config(
            bundle=bundle,
            method="geometry_gs",
            dataset_name="mipnerf360",
            scene_name=scene,
            rate_point=args.rate_point,
            seed=args.seed,
        )
        sc = rcfg["scene_config"]

        if nozip_path.is_file() and manifest_path.is_file():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            if m.get("status") == "completed":
                print(f"[{_now_str()}] SKIP (completed): {scene}", flush=True)
                normalize_run_metrics(str(exp_dir), method="geometry_gs")
                records[scene] = _collect_record(scene, exp_dir, rcfg)
                _write_summary(exp_root, records, args.rate_point)
                continue

        fg = _free_gb(exp_root)
        if fg < float(args.min_free_gb):
            raise RuntimeError(f"Low disk before {scene}: {fg:.2f} GiB < {args.min_free_gb:.2f} GiB")

        cmd = build_train_command(rcfg, exp_dir=str(exp_dir), python_executable=sys.executable)
        if args.eval_interval > 0:
            cmd.extend(["--smol_eval_interval", str(int(args.eval_interval))])
        cmd_unbuf = [cmd[0], "-u"] + cmd[1:]

        need_train = not (
            manifest_path.is_file()
            and ck35.is_file()
            and json.loads(manifest_path.read_text(encoding="utf-8")).get("status") == "completed"
        )
        if need_train:
            prepare_experiment_dir(
                exp_root=str(exp_root),
                exp_id=exp_id,
                resolved_config=rcfg,
                command=cmd,
                mode="run",
            )
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            log_path = logs_dir / f"{scene}_{ts}.log"
            print(
                f"[{_now_str()}] START Geometry-GS {scene} ({sc['scene_profile']} {sc['images']}, free={fg:.2f}GiB) -> {log_path}",
                flush=True,
            )
            t0 = time.perf_counter()
            with open(log_path, "w", encoding="utf-8") as lh:
                proc = subprocess.run(cmd_unbuf, cwd=str(REPO_ROOT), stdout=lh, stderr=subprocess.STDOUT, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Training failed for {scene} rc={proc.returncode}; see {log_path}")
            print(f"[{_now_str()}] TRAIN DONE {scene} in {(time.perf_counter()-t0)/60.0:.1f} min", flush=True)

        eval_cmd = [
            sys.executable,
            str(eval_script),
            "--ckpt-path",
            str(ck35),
            "--source-path",
            str(sc["source_path"]),
            "--images",
            str(sc["images"]),
            "--resolution",
            str(int(sc["resolution"])),
            "--mlp-dtype",
            str(rcfg["method_config"]["fixed_params"]["smol_mlp_dtype"]),
            "--out-json",
            str(nozip_path),
        ]
        if sc.get("white_background"):
            eval_cmd.append("--white-background")
        eval_log = logs_dir / f"{scene}_eval_geometry_gs.log"
        with open(eval_log, "w", encoding="utf-8") as elh:
            p_ev = subprocess.run(eval_cmd, cwd=str(REPO_ROOT), stdout=elh, stderr=subprocess.STDOUT, check=False)
        if p_ev.returncode != 0:
            raise RuntimeError(f"eval_geometry_gs failed for {scene} rc={p_ev.returncode}; see {eval_log}")

        normalize_run_metrics(str(exp_dir), method="geometry_gs")
        if not args.keep_checkpoints and (exp_dir / "checkpoints").is_dir():
            for pth in (exp_dir / "checkpoints").glob("*.pth"):
                pth.unlink()

        rec = _collect_record(scene, exp_dir, rcfg)
        records[scene] = rec
        _write_summary(exp_root, records, args.rate_point)
        ds = rec["delta_vs_smol_v3_repro"]
        print(
            f"[{_now_str()}] DONE {scene:9s}: N={rec['num_gaussians']:7d} "
            f"Size={rec['size_mb_decimal']:6.3f}MB ({ds['size_pct']:+5.1f}% vs Smol-v3) "
            f"PSNR={rec['psnr_f32']:.4f} ({ds['psnr_db']:+6.3f}) "
            f"SSIM={rec['ssim_f32']:.4f} Inria={rec['inria_lpips_vgg_f32']:.4f} "
            f"FPS={rec['rendering_fps']:.2f} ({ds['fps_pct']:+5.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
