"""Resumable Mip-NeRF 360 Smol-GS Runner (No-Zip Real Bitstream + Dual-LPIPS).

Uses `utils.rd_experiment_manager` and `configs/rd_protocol/methods/smol_gs.yaml`
so every scene resolves the unified Outdoor (`images_4`) / Indoor (`images_2`)
profile automatically, trains 0 -> 35,000 steps with `--smol_no_export_zip`,
runs `scripts/eval_smol_nozip.py` for exact in-memory bitstream size + float16
hard-quantized evaluation, normalizes `metrics/rd_metrics.json`, and aggregates
a full summary JSON + CSV table.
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
    "garden",
    "bicycle",
    "stump",
    "flowers",
    "treehill",
    "kitchen",
    "room",
    "bonsai",
    "counter",
]

PAPER_V3 = {
    "garden":   {"kind": "outdoor", "images": "images_4", "psnr": 27.327, "ssim": 0.8435, "inria_lpips": 0.1566, "size_mb": 11.283, "num_gaussians": 974589},
    "bicycle":  {"kind": "outdoor", "images": "images_4", "psnr": 24.881, "ssim": 0.7198, "inria_lpips": 0.3102, "size_mb": 5.644,  "num_gaussians": 494218},
    "stump":    {"kind": "outdoor", "images": "images_4", "psnr": 26.658, "ssim": 0.7670, "inria_lpips": 0.2710, "size_mb": 7.015,  "num_gaussians": None},
    "flowers":  {"kind": "outdoor", "images": "images_4", "psnr": 21.519, "ssim": 0.5870, "inria_lpips": 0.3790, "size_mb": 9.178,  "num_gaussians": None},
    "treehill": {"kind": "outdoor", "images": "images_4", "psnr": 23.210, "ssim": 0.6350, "inria_lpips": 0.3960, "size_mb": 3.782,  "num_gaussians": None},
    "kitchen":  {"kind": "indoor",  "images": "images_2", "psnr": 31.440, "ssim": 0.9247, "inria_lpips": 0.1327, "size_mb": 4.470,  "num_gaussians": 406389},
    "room":     {"kind": "indoor",  "images": "images_2", "psnr": 32.088, "ssim": 0.9240, "inria_lpips": 0.2060, "size_mb": 2.858,  "num_gaussians": None},
    "bonsai":   {"kind": "indoor",  "images": "images_2", "psnr": 32.971, "ssim": 0.9450, "inria_lpips": 0.1880, "size_mb": 4.010,  "num_gaussians": None},
    "counter":  {"kind": "indoor",  "images": "images_2", "psnr": 29.707, "ssim": 0.9140, "inria_lpips": 0.1910, "size_mb": 4.498,  "num_gaussians": None},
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


def _inspect_stage_log(log_path: Path) -> Dict[str, int]:
    w_warmup_nonzero = 0
    w_post_zero = 0
    oob_pruned = 0
    if not log_path.is_file():
        return {"w_warmup_nonzero": 0, "w_post_zero": 0, "oob_pruned": 0}
    with open(log_path, "r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            step = int(r["global_step"])
            w_opa = r.get("weighted_opacity_loss")
            if step <= 500 and w_opa is not None and float(w_opa) != 0.0:
                w_warmup_nonzero += 1
            if 15000 < step <= 20000 and (w_opa is None or float(w_opa) == 0.0):
                w_post_zero += 1
            oob_pruned += int(r.get("out_of_bounds_pruned", 0) or 0)
    return {
        "w_warmup_nonzero": int(w_warmup_nonzero),
        "w_post_zero": int(w_post_zero),
        "oob_pruned": int(oob_pruned),
    }


def _collect_record(scene: str, exp_dir: Path, rcfg: Dict[str, Any]) -> Dict[str, Any]:
    ev = json.loads((exp_dir / "metrics/nozip_rd_eval.json").read_text(encoding="utf-8"))
    manifest = json.loads((exp_dir / "smol_run_manifest.json").read_text(encoding="utf-8"))
    inv = _inspect_stage_log(exp_dir / "stage_log.jsonl")
    em = ev["metrics"]
    sa = ev["size_accounting"]
    paper = PAPER_V3[scene]
    n_pts = int(ev["num_gaussians"])
    size_mb = float(sa["size_mb_decimal"])
    sc = rcfg["scene_config"]
    fp = rcfg["method_config"]["fixed_params"]
    return {
        "scene": scene,
        "kind": paper["kind"],
        "scene_profile": sc.get("scene_profile"),
        "images": sc["images"],
        "compaction_min_opacity": float(fp["smol_compaction_min_opacity"]),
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
        "skipped_nonfinite_grad_steps": int(manifest.get("skipped_nonfinite_grad_steps", 0)),
        "oob_pruned": inv["oob_pruned"],
        "w_warmup_nonzero": inv["w_warmup_nonzero"],
        "w_post_zero": inv["w_post_zero"],
        "mlp_oct_diagnostics": (ev.get("mlp_diagnostics") or {}).get("mlp_oct"),
        "paper_target_v3": paper,
        "delta_vs_paper_v3": {
            "psnr_db": float(em["psnr_f32"]) - float(paper["psnr"]),
            "ssim": float(em["ssim_f32"]) - float(paper["ssim"]),
            "inria_lpips": float(em["inria_lpips_vgg_f32"]) - float(paper["inria_lpips"]),
            "size_mb": size_mb - float(paper["size_mb"]),
            "size_pct": (size_mb - float(paper["size_mb"])) / float(paper["size_mb"]) * 100.0,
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
    }
    paper = {
        "psnr": mean([PAPER_V3[n]["psnr"] for n in present]),
        "ssim": mean([PAPER_V3[n]["ssim"] for n in present]),
        "inria_lpips": mean([PAPER_V3[n]["inria_lpips"] for n in present]),
        "size_mb": mean([PAPER_V3[n]["size_mb"] for n in present]),
    }
    return {
        "count": len(present),
        "total": len(names),
        "scenes": present,
        "ours": ours,
        "paper_v3": paper,
        "delta_vs_paper_v3": {
            "psnr_db": ours["psnr_f32"] - paper["psnr"],
            "ssim": ours["ssim_f32"] - paper["ssim"],
            "inria_lpips": ours["inria_lpips_f32"] - paper["inria_lpips"],
            "size_mb": ours["size_mb_decimal"] - paper["size_mb"],
            "size_pct": (ours["size_mb_decimal"] - paper["size_mb"]) / paper["size_mb"] * 100.0,
        },
    }


def _write_summary(exp_root: Path, records: Dict[str, Dict[str, Any]]) -> None:
    indoor = ["bonsai", "counter", "kitchen", "room"]
    outdoor = ["garden", "bicycle", "stump", "treehill", "flowers"]
    summary = {
        "generated_at_local": _now_str(),
        "completed_count": len(records),
        "eval_mode": "in_memory_bitstream_nozip",
        "scenes": records,
        "group_averages": {
            "indoor_4": _group_avg(records, indoor),
            "outdoor_5": _group_avg(records, outdoor),
            "all_9": _group_avg(records, outdoor + indoor),
        },
    }
    _atomic_write_json(exp_root / "smol_mipnerf360_summary.json", summary)

    csv_path = exp_root / "smol_mipnerf360_table.csv"
    fields = [
        "scene", "kind", "images", "num_gaussians", "size_mb_decimal", "bps",
        "psnr_f32", "psnr_u8", "ssim_f32", "inria_lpips_vgg_f32",
        "lpips_vgg_norm_true_f32", "rendering_fps",
    ]
    tmp_csv = Path(str(csv_path) + ".tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sc in DEFAULT_SCENES:
            if sc in records:
                writer.writerow({k: records[sc][k] for k in fields})
    os.replace(tmp_csv, csv_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Mip-NeRF 360 Smol-GS experiments via rd_experiment_manager (no .zip export)."
    )
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES, choices=DEFAULT_SCENES)
    parser.add_argument("--method", default="smol_gs", choices=["smol_gs", "geometry_gs_step1"])
    parser.add_argument("--rate-point", default="smol_base")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", default=str(REPO_ROOT / "experiments/smol_mipnerf360_nozip"))
    parser.add_argument("--eval-interval", type=int, default=2500)
    parser.add_argument("--keep-checkpoints", action="store_true", default=False)
    parser.add_argument("--min-free-gb", type=float, default=14.0)
    args = parser.parse_args()

    exp_root = Path(os.path.abspath(args.output_root))
    logs_dir = exp_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    eval_script = REPO_ROOT / "scripts/eval_smol_nozip.py"
    bundle = load_rd_protocol()

    records: Dict[str, Dict[str, Any]] = {}
    exp_prefix = "smol" if args.method == "smol_gs" else str(args.method)
    for scene in args.scenes:
        exp_id = f"{exp_prefix}_{args.rate_point}_{scene}_s{args.seed}"
        exp_dir = exp_root / exp_id
        nozip_path = exp_dir / "metrics/nozip_rd_eval.json"
        manifest_path = exp_dir / "smol_run_manifest.json"
        ck35 = exp_dir / "checkpoints/stage_ckpt_step35000.pth"

        rcfg = resolve_experiment_config(
            bundle=bundle,
            method=args.method,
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
                normalize_run_metrics(str(exp_dir), method=args.method)
                records[scene] = _collect_record(scene, exp_dir, rcfg)
                _write_summary(exp_root, records)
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
                f"[{_now_str()}] START {scene} ({sc['scene_profile']} {sc['images']}, free={fg:.2f}GiB) -> {log_path}",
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
        eval_log = logs_dir / f"{scene}_eval_nozip.log"
        with open(eval_log, "w", encoding="utf-8") as elh:
            p_ev = subprocess.run(eval_cmd, cwd=str(REPO_ROOT), stdout=elh, stderr=subprocess.STDOUT, check=False)
        if p_ev.returncode != 0:
            raise RuntimeError(f"eval_smol_nozip failed for {scene} rc={p_ev.returncode}; see {eval_log}")

        normalize_run_metrics(str(exp_dir), method=args.method)
        if not args.keep_checkpoints and (exp_dir / "checkpoints").is_dir():
            for pth in (exp_dir / "checkpoints").glob("*.pth"):
                pth.unlink()

        rec = _collect_record(scene, exp_dir, rcfg)
        records[scene] = rec
        _write_summary(exp_root, records)
        dp = rec["delta_vs_paper_v3"]
        print(
            f"[{_now_str()}] DONE {scene:9s}: N={rec['num_gaussians']:7d} "
            f"Size={rec['size_mb_decimal']:6.3f}MB ({dp['size_pct']:+5.1f}%) "
            f"PSNR={rec['psnr_f32']:.4f} ({dp['psnr_db']:+6.3f}) "
            f"SSIM={rec['ssim_f32']:.4f} Inria={rec['inria_lpips_vgg_f32']:.4f} "
            f"NormT={rec['lpips_vgg_norm_true_f32']:.4f} FPS={rec['rendering_fps']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
