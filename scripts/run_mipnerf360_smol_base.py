"""Resumable Mip-NeRF 360 `smol_base` batch runner and Paper Table A15 report generator."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.rd_experiment_manager import summarize_experiments

EXPERIMENTS_ROOT = os.path.join(REPO_ROOT, "experiments")
LOGS_DIR = os.path.join(EXPERIMENTS_ROOT, "mipnerf360_smol_base_logs")
REPORT_MD_PATH = os.path.join(EXPERIMENTS_ROOT, "mipnerf360_smol_base_report.md")
REPORT_JSON_PATH = os.path.join(EXPERIMENTS_ROOT, "mipnerf360_smol_base_comparison.json")
RD_SUMMARY_CSV = os.path.join(EXPERIMENTS_ROOT, "rd_summary.csv")
RD_SUMMARY_JSON = os.path.join(EXPERIMENTS_ROOT, "rd_summary.json")

PAPER_TABLE_A15: Dict[str, Dict[str, Any]] = {
    "garden": {"images": "images_4", "kind": "outdoor", "psnr": 27.327, "ssim": 0.844, "lpips": 0.157, "size_mb": 11.283},
    "bicycle": {"images": "images_4", "kind": "outdoor", "psnr": 24.881, "ssim": 0.720, "lpips": 0.310, "size_mb": 5.644},
    "stump": {"images": "images_4", "kind": "outdoor", "psnr": 26.658, "ssim": 0.767, "lpips": 0.271, "size_mb": 7.015},
    "bonsai": {"images": "images_2", "kind": "indoor", "psnr": 32.971, "ssim": 0.945, "lpips": 0.188, "size_mb": 4.010},
    "counter": {"images": "images_2", "kind": "indoor", "psnr": 29.707, "ssim": 0.914, "lpips": 0.191, "size_mb": 4.498},
    "kitchen": {"images": "images_2", "kind": "indoor", "psnr": 31.440, "ssim": 0.925, "lpips": 0.133, "size_mb": 4.470},
    "room": {"images": "images_2", "kind": "indoor", "psnr": 32.088, "ssim": 0.924, "lpips": 0.206, "size_mb": 2.858},
    "treehill": {"images": "images_4", "kind": "outdoor", "psnr": 23.210, "ssim": 0.635, "lpips": 0.396, "size_mb": 3.782},
    "flowers": {"images": "images_4", "kind": "outdoor", "psnr": 21.519, "ssim": 0.587, "lpips": 0.379, "size_mb": 9.178},
}

REPORT_SCENE_ORDER = [
    "garden",
    "bicycle",
    "stump",
    "bonsai",
    "counter",
    "kitchen",
    "room",
    "treehill",
    "flowers",
]

EXECUTION_ORDER = [
    "garden",
    "room",
    "bonsai",
    "counter",
    "kitchen",
    "bicycle",
    "stump",
    "treehill",
    "flowers",
]


def _now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _free_disk_gb(path: str = "/root/autodl-tmp") -> float:
    return float(shutil.disk_usage(path).free) / float(1024 ** 3)


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else None


def discover_completed_scenes() -> Dict[str, Dict[str, Any]]:
    """Scan `experiments/*/metrics/rd_metrics.json` for completed `mipnerf360` `smol_base` runs."""
    completed: Dict[str, Dict[str, Any]] = {}
    if not os.path.isdir(EXPERIMENTS_ROOT):
        return completed

    for entry in sorted(os.listdir(EXPERIMENTS_ROOT)):
        exp_dir = os.path.join(EXPERIMENTS_ROOT, entry)
        if not os.path.isdir(exp_dir):
            continue
        metrics_path = os.path.join(exp_dir, "metrics", "rd_metrics.json")
        metrics = _read_json(metrics_path)
        if not metrics:
            continue

        scene = str(metrics.get("scene") or "")
        if scene not in PAPER_TABLE_A15:
            continue
        expected_images = PAPER_TABLE_A15[scene]["images"]
        if (
            metrics.get("method") != "smol_gs"
            or metrics.get("dataset") != "mipnerf360"
            or metrics.get("rate_point") != "smol_base"
            or metrics.get("images") != expected_images
            or int(metrics.get("resolution") or 0) != 1
        ):
            continue

        manifest = _read_json(os.path.join(exp_dir, "smol_run_manifest.json"))
        if manifest is not None:
            if (
                manifest.get("status") != "completed"
                or int(manifest.get("global_step") or 0) != 35000
                or not bool(manifest.get("geometry_committed", False))
            ):
                continue

        completed[scene] = {
            "exp_id": str(metrics.get("exp_id") or entry),
            "exp_dir": os.path.abspath(exp_dir),
            "metrics": metrics,
            "manifest": manifest,
        }

    return completed


def _mean(values: List[float]) -> Optional[float]:
    return float(sum(values) / len(values)) if values else None


def _compute_group_summary(
    scenes: List[str],
    completed: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    done_scenes = [s for s in scenes if s in completed]
    if not done_scenes:
        return {"count": 0, "total": len(scenes), "scenes": []}

    ours_psnr_f32: List[float] = []
    ours_psnr_u8: List[float] = []
    ours_ssim_f32: List[float] = []
    ours_ssim_u8: List[float] = []
    ours_lpips_f32: List[float] = []
    ours_lpips_u8: List[float] = []
    ours_size_mb: List[float] = []
    ours_size_mib: List[float] = []
    ours_fps: List[float] = []
    ours_n: List[float] = []

    paper_psnr: List[float] = []
    paper_ssim: List[float] = []
    paper_lpips: List[float] = []
    paper_size_mb: List[float] = []

    for scene in done_scenes:
        m = completed[scene]["metrics"]
        p = PAPER_TABLE_A15[scene]
        ours_psnr_f32.append(float(m["psnr_f32"]))
        ours_psnr_u8.append(float(m["psnr_png_u8"]))
        ours_ssim_f32.append(float(m["ssim_f32"]))
        ours_ssim_u8.append(float(m["ssim_png_u8"]))
        ours_lpips_f32.append(float(m["lpips_f32"]))
        ours_lpips_u8.append(float(m["lpips_png_u8"]))
        ours_size_mb.append(float(m["size_mb_decimal"]))
        ours_size_mib.append(float(m["size_mib"]))
        ours_fps.append(float(m["rendering_fps"]))
        ours_n.append(float(m["num_gaussians"]))

        paper_psnr.append(float(p["psnr"]))
        paper_ssim.append(float(p["ssim"]))
        paper_lpips.append(float(p["lpips"]))
        paper_size_mb.append(float(p["size_mb"]))

    m_psnr = _mean(ours_psnr_f32)
    m_ssim = _mean(ours_ssim_f32)
    m_lpips = _mean(ours_lpips_f32)
    m_size = _mean(ours_size_mb)
    p_psnr = _mean(paper_psnr)
    p_ssim = _mean(paper_ssim)
    p_lpips = _mean(paper_lpips)
    p_size = _mean(paper_size_mb)

    return {
        "count": len(done_scenes),
        "total": len(scenes),
        "scenes": done_scenes,
        "ours": {
            "num_gaussians": _mean(ours_n),
            "psnr_f32": m_psnr,
            "psnr_png_u8": _mean(ours_psnr_u8),
            "ssim_f32": m_ssim,
            "ssim_png_u8": _mean(ours_ssim_u8),
            "lpips_f32": m_lpips,
            "lpips_png_u8": _mean(ours_lpips_u8),
            "size_mb_decimal": m_size,
            "size_mib": _mean(ours_size_mib),
            "rendering_fps": _mean(ours_fps),
        },
        "paper": {
            "psnr": p_psnr,
            "ssim": p_ssim,
            "lpips": p_lpips,
            "size_mb": p_size,
        },
        "delta_f32_minus_paper": {
            "psnr": (m_psnr - p_psnr) if (m_psnr is not None and p_psnr is not None) else None,
            "ssim": (m_ssim - p_ssim) if (m_ssim is not None and p_ssim is not None) else None,
            "lpips": (m_lpips - p_lpips) if (m_lpips is not None and p_lpips is not None) else None,
            "size_mb": (m_size - p_size) if (m_size is not None and p_size is not None) else None,
            "size_pct": ((m_size - p_size) / p_size * 100.0) if (m_size is not None and p_size) else None,
        },
    }


def _fmt_delta(val: Optional[float], decimals: int = 4, suffix: str = "") -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{decimals}f}{suffix}"


def write_reports(completed: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Refresh unified RD summary and write Markdown + JSON Table A15 alignment reports."""
    summarize_experiments(EXPERIMENTS_ROOT, out_csv=RD_SUMMARY_CSV, out_json=RD_SUMMARY_JSON)

    rows_payload: List[Dict[str, Any]] = []
    for scene in REPORT_SCENE_ORDER:
        paper = PAPER_TABLE_A15[scene]
        entry = completed.get(scene)
        if entry is None:
            rows_payload.append(
                {
                    "scene": scene,
                    "kind": paper["kind"],
                    "images": paper["images"],
                    "status": "pending",
                    "paper": paper,
                    "ours": None,
                    "delta_f32_minus_paper": None,
                }
            )
            continue

        m = entry["metrics"]
        manifest = entry.get("manifest") or {}
        d_psnr = float(m["psnr_f32"]) - float(paper["psnr"])
        d_ssim = float(m["ssim_f32"]) - float(paper["ssim"])
        d_lpips = float(m["lpips_f32"]) - float(paper["lpips"])
        d_size_mb = float(m["size_mb_decimal"]) - float(paper["size_mb"])
        d_size_pct = d_size_mb / float(paper["size_mb"]) * 100.0
        rows_payload.append(
            {
                "scene": scene,
                "kind": paper["kind"],
                "images": paper["images"],
                "status": "completed",
                "exp_id": entry["exp_id"],
                "exp_dir": entry["exp_dir"],
                "paper": paper,
                "ours": {
                    "num_gaussians": int(m["num_gaussians"]),
                    "psnr_f32": float(m["psnr_f32"]),
                    "psnr_png_u8": float(m["psnr_png_u8"]),
                    "ssim_f32": float(m["ssim_f32"]),
                    "ssim_png_u8": float(m["ssim_png_u8"]),
                    "lpips_f32": float(m["lpips_f32"]),
                    "lpips_png_u8": float(m["lpips_png_u8"]),
                    "size_bytes_final_zip": int(m["size_bytes_final_zip"]),
                    "size_mb_decimal": float(m["size_mb_decimal"]),
                    "size_mib": float(m["size_mib"]),
                    "rendering_fps": float(m["rendering_fps"]),
                    "zip_path": m.get("zip_path"),
                    "elapsed_sec": manifest.get("elapsed_sec"),
                    "peak_gpu_memory_mb": manifest.get("peak_gpu_memory_mb"),
                    "skipped_nonfinite_grad_steps": manifest.get("skipped_nonfinite_grad_steps"),
                },
                "delta_f32_minus_paper": {
                    "psnr": d_psnr,
                    "ssim": d_ssim,
                    "lpips": d_lpips,
                    "size_mb": d_size_mb,
                    "size_pct": d_size_pct,
                },
            }
        )

    indoor_scenes = [s for s in REPORT_SCENE_ORDER if PAPER_TABLE_A15[s]["kind"] == "indoor"]
    outdoor_scenes = [s for s in REPORT_SCENE_ORDER if PAPER_TABLE_A15[s]["kind"] == "outdoor"]
    groups = {
        "completed_subset": _compute_group_summary(REPORT_SCENE_ORDER, completed),
        "indoor_4": _compute_group_summary(indoor_scenes, completed),
        "outdoor_5": _compute_group_summary(outdoor_scenes, completed),
        "all_9": _compute_group_summary(REPORT_SCENE_ORDER, completed),
    }

    comparison_payload = {
        "generated_at_local": _now_str(),
        "protocol": {
            "method": "smol_gs",
            "rate_point": "smol_base",
            "outdoor_images": "images_4",
            "indoor_images": "images_2",
            "resolution": 1,
            "target_steps": 35000,
            "opacity_reg_mode": "visible_only",
            "grad_clip_norm": 2.0,
            "mlp_grad_clip_norm": 0.0,
            "skip_nonfinite_grad": True,
            "grad_spike_skip_norm": 0.0,
            "log_scale_max": 3.0,
            "log_scale_max_aspect": 6.0,
        },
        "completed_count": len(completed),
        "total_scenes": len(REPORT_SCENE_ORDER),
        "scenes": rows_payload,
        "group_averages": groups,
    }

    os.makedirs(EXPERIMENTS_ROOT, exist_ok=True)
    tmp_json = REPORT_JSON_PATH + ".tmp"
    with open(tmp_json, "w", encoding="utf-8") as handle:
        json.dump(comparison_payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_json, REPORT_JSON_PATH)

    md_lines: List[str] = [
        "# Mip-NeRF 360 全场景 `Smol-GS-base` 与论文 Table A15 对齐报告",
        "",
        f"- **更新时间**：`{_now_str()}`（已完成 **`{len(completed)} / {len(REPORT_SCENE_ORDER)}`** 场景）",
        "- **统一协议**：室外 `images_4` / 室内 `images_2`（`-r 1`）、`35,000` 步、`--smol_opacity_reg_mode visible_only --smol_grad_clip_norm 2.0 --smol_skip_nonfinite_grad --smol_log_scale_max 3.0 --smol_log_scale_max_aspect 6.0`（`raw_scaling` 限幅 `[-10, 10]`、解码尺度长短轴比下界 `max_axis/500` 及 `1e-6`、`mlp_grad_clip_norm=0.0`、`grad_spike_skip_norm=0.0`）",
        f"- **磁盘剩余空间**：`{_free_disk_gb():.2f} GiB`",
        "",
        "## 1. 逐场景指标对比（按论文 Table A15 顺序）",
        "",
        "| 场景 | 口径 | 状态 | $N$ | Ours PSNR (`f32`/`u8`) | Paper PSNR | ΔPSNR | Ours SSIM (`f32`/`u8`) | Paper SSIM | ΔSSIM | Ours LPIPS (`f32`/`u8`) | Paper LPIPS | ΔLPIPS | Ours 体积 (MB / MiB) | Paper Size (MB) | ΔSize | FPS | Skip NaN |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in rows_payload:
        p = row["paper"]
        o = row["ours"]
        d = row["delta_f32_minus_paper"]
        if o is None:
            md_lines.append(
                f"| `{row['scene']}` | `{row['images']}` | pending | — | — | {p['psnr']:.3f} | — | — | {p['ssim']:.3f} | — | — | {p['lpips']:.3f} | — | — | {p['size_mb']:.3f} | — | — | — |"
            )
            continue
        skip_str = str(o["skipped_nonfinite_grad_steps"]) if o["skipped_nonfinite_grad_steps"] is not None else "N/A"
        md_lines.append(
            f"| `{row['scene']}` | `{row['images']}` | completed | {o['num_gaussians']:,} | "
            f"{o['psnr_f32']:.4f} / {o['psnr_png_u8']:.4f} | {p['psnr']:.3f} | {_fmt_delta(d['psnr'], 4)} | "
            f"{o['ssim_f32']:.4f} / {o['ssim_png_u8']:.4f} | {p['ssim']:.3f} | {_fmt_delta(d['ssim'], 4)} | "
            f"{o['lpips_f32']:.4f} / {o['lpips_png_u8']:.4f} | {p['lpips']:.3f} | {_fmt_delta(d['lpips'], 4)} | "
            f"{o['size_mb_decimal']:.4f} / {o['size_mib']:.4f} | {p['size_mb']:.3f} | {_fmt_delta(d['size_pct'], 2, '%')} | "
            f"{o['rendering_fps']:.2f} | {skip_str} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. 分组均值对比（同子集内 Ours vs Paper）",
            "",
            "| 分组 | 完成数 | 平均 $N$ | Ours PSNR (`f32`/`u8`) | Paper PSNR | ΔPSNR | Ours SSIM (`f32`/`u8`) | Paper SSIM | ΔSSIM | Ours LPIPS (`f32`/`u8`) | Paper LPIPS | ΔLPIPS | Ours 体积 (MB / MiB) | Paper Size (MB) | ΔSize | 平均 FPS |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for label, gkey in (
        ("当前已完成子集", "completed_subset"),
        ("Indoor 4 场景 (`images_2`)", "indoor_4"),
        ("Outdoor 5 场景 (`images_4`)", "outdoor_5"),
        ("All 9 场景均值", "all_9"),
    ):
        g = groups[gkey]
        if g["count"] == 0:
            md_lines.append(
                f"| {label} | 0/{g['total']} | — | — | — | — | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        o = g["ours"]
        p = g["paper"]
        d = g["delta_f32_minus_paper"]
        md_lines.append(
            f"| {label} | {g['count']}/{g['total']} | {o['num_gaussians']:,.0f} | "
            f"{o['psnr_f32']:.4f} / {o['psnr_png_u8']:.4f} | {p['psnr']:.3f} | {_fmt_delta(d['psnr'], 4)} | "
            f"{o['ssim_f32']:.4f} / {o['ssim_png_u8']:.4f} | {p['ssim']:.3f} | {_fmt_delta(d['ssim'], 4)} | "
            f"{o['lpips_f32']:.4f} / {o['lpips_png_u8']:.4f} | {p['lpips']:.3f} | {_fmt_delta(d['lpips'], 4)} | "
            f"{o['size_mb_decimal']:.4f} / {o['size_mib']:.4f} | {p['size_mb']:.3f} | {_fmt_delta(d['size_pct'], 2, '%')} | "
            f"{o['rendering_fps']:.2f} |"
        )

    md_lines.extend(["", "## 3. 已完成实验目录清单", ""])
    for row in rows_payload:
        if row["status"] == "completed":
            md_lines.append(f"- `{row['scene']}` (`{row['images']}`): `{row['exp_dir']}`")

    tmp_md = REPORT_MD_PATH + ".tmp"
    with open(tmp_md, "w", encoding="utf-8") as handle:
        handle.write("\n".join(md_lines) + "\n")
    os.replace(tmp_md, REPORT_MD_PATH)

    return comparison_payload


def _tail_lines(path: str, n: int = 40) -> str:
    if not os.path.isfile(path):
        return "<log file missing>"
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()
    return "".join(lines[-n:])


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run all Mip-NeRF 360 scenes for Smol-GS-base.")
    parser.add_argument("--report-only", action="store_true", default=False)
    parser.add_argument("--min-free-gb", type=float, default=3.5)
    args = parser.parse_args(argv)

    completed = discover_completed_scenes()
    write_reports(completed)

    done_list = [s for s in EXECUTION_ORDER if s in completed]
    pending_list = [s for s in EXECUTION_ORDER if s not in completed]
    print(
        f"[{_now_str()}] Discovered {len(completed)}/{len(EXECUTION_ORDER)} completed scenes: {done_list}. "
        f"Pending ({len(pending_list)}): {pending_list}. Free disk: {_free_disk_gb():.2f} GiB.",
        flush=True,
    )

    if args.report_only or not pending_list:
        return 0

    os.makedirs(LOGS_DIR, exist_ok=True)
    total = len(EXECUTION_ORDER)
    for idx, scene in enumerate(EXECUTION_ORDER, start=1):
        if scene in completed:
            print(
                f"[{_now_str()}] [{idx}/{total}] SKIP scene={scene} (already completed: {completed[scene]['exp_id']})",
                flush=True,
            )
            continue

        free_gb = _free_disk_gb()
        if free_gb < float(args.min_free_gb):
            print(
                f"[{_now_str()}] [{idx}/{total}] ABORT scene={scene}: free disk {free_gb:.2f} GiB < {args.min_free_gb:.2f} GiB.",
                file=sys.stderr,
                flush=True,
            )
            write_reports(completed)
            return 2

        expected_images = PAPER_TABLE_A15[scene]["images"]
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(LOGS_DIR, f"{scene}_{ts}.log")
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "utils.rd_experiment_manager",
            "run",
            "--method",
            "smol_gs",
            "--dataset",
            "mipnerf360",
            "--scene",
            scene,
            "--rate-point",
            "smol_base",
        ]
        print(
            f"[{_now_str()}] [{idx}/{total}] START scene={scene} images={expected_images} free_disk_gb={free_gb:.2f} log={log_path}",
            flush=True,
        )
        with open(log_path, "w", encoding="utf-8") as log_handle:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log_handle, stderr=subprocess.STDOUT, check=False)

        if proc.returncode != 0:
            print(
                f"[{_now_str()}] [{idx}/{total}] FAILED scene={scene} rc={proc.returncode} log={log_path}\n"
                f"--- last 40 log lines ---\n{_tail_lines(log_path, 40)}",
                file=sys.stderr,
                flush=True,
            )
            completed = discover_completed_scenes()
            write_reports(completed)
            return int(proc.returncode)

        completed = discover_completed_scenes()
        write_reports(completed)
        if scene not in completed:
            print(
                f"[{_now_str()}] [{idx}/{total}] FAILED scene={scene}: process exited 0 but completed metrics/manifest not found.",
                file=sys.stderr,
                flush=True,
            )
            return 3

        m = completed[scene]["metrics"]
        manifest = completed[scene].get("manifest") or {}
        elapsed_s = manifest.get("elapsed_sec")
        elapsed_str = f"{float(elapsed_s):.1f}" if elapsed_s is not None else "N/A"
        print(
            f"[{_now_str()}] [{idx}/{total}] DONE scene={scene} N={int(m['num_gaussians'])} "
            f"PSNR_f32={float(m['psnr_f32']):.4f} SSIM_f32={float(m['ssim_f32']):.4f} "
            f"LPIPS_f32={float(m['lpips_f32']):.4f} Size_MB={float(m['size_mb_decimal']):.4f} "
            f"FPS={float(m['rendering_fps']):.2f} elapsed_s={elapsed_str} free_disk_gb={_free_disk_gb():.2f}",
            flush=True,
        )

    print(
        f"[{_now_str()}] ALL SCENES COMPLETE ({len(completed)}/{total}). Report: {REPORT_MD_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
