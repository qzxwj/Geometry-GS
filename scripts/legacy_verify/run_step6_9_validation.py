"""Step 6.9 Validation Runner: Complete Smol-GS Package Export, Round-trip, FP16 Audit & Isolated Subprocess Eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict

import lpips
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.run_step6_8_coordinate_compression import _build_args, _create_empty_trainer_for_30k
from utils.camera_utils import cameraList_from_camInfos
from utils.smol_package_codec import (
    compare_encoder_snapshot_vs_decoded_model,
    decode_smol_package,
    evaluate_decoded_model_quality_and_fps,
    export_smol_package,
    validate_final_encoding_snapshot,
)
from utils.smol_stage_entry import _load_scene_info
from utils.system_utils import mkdir_p


DEFAULT_CKPT_35K = os.path.join(
    REPO_ROOT,
    "outputs/smol_stage5_truck/checkpoints/stage_ckpt_step35000.pth",
)
DEFAULT_SOURCE_PATH = os.path.join(REPO_ROOT, "data/tandt/truck")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "outputs/smol_stage6_9_export")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            blk = handle.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _bytes_info(num_bytes: int) -> Dict[str, Any]:
    b = int(num_bytes)
    return {
        "bytes": b,
        "mb_decimal": float(b) / 1e6,
        "mib_binary": float(b) / float(1024 * 1024),
    }


def _rate_comparison(enc_out: Dict[str, Any]) -> Dict[str, Any]:
    nll = enc_out["nll_summary"]
    sb = enc_out["size_breakdown"]
    f_est = float(nll["feature_nll_estimated_bits"])
    s_est = float(nll["scaling_nll_estimated_bits"])
    attr_est = f_est + s_est

    f_stats = enc_out["feature_stats"]
    s_stats = enc_out["scaling_stats"]
    f_total_bits = float(f_stats.total_bytes * 8)
    s_total_bits = float(s_stats.total_bytes * 8)
    f_payload_bits = float(f_stats.raw_payload_bytes * 8)
    s_payload_bits = float(s_stats.raw_payload_bytes * 8)
    attr_total_bits = f_total_bits + s_total_bits
    attr_payload_bits = f_payload_bits + s_payload_bits

    zm = sb["zip_members"]
    f_zip_bits = float(zm["features.smolac"]["zip_compressed_bytes"] * 8)
    s_zip_bits = float(zm["scales.smolac"]["zip_compressed_bytes"] * 8)
    attr_zip_bits = f_zip_bits + s_zip_bits

    num_pts = int(sb["num_gaussians"])
    return {
        "num_gaussians": num_pts,
        "estimated_nll": {
            "feature_bits": f_est,
            "scaling_bits": s_est,
            "total_attr_bits": attr_est,
            "feature_bits_per_splat": f_est / num_pts,
            "scaling_bits_per_splat": s_est / num_pts,
            "total_attr_bits_per_splat": attr_est / num_pts,
        },
        "actual_smolac_payload_only": {
            "feature_bits": f_payload_bits,
            "scaling_bits": s_payload_bits,
            "total_attr_bits": attr_payload_bits,
            "feature_ratio_vs_nll": f_payload_bits / f_est,
            "scaling_ratio_vs_nll": s_payload_bits / s_est,
            "total_ratio_vs_nll": attr_payload_bits / attr_est,
        },
        "actual_smolac_file_with_headers": {
            "feature_bits": f_total_bits,
            "scaling_bits": s_total_bits,
            "total_attr_bits": attr_total_bits,
            "feature_overhead_bits": f_total_bits - f_payload_bits,
            "scaling_overhead_bits": s_total_bits - s_payload_bits,
            "feature_bits_per_splat": f_total_bits / num_pts,
            "scaling_bits_per_splat": s_total_bits / num_pts,
            "total_attr_bits_per_splat": attr_total_bits / num_pts,
            "feature_ratio_vs_nll": f_total_bits / f_est,
            "scaling_ratio_vs_nll": s_total_bits / s_est,
            "total_ratio_vs_nll": attr_total_bits / attr_est,
        },
        "zip_deflated_attr_streams": {
            "feature_bits": f_zip_bits,
            "scaling_bits": s_zip_bits,
            "total_attr_bits": attr_zip_bits,
            "total_ratio_vs_nll": attr_zip_bits / attr_est,
            "zip_gain_bytes_on_attrs": int(
                (f_stats.total_bytes + s_stats.total_bytes)
                - (
                    zm["features.smolac"]["zip_compressed_bytes"]
                    + zm["scales.smolac"]["zip_compressed_bytes"]
                )
            ),
        },
        "lower_bound_stats": nll["lower_bound_stats"],
    }


def _run_isolated_subprocess_eval(
    zip_path: str,
    source_path: str,
    resolution: int,
    eval_split: bool,
    renders_dir: str,
    save_render_count: int,
    fps_repeats: int,
    white_background: bool = False,
    images: str = "images",
    lod: int = 0,
) -> Dict[str, Any]:
    """Decode & render `.zip` from a clean `/tmp` cwd with ONLY a copy of the `.zip`."""
    with tempfile.TemporaryDirectory(prefix="smol_step6_9_iso_") as iso_dir:
        iso_zip = os.path.join(iso_dir, os.path.basename(zip_path))
        shutil.copy2(zip_path, iso_zip)
        out_json = os.path.join(iso_dir, "isolated_eval.json")
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO_ROOT

        cmd = [
            sys.executable,
            "-m",
            "utils.smol_package_codec",
            "eval-zip",
            "--zip-path",
            iso_zip,
            "--source-path",
            source_path,
            "--resolution",
            str(int(resolution)),
            "--images",
            str(images),
            "--lod",
            str(int(lod)),
            "--out-json",
            out_json,
            "--save-renders-dir",
            renders_dir,
            "--save-render-count",
            str(int(save_render_count)),
            "--fps-repeats",
            str(int(fps_repeats)),
            "--device",
            "cuda",
        ]
        if white_background:
            cmd.append("--white_background")
        if eval_split:
            cmd.append("--eval")
        else:
            cmd.append("--no_eval")

        proc = subprocess.run(
            cmd,
            cwd=iso_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Isolated subprocess eval failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
            )
        with open(out_json, "r", encoding="utf-8") as handle:
            res = json.load(handle)
        res["isolated_cwd"] = iso_dir
        res["subprocess_returncode"] = int(proc.returncode)
        return res


@torch.no_grad()
def _compare_fp16_vs_fp32_precision(
    fp32_enc: Dict[str, Any],
    fp16_dec: Dict[str, Any],
    fp32_dec_quality: Dict[str, Any],
    fp16_dec_quality: Dict[str, Any],
) -> Dict[str, Any]:
    """Quantify FP16 MLP storage impact against FP32 reference (Step 6.9 Req 4)."""
    ep32 = fp32_enc["entropy_params"]
    ep16 = fp16_dec["entropy_params"]

    def _diff(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
        d = (b.detach().float() - a.detach().float()).abs()
        return {"mae": float(d.mean().item()), "max_abs": float(d.max().item())}

    f_sym_eq = int(torch.equal(fp32_enc["feature_symbols"], fp16_dec["feature_symbols"]))
    s_sym_eq = int(torch.equal(fp32_enc["scaling_symbols"], fp16_dec["scaling_symbols"]))
    f_sym_mismatch_elems = int((fp32_enc["feature_symbols"] != fp16_dec["feature_symbols"]).sum().item())
    s_sym_mismatch_elems = int((fp32_enc["scaling_symbols"] != fp16_dec["scaling_symbols"]).sum().item())

    return {
        "entropy_params_delta_fp16_vs_fp32": {
            "feature_mean": _diff(ep32.feature_mean, ep16.feature_mean),
            "feature_std": _diff(ep32.feature_std, ep16.feature_std),
            "feature_step": _diff(ep32.feature_step, ep16.feature_step),
            "scaling_mean": _diff(ep32.scaling_mean, ep16.scaling_mean),
            "scaling_std": _diff(ep32.scaling_std, ep16.scaling_std),
            "scaling_step": _diff(ep32.scaling_step, ep16.scaling_step),
        },
        "int_cdf_hashes_exact_match_fp16_vs_fp32": {
            "features": bool(
                fp32_enc["feature_stats"].int_cdf_hashes
                == fp16_dec["feature_decode_stats"].int_cdf_hashes
            ),
            "scales": bool(
                fp32_enc["scaling_stats"].int_cdf_hashes
                == fp16_dec["scaling_decode_stats"].int_cdf_hashes
            ),
        },
        "hard_symbol_match_fp16_vs_fp32": {
            "feature_exact": bool(f_sym_eq),
            "feature_mismatch_elements": f_sym_mismatch_elems,
            "feature_total_elements": int(fp32_enc["feature_symbols"].numel()),
            "scaling_exact": bool(s_sym_eq),
            "scaling_mismatch_elements": s_sym_mismatch_elems,
            "scaling_total_elements": int(fp32_enc["scaling_symbols"].numel()),
        },
        "rendering_quality_delta_fp16_minus_fp32": {
            "psnr_diff": float(fp16_dec_quality["psnr"] - fp32_dec_quality["psnr"]),
            "ssim_diff": float(fp16_dec_quality["ssim"] - fp32_dec_quality["ssim"]),
            "lpips_diff": float(fp16_dec_quality["lpips"] - fp32_dec_quality["lpips"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 6.9 complete Smol-GS export & validation.")
    parser.add_argument("--ckpt-35k", default=DEFAULT_CKPT_35K)
    parser.add_argument("--source-path", default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--images", type=str, default="images")
    parser.add_argument("--lod", type=int, default=0)
    parser.add_argument("--white_background", action="store_true", default=False)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--fps-repeats", type=int, default=5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Step 6.9 validation.")

    mkdir_p(args.out_dir)
    ckpt_sha_before = _file_sha256(args.ckpt_35k)
    ckpt_bytes = os.path.getsize(args.ckpt_35k)

    eval_split = not bool(args.no_eval)
    dataset, opt, pipe = _build_args(
        source_path=args.source_path,
        model_path=args.out_dir,
        resolution=args.resolution,
        eval_split=eval_split,
        white_background=bool(args.white_background),
        images=str(args.images),
        lod=int(args.lod),
    )
    scene_info = _load_scene_info(dataset)
    train_cams = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
    test_cams = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)

    trainer = _create_empty_trainer_for_30k(
        dataset=dataset,
        opt=opt,
        pipe=pipe,
        scene_info=scene_info,
        train_cams=train_cams,
        seed=0,
        use_prefilter=True,
    )
    loaded_step = trainer.load_checkpoint(args.ckpt_35k)
    if loaded_step != 35_000:
        raise RuntimeError(f"Expected 35k checkpoint, got global_step={loaded_step}.")

    model = trainer.model
    snapshot_check = validate_final_encoding_snapshot(model)

    lpips_fn = lpips.LPIPS(net="vgg").to(device="cuda").eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    results_by_dtype: Dict[str, Any] = {}
    enc_outputs: Dict[str, Any] = {}
    dec_outputs: Dict[str, Any] = {}
    dec_qualities: Dict[str, Any] = {}

    for dtype in ("float32", "float16"):
        print(f"[Step 6.9] Exporting & validating mlp_dtype={dtype}...", flush=True)
        zip_path = os.path.join(args.out_dir, f"smol_truck_35k_{dtype}.zip")
        enc_out = export_smol_package(
            model=model,
            zip_path=zip_path,
            mlp_dtype=dtype,
            context_batch_size=4096,
            cuda_chunk_size=10000,
            return_int_cdf_hashes=True,
        )
        torch.cuda.reset_peak_memory_stats()
        dec_out = decode_smol_package(
            zip_path=zip_path,
            device="cuda",
            verify_integrity=True,
            return_int_cdf_hashes=True,
        )
        roundtrip_13 = compare_encoder_snapshot_vs_decoded_model(
            enc_out=enc_out,
            dec_out=dec_out,
            test_cams=test_cams,
            pipe=pipe,
            bg_color=trainer.bg_color,
            use_prefilter=True,
        )
        dec_quality = evaluate_decoded_model_quality_and_fps(
            model=dec_out["model"],
            test_cams=test_cams,
            pipe=pipe,
            bg_color=trainer.bg_color,
            use_prefilter=True,
            lpips_fn=lpips_fn,
            fps_repeats=int(args.fps_repeats),
            save_renders_dir=None,
            save_render_count=0,
        )

        # True independent fresh subprocess decode + render eval from isolated /tmp cwd
        renders_dir = os.path.join(args.out_dir, f"decoded_renders_{dtype}")
        iso_res = _run_isolated_subprocess_eval(
            zip_path=zip_path,
            source_path=args.source_path,
            resolution=args.resolution,
            eval_split=eval_split,
            renders_dir=renders_dir,
            save_render_count=4,
            fps_repeats=int(args.fps_repeats),
            white_background=bool(args.white_background),
            images=str(args.images),
            lod=int(args.lod),
        )

        # Cross-check isolated subprocess metrics match in-process decoded model
        iso_eval = iso_res["evaluation"]
        inproc_vs_subproc = {
            "psnr_abs_diff": abs(float(iso_eval["psnr"]) - float(dec_quality["psnr"])),
            "ssim_abs_diff": abs(float(iso_eval["ssim"]) - float(dec_quality["ssim"])),
            "lpips_abs_diff": abs(float(iso_eval["lpips"]) - float(dec_quality["lpips"])),
            "feature_int_cdf_exact_match": bool(
                iso_res["feature_int_cdf_hashes"]
                == enc_out["feature_stats"].int_cdf_hashes
            ),
            "scaling_int_cdf_exact_match": bool(
                iso_res["scaling_int_cdf_hashes"]
                == enc_out["scaling_stats"].int_cdf_hashes
            ),
        }

        enc_outputs[dtype] = enc_out
        dec_outputs[dtype] = dec_out
        dec_qualities[dtype] = dec_quality

        results_by_dtype[dtype] = {
            "zip_path": zip_path,
            "encode_timings": enc_out["timings"],
            "size_breakdown": enc_out["size_breakdown"],
            "rate_comparison": _rate_comparison(enc_out),
            "roundtrip_13_checks": roundtrip_13,
            "in_process_decode_timings": dec_out["timings"],
            "in_process_decode_memory": dec_out["memory"],
            "in_process_decoded_quality_and_fps": {
                k: v for k, v in dec_quality.items() if k != "per_view_metrics"
            },
            "isolated_subprocess_eval": {
                "isolated_cwd": iso_res["isolated_cwd"],
                "returncode": iso_res["subprocess_returncode"],
                "decode_timings": iso_res["decode_timings"],
                "decode_memory": iso_res["decode_memory"],
                "peak_gpu_after_render_mb": iso_res["peak_gpu_after_render_mb"],
                "evaluation_summary": {
                    k: v for k, v in iso_eval.items() if k != "per_view_metrics"
                },
                "per_view_metrics": iso_eval["per_view_metrics"],
            },
            "in_process_vs_isolated_subprocess": inproc_vs_subproc,
        }

    fp16_vs_fp32_audit = _compare_fp16_vs_fp32_precision(
        fp32_enc=enc_outputs["float32"],
        fp16_dec=dec_outputs["float16"],
        fp32_dec_quality=dec_qualities["float32"],
        fp16_dec_quality=dec_qualities["float16"],
    )

    ckpt_sha_after = _file_sha256(args.ckpt_35k)
    if ckpt_sha_before != ckpt_sha_after:
        raise RuntimeError("35k checkpoint was unexpectedly modified during export!")

    summary = {
        "ckpt_35k": os.path.abspath(args.ckpt_35k),
        "ckpt_35k_size": _bytes_info(ckpt_bytes),
        "ckpt_35k_sha256_before": ckpt_sha_before,
        "ckpt_35k_sha256_after": ckpt_sha_after,
        "ckpt_35k_unchanged": True,
        "source_path": os.path.abspath(args.source_path),
        "resolution": int(args.resolution),
        "eval_split": eval_split,
        "num_train_cameras": len(train_cams),
        "num_test_cameras": len(test_cams),
        "snapshot_validation": snapshot_check,
        "fp16_vs_fp32_precision_audit": fp16_vs_fp32_audit,
        "packages": results_by_dtype,
    }

    summary_path = os.path.join(args.out_dir, "step6_9_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"[Step 6.9] Validation complete! Summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
