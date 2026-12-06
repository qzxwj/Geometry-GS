"""Real 20k snapshot verification diagnostics for Step 6.6 Attribute Arithmetic Codec.

Evaluates on the verified 20k tandt/truck checkpoint (stage_ckpt_step20000.pth):
  - Scenario A: N=16,384 subset, Step 4 Morton geometry, untrained Hash + MLP_h (FP32)
  - Scenario B: N=16,384 subset, Step 4 Morton geometry, 80-step NLL-fitted Hash + MLP_h (FP32)
                + downstream SmolAttributeDecoder output check
                + independent fresh Python subprocess cold decoding
  - Scenario C: Scenario B re-encoded with mlp_dtype='float16' (serialize-then-encode check)
  - Scenario D: Full N=563,413 20k snapshot Morton-canonicalized roundtrip, bitrate & speed check

Saves full metrics to outputs/step6_6_verify/step6_6_summary.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scene.smol_gaussian_model import SmolGaussianModel
from utils.smol_attribute_codec import (
    DEFAULT_CONTEXT_BATCH_SIZE,
    DEFAULT_CUDA_CHUNK_SIZE,
    decode_model_attributes_bundle,
    encode_model_attributes_bundle,
    save_attribute_bundle_dir,
)
from utils.smol_dedup import build_geometry_compression_snapshot
from utils.smol_octree_codec import encode_geometry_snapshot
from utils.smol_quantization import compute_gaussian_nll_rate_loss, training_quantization


CKPT_20K_PATH = os.path.join(
    ROOT_DIR,
    "outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth",
)
OUT_DIR = os.path.join(ROOT_DIR, "outputs/step6_6_verify")
SUMMARY_PATH = os.path.join(OUT_DIR, "step6_6_summary.json")


def _extract_subset_model(full_model: SmolGaussianModel, subset_n: int) -> SmolGaussianModel:
    full_n = full_model.num_gaussians
    idx = torch.linspace(0, full_n - 1, steps=subset_n, dtype=torch.long, device="cuda")

    sub_model = SmolGaussianModel(
        feat_dim=full_model.feat_dim,
        octree_depth=full_model.octree_depth,
        octree_embedding_dim=full_model.octree_embedding_dim,
        positional_encoding="octree",
        device="cuda",
    )
    with torch.no_grad():
        sub_model._xyz = torch.nn.Parameter(full_model._xyz.detach()[idx].contiguous())
        sub_model._feature = torch.nn.Parameter(full_model._feature.detach()[idx].contiguous())
        sub_model._scaling_controller = torch.nn.Parameter(
            full_model._scaling_controller.detach()[idx].contiguous()
        )
        sub_model.attribute_decoder.load_state_dict(
            full_model.attribute_decoder.state_dict(), strict=True
        )
    return sub_model


def _fit_entropy_context(
    xyz: torch.Tensor,
    feature: torch.Tensor,
    log_scaling: torch.Tensor,
    entropy_context: Any,
    steps: int = 80,
) -> float:
    entropy_context.train()
    opt = torch.optim.Adam(
        [
            {"params": list(entropy_context.hash_grid.parameters()), "lr": 5e-3},
            {"params": list(entropy_context.mlp_h.parameters()), "lr": 5e-3},
        ],
        eps=1e-15,
    )
    gen = torch.Generator(device=xyz.device).manual_seed(2026)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        ep = entropy_context(xyz, mode="train", detach_coords=True)
        z_f = training_quantization(feature, ep.feature_step, generator=gen)
        z_s = training_quantization(log_scaling, ep.scaling_step, generator=gen)
        nll = compute_gaussian_nll_rate_loss(z_f, z_s, ep, include_eq7_diagnostic=False)
        nll["rate_loss"].backward()
        opt.step()
    entropy_context.eval()
    return (time.perf_counter() - t0) * 1000.0


def _summarize_codec_run(
    name: str,
    snap: Any,
    geo_bytes_len: int,
    enc_bundle: Dict[str, Any],
    dec_bundle: Dict[str, Any],
) -> Dict[str, Any]:
    num_pts = int(snap.quantized_xyz.shape[0])
    f_stats = enc_bundle["feature_stats"]
    s_stats = enc_bundle["scaling_stats"]
    nll_sum = enc_bundle["nll_summary"]

    feat_sym_match = bool(torch.equal(enc_bundle["feature_symbols"], dec_bundle["feature_symbols"]))
    scal_sym_match = bool(torch.equal(enc_bundle["scaling_symbols"], dec_bundle["scaling_symbols"]))
    if not (feat_sym_match and scal_sym_match):
        raise RuntimeError(f"Scenario {name}: decoded integer symbols do not match encoder symbols.")

    cdf_match_f = (f_stats.int_cdf_hashes == dec_bundle["feature_decode_stats"].int_cdf_hashes)
    cdf_match_s = (s_stats.int_cdf_hashes == dec_bundle["scaling_decode_stats"].int_cdf_hashes)
    if not (cdf_match_f and cdf_match_s):
        raise RuntimeError(f"Scenario {name}: encoder and decoder int16 CDF hashes differ.")

    feat_max_diff = float(
        (enc_bundle["quantized_feature"] - dec_bundle["quantized_feature"]).abs().max().item()
    )
    log_s_max_diff = float(
        (enc_bundle["quantized_log_scaling"] - dec_bundle["quantized_log_scaling"])
        .abs()
        .max()
        .item()
    )
    eff_s_max_diff = float(
        (
            enc_bundle["effective_scaling_controller"]
            - dec_bundle["effective_scaling_controller"]
        )
        .abs()
        .max()
        .item()
    )

    f_total_bits = int(f_stats.total_bytes) * 8
    s_total_bits = int(s_stats.total_bytes) * 8
    attr_total_bytes = int(f_stats.total_bytes) + int(s_stats.total_bytes)
    attr_total_bits = attr_total_bytes * 8

    f_est_bits = float(nll_sum["feature_nll_estimated_bits"])
    s_est_bits = float(nll_sum["scaling_nll_estimated_bits"])
    tot_est_bits = float(nll_sum["total_nll_estimated_bits"])

    return {
        "scenario": name,
        "num_splats": num_pts,
        "mlp_dtype": enc_bundle["codec_meta"]["mlp_dtype"],
        "verification": {
            "feature_symbols_exact_match": feat_sym_match,
            "scaling_symbols_exact_match": scal_sym_match,
            "feature_int_cdf_exact_match": cdf_match_f,
            "scaling_int_cdf_exact_match": cdf_match_s,
            "quantized_feature_max_abs_diff": feat_max_diff,
            "quantized_log_scaling_max_abs_diff": log_s_max_diff,
            "effective_scaling_max_abs_diff": eff_s_max_diff,
        },
        "bitrate_accounting": {
            "feature_nll_estimated_bits": f_est_bits,
            "scaling_nll_estimated_bits": s_est_bits,
            "total_nll_estimated_bits": tot_est_bits,
            "nll_bits_per_splat": float(nll_sum["rate_loss_bits_per_splat"]),
            "feature_payload_bytes": int(f_stats.raw_payload_bytes),
            "scaling_payload_bytes": int(s_stats.raw_payload_bytes),
            "feature_header_and_chunk_bytes": int(f_stats.metadata_and_header_bytes),
            "scaling_header_and_chunk_bytes": int(s_stats.metadata_and_header_bytes),
            "feature_smolac_bytes": int(f_stats.total_bytes),
            "scaling_smolac_bytes": int(s_stats.total_bytes),
            "actual_attr_stream_bytes": attr_total_bytes,
            "actual_attr_payload_bits": attr_total_bits,
            "actual_feature_bits": f_total_bits,
            "actual_scaling_bits": s_total_bits,
            "actual_attr_bits_per_splat": float(attr_total_bits) / float(num_pts),
            "feature_overhead_bits": int(f_total_bits) - f_est_bits,
            "scaling_overhead_bits": int(s_total_bits) - s_est_bits,
            "actual_to_estimated_ratio": float(attr_total_bits) / tot_est_bits if tot_est_bits > 0 else None,
            "hash_smolhash_bytes": len(enc_bundle["hash_bytes"]),
            "mlp_h_bytes": len(enc_bundle["mlp_h_bytes"]),
            "codec_meta_bytes": len(enc_bundle["meta_bytes"]),
            "geometry_smolgeo_bytes": int(geo_bytes_len),
            "total_serialized_bytes_incl_geom_hash_mlp_meta": (
                attr_total_bytes
                + len(enc_bundle["hash_bytes"])
                + len(enc_bundle["mlp_h_bytes"])
                + len(enc_bundle["meta_bytes"])
                + int(geo_bytes_len)
            ),
        },
        "blocks_and_symbols": {
            "feature_num_blocks": int(f_stats.num_blocks),
            "feature_num_cuda_chunks": int(f_stats.num_cuda_chunks),
            "feature_k_min": f_stats.k_min_global,
            "feature_k_max": f_stats.k_max_global,
            "feature_max_span": int(f_stats.max_block_span),
            "scaling_num_blocks": int(s_stats.num_blocks),
            "scaling_num_cuda_chunks": int(s_stats.num_cuda_chunks),
            "scaling_k_min": s_stats.k_min_global,
            "scaling_k_max": s_stats.k_max_global,
            "scaling_max_span": int(s_stats.max_block_span),
        },
        "timing_ms": {
            "total_encode_ms": float(enc_bundle["total_encode_time_ms"]),
            "feature_arithmetic_encode_ms": float(f_stats.encode_time_ms),
            "scaling_arithmetic_encode_ms": float(s_stats.encode_time_ms),
            "total_decode_ms": float(dec_bundle["total_decode_time_ms"]),
            "feature_arithmetic_decode_ms": float(dec_bundle["feature_decode_stats"].decode_time_ms),
            "scaling_arithmetic_decode_ms": float(dec_bundle["scaling_decode_stats"].decode_time_ms),
        },
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Step 6.6 verification.")
    if not os.path.exists(CKPT_20K_PATH):
        raise FileNotFoundError(f"20k checkpoint not found: {CKPT_20K_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(2026)

    stage_ckpt = torch.load(CKPT_20K_PATH, map_location="cpu")
    model_state = stage_ckpt["model_state"]

    full_model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
    restored_iter = full_model.restore(model_state)

    # Subset (N = 16,384) with real 20k attributes and attribute_decoder weights
    sub_model = _extract_subset_model(full_model, subset_n=16_384)
    snap_sub = build_geometry_compression_snapshot(sub_model, depth=16, policy="first")
    geo_sub = encode_geometry_snapshot(snap_sub)
    sub_model.attach_entropy_context(init_hash_bound=False, register_in_optimizer=False)
    sub_model.entropy_context.init_hash_bound_from_xyz(snap_sub.quantized_xyz)

    # Scenario A: Untrained Hash + MLP_h on N=16,384 (U = snap_sub unique splats)
    enc_a = encode_model_attributes_bundle(
        canonical_xyz=snap_sub.quantized_xyz,
        canonical_feature=snap_sub.abstract_feature,
        canonical_log_scaling=snap_sub.scaling_controller_raw,
        entropy_context=sub_model.entropy_context,
        order_mode="morton_ascending",
        mlp_dtype="float32",
        context_batch_size=DEFAULT_CONTEXT_BATCH_SIZE,
        cuda_chunk_size=DEFAULT_CUDA_CHUNK_SIZE,
        return_int_cdf_hashes=True,
    )
    dec_a = decode_model_attributes_bundle(
        canonical_xyz=snap_sub.quantized_xyz,
        hash_bytes=enc_a["hash_bytes"],
        mlp_h_bytes=enc_a["mlp_h_bytes"],
        feature_bytes=enc_a["feature_bytes"],
        scaling_bytes=enc_a["scaling_bytes"],
        codec_meta=enc_a["meta_bytes"],
        device="cuda",
        return_int_cdf_hashes=True,
    )
    summary_a = _summarize_codec_run("A_subset_untrained_fp32", snap_sub, len(geo_sub.bitstream), enc_a, dec_a)

    # Fit Hash + MLP_h for 80 steps on snap_sub (keeping 20k attributes frozen)
    fit_ms = _fit_entropy_context(
        snap_sub.quantized_xyz,
        snap_sub.abstract_feature,
        snap_sub.scaling_controller_raw,
        sub_model.entropy_context,
        steps=80,
    )

    # Scenario B: Fitted Hash + MLP_h (FP32) + Downstream Attribute Decoder + Independent Subprocess
    enc_b = encode_model_attributes_bundle(
        canonical_xyz=snap_sub.quantized_xyz,
        canonical_feature=snap_sub.abstract_feature,
        canonical_log_scaling=snap_sub.scaling_controller_raw,
        entropy_context=sub_model.entropy_context,
        order_mode="morton_ascending",
        mlp_dtype="float32",
        context_batch_size=DEFAULT_CONTEXT_BATCH_SIZE,
        cuda_chunk_size=DEFAULT_CUDA_CHUNK_SIZE,
        return_int_cdf_hashes=True,
    )
    dec_b = decode_model_attributes_bundle(
        canonical_xyz=snap_sub.quantized_xyz,
        hash_bytes=enc_b["hash_bytes"],
        mlp_h_bytes=enc_b["mlp_h_bytes"],
        feature_bytes=enc_b["feature_bytes"],
        scaling_bytes=enc_b["scaling_bytes"],
        codec_meta=enc_b["meta_bytes"],
        device="cuda",
        return_int_cdf_hashes=True,
    )
    summary_b = _summarize_codec_run("B_subset_fitted80_fp32", snap_sub, len(geo_sub.bitstream), enc_b, dec_b)
    summary_b["fit_80_steps_ms"] = float(fit_ms)

    # Downstream SmolAttributeDecoder parity check
    with torch.no_grad():
        cam_center = torch.tensor([0.0, 0.0, 5.0], dtype=torch.float32, device="cuda")
        dec_attr_enc = sub_model.attribute_decoder.decode_attributes(
            xyz=snap_sub.quantized_xyz,
            abstract_feature=enc_b["quantized_feature"],
            scaling_controller=enc_b["effective_scaling_controller"],
            camera_center=cam_center,
            pos_encoding_mode="octree_code",
            octree_code=snap_sub.octree_code.cuda(),
            scaling_controller_is_log=False,
        )
        dec_attr_dec = sub_model.attribute_decoder.decode_attributes(
            xyz=dec_b["xyz"],
            abstract_feature=dec_b["quantized_feature"],
            scaling_controller=dec_b["effective_scaling_controller"],
            camera_center=cam_center,
            pos_encoding_mode="octree_code",
            octree_code=snap_sub.octree_code.cuda(),
            scaling_controller_is_log=False,
        )
    summary_b["downstream_attribute_decoder_diff"] = {
        k: float((dec_attr_enc[k] - dec_attr_dec[k]).abs().max().item())
        for k in ("color", "opacity", "rotation", "scaling")
    }

    # Independent fresh Python subprocess cold decode (reads ONLY serialized files)
    with tempfile.TemporaryDirectory() as tmpdir:
        save_attribute_bundle_dir(tmpdir, enc_b, geometry_bytes=geo_sub.bitstream)
        out_pt = os.path.join(tmpdir, "subproc_decoded.pt")
        t_sub0 = time.perf_counter()
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "utils.smol_attribute_codec",
                "--bundle-dir",
                tmpdir,
                "--out-pt",
                out_pt,
                "--device",
                "cuda",
                "--return-int-cdf-hashes",
            ],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        subproc_wall_ms = (time.perf_counter() - t_sub0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"Independent subprocess decode failed:\n{proc.stderr}")
        sub_out = torch.load(out_pt, map_location="cpu")
        summary_b["independent_subprocess_decode"] = {
            "returncode": int(proc.returncode),
            "wall_clock_ms": float(subproc_wall_ms),
            "reported_stdout": json.loads(proc.stdout.strip().splitlines()[-1]),
            "feature_symbols_exact_match": bool(
                torch.equal(sub_out["feature_symbols"], enc_b["feature_symbols"].cpu())
            ),
            "scaling_symbols_exact_match": bool(
                torch.equal(sub_out["scaling_symbols"], enc_b["scaling_symbols"].cpu())
            ),
            "feature_int_cdf_exact_match": (
                sub_out["feature_decode_stats"]["int_cdf_hashes"]
                == enc_b["feature_stats"].int_cdf_hashes
            ),
            "scaling_int_cdf_exact_match": (
                sub_out["scaling_decode_stats"]["int_cdf_hashes"]
                == enc_b["scaling_stats"].int_cdf_hashes
            ),
            "quantized_feature_max_abs_diff": float(
                (sub_out["quantized_feature"] - enc_b["quantized_feature"].cpu()).abs().max().item()
            ),
            "effective_scaling_max_abs_diff": float(
                (
                    sub_out["effective_scaling_controller"]
                    - enc_b["effective_scaling_controller"].cpu()
                )
                .abs()
                .max()
                .item()
            ),
        }

    # Scenario C: Scenario B with mlp_dtype="float16" (serialize-then-encode)
    enc_c = encode_model_attributes_bundle(
        canonical_xyz=snap_sub.quantized_xyz,
        canonical_feature=snap_sub.abstract_feature,
        canonical_log_scaling=snap_sub.scaling_controller_raw,
        entropy_context=sub_model.entropy_context,
        order_mode="morton_ascending",
        mlp_dtype="float16",
        context_batch_size=DEFAULT_CONTEXT_BATCH_SIZE,
        cuda_chunk_size=DEFAULT_CUDA_CHUNK_SIZE,
        return_int_cdf_hashes=True,
    )
    dec_c = decode_model_attributes_bundle(
        canonical_xyz=snap_sub.quantized_xyz,
        hash_bytes=enc_c["hash_bytes"],
        mlp_h_bytes=enc_c["mlp_h_bytes"],
        feature_bytes=enc_c["feature_bytes"],
        scaling_bytes=enc_c["scaling_bytes"],
        codec_meta=enc_c["meta_bytes"],
        device="cuda",
        return_int_cdf_hashes=True,
    )
    summary_c = _summarize_codec_run("C_subset_fitted80_fp16", snap_sub, len(geo_sub.bitstream), enc_c, dec_c)

    # Scenario D: Full N=563,413 20k checkpoint Morton-canonicalized snapshot
    torch.cuda.reset_peak_memory_stats()
    snap_full = build_geometry_compression_snapshot(full_model, depth=16, policy="first")
    geo_full = encode_geometry_snapshot(snap_full)
    full_model.attach_entropy_context(init_hash_bound=False, register_in_optimizer=False)
    full_model.entropy_context.init_hash_bound_from_xyz(snap_full.quantized_xyz)
    # Use the 80-step fitted MLP_h & Hash only? No, keep Scenario D on untrained Hash+MLP_h for raw 20k snapshot benchmark
    enc_d = encode_model_attributes_bundle(
        canonical_xyz=snap_full.quantized_xyz,
        canonical_feature=snap_full.abstract_feature,
        canonical_log_scaling=snap_full.scaling_controller_raw,
        entropy_context=full_model.entropy_context,
        order_mode="morton_ascending",
        mlp_dtype="float32",
        context_batch_size=DEFAULT_CONTEXT_BATCH_SIZE,
        cuda_chunk_size=DEFAULT_CUDA_CHUNK_SIZE,
        return_int_cdf_hashes=True,
    )
    dec_d = decode_model_attributes_bundle(
        canonical_xyz=snap_full.quantized_xyz,
        hash_bytes=enc_d["hash_bytes"],
        mlp_h_bytes=enc_d["mlp_h_bytes"],
        feature_bytes=enc_d["feature_bytes"],
        scaling_bytes=enc_d["scaling_bytes"],
        codec_meta=enc_d["meta_bytes"],
        device="cuda",
        return_int_cdf_hashes=True,
    )
    summary_d = _summarize_codec_run("D_full_20k_morton_fp32", snap_full, len(geo_full.bitstream), enc_d, dec_d)
    summary_d["cuda_peak_allocated_mb"] = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))

    summary = {
        "checkpoint_path": CKPT_20K_PATH,
        "restored_iteration": int(restored_iter),
        "full_num_gaussians": int(full_model.num_gaussians),
        "full_morton_unique_splats": int(snap_full.quantized_xyz.shape[0]),
        "subset_original_n": 16_384,
        "subset_morton_unique_splats": int(snap_sub.quantized_xyz.shape[0]),
        "scenarios": {
            "A": summary_a,
            "B": summary_b,
            "C": summary_c,
            "D": summary_d,
        },
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
