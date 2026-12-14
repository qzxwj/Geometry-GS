"""Real-scene performance and storage diagnostics for Smol-GS Binary Hash Grid (Step 6.3).

Loads the verified 20k checkpoint (tandt/truck, N=563,413 Gaussians) and measures:
  - Exact parameter counts and storage sizes (latent float32 vs theoretical 1-bit
    vs packed SMOLBH01 disk file vs optional Bernoulli entropy estimate).
  - Real hash_feature shape, range, and non-binary ratio.
  - Forward time, Backward time, and GPU peak memory for detach_coords=True
    (Step 6.2 default) and detach_coords=False (diagnostic comparison).
  - Chunked query (chunk_size=65536, 131072) equivalence and memory comparison.
  - Standalone load_binary_hash_file roundtrip exactness.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.smol_hash_grid import (
    SmolBinaryHashGrid,
    SmolHashGridConfig,
    compute_hash_bound,
    load_binary_hash_file,
    save_binary_hash_file,
)


CKPT_PATH = os.path.join(
    ROOT_DIR,
    "outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth",
)
OUT_DIR = os.path.join(ROOT_DIR, "outputs/step6_3_verify")
HASH_OUT_PATH = os.path.join(OUT_DIR, "truck_step20k.smolhash")
SUMMARY_PATH = os.path.join(OUT_DIR, "step6_3_summary.json")


def _benchmark_forward_backward(
    grid: SmolBinaryHashGrid,
    xyz_base: torch.Tensor,
    detach_coords: bool,
    chunk_size: int | None,
    warmup_iters: int = 3,
    measure_iters: int = 10,
) -> Dict[str, Any]:
    device = xyz_base.device

    def _run_once() -> tuple[float, float]:
        grid.zero_grad(set_to_none=True)
        xyz_in = xyz_base.detach().clone().requires_grad_(not detach_coords)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = grid(xyz_in, detach_coords=detach_coords, chunk_size=chunk_size)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        loss = (out ** 2).sum() * 1e-4
        loss.backward()
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    for _ in range(warmup_iters):
        _run_once()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)

    fwd_times = []
    bwd_times = []
    for _ in range(measure_iters):
        f_ms, b_ms = _run_once()
        fwd_times.append(f_ms)
        bwd_times.append(b_ms)

    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return {
        "detach_coords": bool(detach_coords),
        "chunk_size": chunk_size,
        "forward_ms_mean": float(sum(fwd_times) / len(fwd_times)),
        "forward_ms_min": float(min(fwd_times)),
        "backward_ms_mean": float(sum(bwd_times) / len(bwd_times)),
        "backward_ms_min": float(min(bwd_times)),
        "total_ms_mean": float((sum(fwd_times) + sum(bwd_times)) / len(fwd_times)),
        "base_allocated_mb": float(base_mem_mb),
        "peak_allocated_mb": float(peak_mem_mb),
        "peak_delta_mb": float(peak_mem_mb - base_mem_mb),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Step 6.3 performance diagnostics.")
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"20k checkpoint not found: {CKPT_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    xyz_cpu = ckpt["model_state"]["params"]["xyz"].float().contiguous()
    xyz = xyz_cpu.to(device=device)
    num_pts = int(xyz.shape[0])

    cfg = SmolHashGridConfig()
    hash_bound = compute_hash_bound(xyz, padding_ratio=0.1, degenerate_eps=1e-12, freeze=True)

    torch.manual_seed(0)
    grid = SmolBinaryHashGrid(config=cfg, hash_bound=hash_bound, device=device)
    with torch.no_grad():
        # Give balanced +/- latent init for realistic non-trivial binary pattern
        for _, enc in grid._subtables():
            enc.params.data.uniform_(-0.5, 0.5)

    # Full forward check and feature stats
    with torch.no_grad():
        hash_feat, norm_stats = grid(xyz, detach_coords=True, return_stats=True)
        non_binary_ratio = float(((hash_feat != -1.0) & (hash_feat != 1.0)).float().mean().item())
        feat_stats = {
            "shape": list(hash_feat.shape),
            "dtype": str(hash_feat.dtype),
            "min": float(hash_feat.min().item()),
            "max": float(hash_feat.max().item()),
            "mean": float(hash_feat.mean().item()),
            "std": float(hash_feat.std().item()),
            "non_binary_ratio": non_binary_ratio,
        }

    # Export compact 1-bit SMOLBH01 file and verify cold-start load
    file_summary = save_binary_hash_file(HASH_OUT_PATH, grid, include_bound=True, bitorder="little")
    disk_bytes = os.path.getsize(HASH_OUT_PATH)
    loaded_grid, loaded_meta = load_binary_hash_file(HASH_OUT_PATH, device=device)
    with torch.no_grad():
        loaded_feat = loaded_grid(xyz, detach_coords=True)
        reload_max_diff = float((loaded_feat - hash_feat).abs().max().item())
        chunk64_feat = grid(xyz, detach_coords=True, chunk_size=65536)
        chunk64_max_diff = float((chunk64_feat - hash_feat).abs().max().item())
        chunk131_feat = grid(xyz, detach_coords=True, chunk_size=131072)
        chunk131_max_diff = float((chunk131_feat - hash_feat).abs().max().item())

    entropy_info = grid.measure_binary_hash_entropy()

    # Performance benchmarks
    perf_full_detach = _benchmark_forward_backward(grid, xyz, detach_coords=True, chunk_size=None)
    perf_full_nodetach = _benchmark_forward_backward(grid, xyz, detach_coords=False, chunk_size=None)
    perf_chunk_65536 = _benchmark_forward_backward(grid, xyz, detach_coords=True, chunk_size=65536)
    perf_chunk_131072 = _benchmark_forward_backward(grid, xyz, detach_coords=True, chunk_size=131072)

    summary = {
        "checkpoint_path": CKPT_PATH,
        "global_step": int(ckpt.get("global_step", -1)),
        "num_gaussians": num_pts,
        "config": cfg.to_dict(),
        "hash_bound": hash_bound.to_dict(),
        "norm_stats": norm_stats,
        "parameter_summary": grid.parameter_summary(),
        "storage_breakdown": {
            "latent_float32_bytes": int(grid.total_params * 4),
            "latent_float32_mb": float(grid.total_params * 4) / (1024.0 * 1024.0),
            "theoretical_1bit_bytes": float(grid.total_params) / 8.0,
            "theoretical_1bit_mb": float(grid.total_params) / 8.0 / (1024.0 * 1024.0),
            "packed_file_bytes": int(disk_bytes),
            "packed_file_mb": float(disk_bytes) / (1024.0 * 1024.0),
            "packed_header_bytes": int(loaded_meta["header_bytes"]),
            "packed_payload_bytes": int(loaded_meta["num_packed_bytes"]),
            "padding_bits": int(loaded_meta["padding_bits"]),
            "optional_bernoulli_entropy_reference": entropy_info,
        },
        "feature_stats": feat_stats,
        "consistency_checks": {
            "reload_max_abs_diff": reload_max_diff,
            "chunk_65536_max_abs_diff": chunk64_max_diff,
            "chunk_131072_max_abs_diff": chunk131_max_diff,
        },
        "benchmarks": {
            "full_detach_true": perf_full_detach,
            "full_detach_false_diagnostic": perf_full_nodetach,
            "chunk_65536_detach_true": perf_chunk_65536,
            "chunk_131072_detach_true": perf_chunk_131072,
        },
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
