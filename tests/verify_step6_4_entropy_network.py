"""Real-scene diagnostics for Smol-GS MLP_h Entropy Parameter Network (Step 6.4).

Loads the verified 20k checkpoint (tandt/truck, N=563,413), migrates it into
SmolGaussianModel, attaches SmolEntropyContextModel (Hash Grid + MLP_h), verifies
10-group optimizer state & local LR clocks, records distributions of all 7 tensors,
and measures forward/backward speed, memory, chunk parity, and checkpoint roundtrip.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from typing import Any, Dict

import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scene.smol_gaussian_model import SmolGaussianModel


CKPT_20K_PATH = os.path.join(
    ROOT_DIR,
    "outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth",
)
OUT_DIR = os.path.join(ROOT_DIR, "outputs/step6_4_verify")
SUMMARY_PATH = os.path.join(OUT_DIR, "step6_4_summary.json")


def _tensor_dist(t: torch.Tensor) -> Dict[str, Any]:
    flat_np = t.detach().float().reshape(-1).cpu().numpy()
    qv = np.quantile(flat_np, [0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0]).tolist()
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "min": float(qv[0]),
        "p01": float(qv[1]),
        "p25": float(qv[2]),
        "median": float(qv[3]),
        "p75": float(qv[4]),
        "p99": float(qv[5]),
        "max": float(qv[6]),
        "mean": float(np.mean(flat_np)),
        "std": float(np.std(flat_np)),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Step 6.4 diagnostics.")
    if not os.path.exists(CKPT_20K_PATH):
        raise FileNotFoundError(f"20k checkpoint not found: {CKPT_20K_PATH}")

    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")

    stage_ckpt = torch.load(CKPT_20K_PATH, map_location="cpu")
    model_state = stage_ckpt["model_state"]

    model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
    restored_iter = model.restore(model_state)
    model.attach_entropy_context(init_hash_bound=True, register_in_optimizer=True)

    # Check optimizer audit and local LR clock at step=20000
    lrs_at_20k = model.update_learning_rate(20_000)
    opt_audit = model.audit_optimizer_state()

    # Forward & distribution summary at N=563,413 (note: network is un-trained / freshly initialized)
    with torch.no_grad():
        ep = model.predict_entropy_parameters(
            mode="eval",
            return_hash_feature=True,
            return_stats=True,
        )
        ep_chunk = model.predict_entropy_parameters(mode="eval", chunk_size=65536)

    chunk_diffs = {
        k: float((getattr(ep_chunk, k) - getattr(ep, k)).abs().max().item())
        for k in (
            "feature_mean",
            "feature_std",
            "scaling_mean",
            "scaling_std",
            "feature_step",
            "scaling_step",
        )
    }

    distributions = {
        "hash_feature": _tensor_dist(ep.hash_feature),
        "feature_mean": _tensor_dist(ep.feature_mean),
        "feature_std": _tensor_dist(ep.feature_std),
        "feature_step": _tensor_dist(ep.feature_step),
        "scaling_mean": _tensor_dist(ep.scaling_mean),
        "scaling_std": _tensor_dist(ep.scaling_std),
        "scaling_step": _tensor_dist(ep.scaling_step),
    }

    # Joint forward/backward timing & memory benchmark
    for _ in range(3):
        model.optimizer.zero_grad(set_to_none=True)
        ep_w = model.predict_entropy_parameters(mode="train")
        l_w = (
            (ep_w.feature_mean ** 2).mean()
            + ep_w.feature_std.mean()
            + (ep_w.scaling_mean ** 2).mean()
            + ep_w.scaling_std.mean()
            + ep_w.feature_step.mean()
            + ep_w.scaling_step.mean()
        )
        l_w.backward()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)

    fwd_times = []
    bwd_times = []
    for _ in range(10):
        model.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        ep_t = model.predict_entropy_parameters(mode="train")
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        loss_t = (
            (ep_t.feature_mean ** 2).mean()
            + ep_t.feature_std.mean()
            + (ep_t.scaling_mean ** 2).mean()
            + ep_t.scaling_std.mean()
            + ep_t.feature_step.mean()
            + ep_t.scaling_step.mean()
        )
        loss_t.backward()
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        fwd_times.append((t1 - t0) * 1000.0)
        bwd_times.append((t2 - t1) * 1000.0)

    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    # Checkpoint save & cold-restore parity
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_ckpt = os.path.join(tmpdir, "step6_4_test_ckpt.pth")
        model.save_checkpoint(tmp_ckpt, iteration=20_000)
        restored_model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
        restored_iter2 = restored_model.load_checkpoint(tmp_ckpt)
        with torch.no_grad():
            ep_restored = restored_model.predict_entropy_parameters(mode="eval")
        ckpt_roundtrip_diffs = {
            k: float((getattr(ep_restored, k) - getattr(ep, k)).abs().max().item())
            for k in (
                "feature_mean",
                "feature_std",
                "scaling_mean",
                "scaling_std",
                "feature_step",
                "scaling_step",
            )
        }

    summary = {
        "checkpoint_20k_path": CKPT_20K_PATH,
        "restored_iteration": int(restored_iter),
        "num_gaussians": int(model.num_gaussians),
        "parameter_summary": model.entropy_context.parameter_summary(),
        "optimizer_audit": opt_audit,
        "learning_rates_at_20k": lrs_at_20k,
        "norm_stats": ep.norm_stats,
        "distributions": distributions,
        "chunk_65536_max_abs_diff": chunk_diffs,
        "checkpoint_roundtrip_iter": int(restored_iter2),
        "checkpoint_roundtrip_max_abs_diff": ckpt_roundtrip_diffs,
        "benchmark": {
            "forward_ms_mean": float(sum(fwd_times) / len(fwd_times)),
            "forward_ms_min": float(min(fwd_times)),
            "backward_ms_mean": float(sum(bwd_times) / len(bwd_times)),
            "backward_ms_min": float(min(bwd_times)),
            "total_ms_mean": float((sum(fwd_times) + sum(bwd_times)) / len(fwd_times)),
            "base_allocated_mb": float(base_mem_mb),
            "peak_allocated_mb": float(peak_mem_mb),
            "peak_delta_mb": float(peak_mem_mb - base_mem_mb),
        },
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
