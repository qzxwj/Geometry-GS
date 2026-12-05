import hashlib
import json
import os
import subprocess
import sys
import time
import tracemalloc
from argparse import ArgumentParser
from pathlib import Path

import lpips
import torch
import torchvision

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_geometry_snapshot, render_smol, render_smol_explicit
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.smol_gaussian_model import SmolGaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
from utils.smol_octree_codec import (
    decode_geometry_bytes,
    decode_geometry_file,
    encode_geometry_snapshot,
    save_geometry_file,
    verify_roundtrip_consistency,
)


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _eval_views(render_fn, eval_cams, lpips_fn):
    psnrs, ssims, lpipss = [], [], []
    renders = []
    with torch.no_grad():
        for cam in eval_cams:
            out = render_fn(cam)
            img = out["render"].clamp(0.0, 1.0)
            renders.append(img.detach().clone())
            gt = cam.original_image.cuda().clamp(0.0, 1.0)
            psnrs.append(float(psnr(img.unsqueeze(0), gt.unsqueeze(0)).mean().item()))
            ssims.append(float(ssim(img, gt).mean().item()))
            lpipss.append(float(lpips_fn(img.unsqueeze(0), gt.unsqueeze(0), normalize=False).mean().item()))
    return {
        "psnr": sum(psnrs) / len(psnrs),
        "ssim": sum(ssims) / len(ssims),
        "lpips": sum(lpipss) / len(lpipss),
    }, renders


def main() -> None:
    scene_path = "/home/lsh/Data/xwj/data/tandt/truck"
    out_dir = Path(REPO_ROOT) / "outputs" / "step4_6_verify"
    out_dir.mkdir(parents=True, exist_ok=True)

    parser = ArgumentParser()
    mp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parsed = parser.parse_args(["-s", scene_path, "--eval", "--resolution", "2"])
    model_args = mp.extract(parsed)
    opt_args = op.extract(parsed)
    pipe_args = pp.extract(parsed)

    scene_info = sceneLoadTypeCallbacks["Colmap"](
        model_args.source_path, model_args.images, model_args.eval, model_args.lod
    )
    train_cams = cameraList_from_camInfos(scene_info.train_cameras, 1.0, model_args)
    eval_cams = train_cams[:5]
    bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    lpips_fn = lpips.LPIPS(net="vgg").to("cuda")

    torch.manual_seed(0)
    gen = torch.Generator(device="cuda").manual_seed(1234)
    model = SmolGaussianModel(positional_encoding="octree", octree_depth=16, device="cuda")
    model.create_from_pcd(
        scene_info.point_cloud,
        scene_info.nerf_normalization["radius"],
        generator=gen,
    )
    model.training_setup(opt_args)

    for step in range(1, 11):
        model.update_learning_rate(step)
        cam = eval_cams[(step - 1) % len(eval_cams)]
        pkg = render_smol(cam, model, pipe_args, bg_color, use_prefilter=False)
        gt = cam.original_image.cuda()
        loss = (1.0 - opt_args.lambda_dssim) * l1_loss(pkg["render"], gt) + opt_args.lambda_dssim * (
            1.0 - ssim(pkg["render"], gt)
        )
        loss.backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

    xyz_before = model._xyz.detach().clone()
    feat_before = model._feature.detach().clone()
    scale_before = model._scaling_controller.detach().clone()

    depth_benchmarks = {}
    snapshot_r16 = None
    encoded_r16 = None
    decoded_r16 = None

    for depth in (14, 15, 16, 17, 18):
        snap = model.create_geometry_snapshot(depth=depth, policy="first")

        # Measure encode timing & memory
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tracemalloc.start()
        t0 = time.perf_counter()
        encoded = encode_geometry_snapshot(snap)
        torch.cuda.synchronize()
        encode_ms = (time.perf_counter() - t0) * 1000.0
        _, enc_peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        enc_peak_gpu_bytes = int(torch.cuda.max_memory_allocated())

        # Measure decode timing & memory
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tracemalloc.start()
        t1 = time.perf_counter()
        decoded = decode_geometry_bytes(encoded.bitstream, device="cuda")
        torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t1) * 1000.0
        _, dec_peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        dec_peak_gpu_bytes = int(torch.cuda.max_memory_allocated())

        consistency = verify_roundtrip_consistency(snap, decoded)
        if not consistency["all_passed"]:
            raise RuntimeError(f"Round-trip consistency failed for depth={depth}: {consistency}")

        entry = encoded.stats.to_dict()
        entry.update(
            {
                "num_original_gaussians": int(snap.metadata["num_original"]),
                "duplicate_removed": int(snap.metadata["num_removed"]),
                "bfs_sha256": hashlib.sha256(encoded.octree.bfs_bytes).hexdigest(),
                "level_node_counts": list(encoded.octree.level_node_counts),
                "huffman_num_symbols": int(encoded.huffman.codebook.num_symbols),
                "huffman_max_code_len": int(encoded.huffman.codebook.max_code_len),
                "huffman_num_valid_bits": int(encoded.huffman.num_valid_bits),
                "encode_ms": encode_ms,
                "decode_ms": decode_ms,
                "encode_peak_python_ram_mb": enc_peak_ram / (1024.0 * 1024.0),
                "decode_peak_python_ram_mb": dec_peak_ram / (1024.0 * 1024.0),
                "encode_peak_gpu_mb": enc_peak_gpu_bytes / (1024.0 * 1024.0),
                "decode_peak_gpu_mb": dec_peak_gpu_bytes / (1024.0 * 1024.0),
                "consistency": consistency,
            }
        )
        depth_benchmarks[str(depth)] = entry

        if depth == 16:
            snapshot_r16 = snap
            encoded_r16 = encoded
            decoded_r16 = decoded

    # Verify model parameters remained completely immutable across all depth snapshots/codecs
    assert torch.equal(model._xyz.detach(), xyz_before)
    assert torch.equal(model._feature.detach(), feat_before)
    assert torch.equal(model._scaling_controller.detach(), scale_before)

    # Save R=16 file to disk and run true independent subprocess decode test
    r16_path = out_dir / "truck_R16.smolgeo"
    save_geometry_file(r16_path, encoded_r16)
    disk_file_bytes = int(os.path.getsize(r16_path))
    assert disk_file_bytes == encoded_r16.stats.total_compressed_bytes

    sub_script = """
import hashlib, json, sys
from utils.smol_octree_codec import decode_geometry_file
res = decode_geometry_file(sys.argv[1], device="cpu")
def sha_t(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
out = {
    "depth": res.depth,
    "num_splats": res.num_splats,
    "level_node_counts": list(res.level_node_counts),
    "bfs_sha256": hashlib.sha256(res.bfs_bytes).hexdigest(),
    "morton_sha256": sha_t(res.morton_codes),
    "voxel_sha256": sha_t(res.voxel_indices),
    "qxyz_sha256": sha_t(res.quantized_xyz),
    "octree_code_sha256": sha_t(res.octree_code),
    "aabb_min": res.aabb.xyz_min.tolist(),
    "aabb_max": res.aabb.xyz_max.tolist(),
}
print(json.dumps(out))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", sub_script, str(r16_path)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    sub_out = json.loads(proc.stdout.strip())

    # Compare subprocess independent decoded outputs against original R=16 snapshot & in-process decode
    assert sub_out["depth"] == 16
    assert sub_out["num_splats"] == snapshot_r16.metadata["num_unique"]
    assert sub_out["bfs_sha256"] == hashlib.sha256(encoded_r16.octree.bfs_bytes).hexdigest()
    assert sub_out["morton_sha256"] == _tensor_sha256(snapshot_r16.morton_codes)
    assert sub_out["voxel_sha256"] == _tensor_sha256(snapshot_r16.voxel_indices)
    assert sub_out["qxyz_sha256"] == _tensor_sha256(decoded_r16.quantized_xyz)
    assert sub_out["octree_code_sha256"] == _tensor_sha256(snapshot_r16.octree_code)

    # Verify rendering equivalence between snapshot and independently decoded R=16 file
    decoded_from_disk = decode_geometry_file(r16_path, device="cuda")
    snap_metrics, snap_renders = _eval_views(
        lambda c: render_geometry_snapshot(
            c, snapshot_r16, model.attribute_decoder, pipe_args, bg_color, positional_encoding="octree"
        ),
        eval_cams,
        lpips_fn,
    )
    dec_metrics, dec_renders = _eval_views(
        lambda c: render_smol_explicit(
            c,
            decoded_from_disk.quantized_xyz,
            snapshot_r16.abstract_feature,
            snapshot_r16.scaling_controller,
            model.attribute_decoder,
            pipe_args,
            bg_color,
            positional_encoding="octree",
            octree_code=decoded_from_disk.octree_code,
        ),
        eval_cams,
        lpips_fn,
    )
    render_max_diffs = [
        float((a - b).abs().max().item()) for a, b in zip(snap_renders, dec_renders)
    ]
    assert max(render_max_diffs) == 0.0, f"Snapshot vs decoded render mismatch: {render_max_diffs}"
    torchvision.utils.save_image(dec_renders[0], str(out_dir / "truck_r16_decoded_view0.png"))

    summary = {
        "scene": scene_path,
        "train_steps": 10,
        "r16_file_path": str(r16_path),
        "r16_disk_file_bytes": disk_file_bytes,
        "independent_subprocess_decode": sub_out,
        "snapshot_render_metrics": snap_metrics,
        "decoded_render_metrics": dec_metrics,
        "render_max_diff_across_eval_views": max(render_max_diffs),
        "depth_benchmarks": depth_benchmarks,
    }
    summary_path = out_dir / "step4_6_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Step 4.6 Real Scene Verification (tandt/truck, res=2) ===")
    print(f"Disk file: {r16_path} ({disk_file_bytes} bytes)")
    print(f"Independent subprocess SHA-256 verification: PASSED")
    print(
        f"Snapshot vs Decoded Render: max_diff={max(render_max_diffs):.6e}, "
        f"PSNR={dec_metrics['psnr']:.4f}, SSIM={dec_metrics['ssim']:.4f}, LPIPS={dec_metrics['lpips']:.4f}"
    )
    print(
        "R  | Splats | RawF32(B) | 3RQuant(B) | int64(B) | RawBFS(B) | HuffPay(B) | Table(B) | File(B) | Total b/s | Enc(ms) | Dec(ms)"
    )
    for d in (14, 15, 16, 17, 18):
        b = depth_benchmarks[str(d)]
        print(
            f"{d:2d} | {b['num_splats']:6d} | {b['raw_float32_xyz_bytes']:9d} | "
            f"{b['theoretical_3r_quant_bytes']:10d} | {b['int64_morton_tensor_bytes']:8d} | "
            f"{b['raw_bfs_occupancy_bytes']:9d} | {b['huffman_payload_bytes']:10d} | "
            f"{b['huffman_codebook_bytes']:8d} | {b['total_compressed_bytes']:7d} | "
            f"{b['total_bits_per_splat']:9.3f} | {b['encode_ms']:7.2f} | {b['decode_ms']:7.2f}"
        )


if __name__ == "__main__":
    main()
