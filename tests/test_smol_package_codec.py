import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from argparse import ArgumentParser

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import OptimizationParams, PipelineParams
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
)
from utils.smol_feature_compression import (
    SmolFeatureCompressionConfig,
    SmolFeatureCompressionHooks,
)
from utils.smol_package_codec import (
    ALL_ARCHIVE_FILES,
    SMOL_PACKAGE_FORMAT_NAME,
    SMOL_PACKAGE_FORMAT_VERSION,
    compare_encoder_snapshot_vs_decoded_model,
    decode_smol_package,
    evaluate_decoded_model_quality_and_fps,
    export_smol_package,
    validate_final_encoding_snapshot,
)
from utils.smol_scheduler import SmolStageScheduleConfig, SmolStageTrainer, SmolTrainerConfig


def _make_camera(idx: int = 0, width: int = 64, height: int = 64) -> Camera:
    rng = np.random.default_rng(idx + 53)
    gt_np = rng.uniform(0.1, 0.9, size=(3, height, width)).astype(np.float32)
    fov_rad = math.radians(60.0)
    return Camera(
        colmap_id=idx,
        R=np.eye(3, dtype=np.float32),
        T=np.array([0.0, 0.0, 4.0], dtype=np.float32),
        FoVx=fov_rad,
        FoVy=fov_rad,
        image=torch.from_numpy(gt_np),
        gt_alpha_mask=None,
        image_name=f"synth_{idx}",
        uid=idx,
        data_device="cuda",
    )


def _make_pcd(num_pts: int = 96, seed: int = 71) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-1.0, -1.0, -0.5], [1.0, 1.0, 0.5], size=(num_pts, 3)).astype(np.float32)
    pts[1] = pts[0] + np.array([1e-6, 0.0, 0.0], dtype=np.float32)
    cols = rng.uniform(0.1, 0.9, size=(num_pts, 3)).astype(np.float32)
    norms = np.zeros_like(pts, dtype=np.float32)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Smol package codec tests")
class TestSmolPackageCodec(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.device = "cuda"
        self.pipe = PipelineParams(ArgumentParser()).extract(ArgumentParser().parse_args([]))
        self.opt_args = OptimizationParams(ArgumentParser()).extract(ArgumentParser().parse_args([]))
        self.cams = [_make_camera(i) for i in range(4)]

    def _build_committed_stage5_model(self) -> tuple:
        model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device=self.device)
        model.create_from_pcd(_make_pcd(num_pts=96), spatial_lr_scale=1.0)
        model.training_setup(self.opt_args)

        trainer4 = SmolStageTrainer(
            model=model,
            train_cameras=self.cams,
            pipe=self.pipe,
            config=SmolTrainerConfig(schedule=SmolStageScheduleConfig(), seed=0),
            compression_hooks=SmolFeatureCompressionHooks(SmolFeatureCompressionConfig()),
        )
        trainer4.global_step = 29_998
        model.current_iteration = 29_998
        trainer4.ensure_feature_compression_initialized()
        for _ in range(2):
            trainer4.run_single_iteration()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt30 = os.path.join(tmpdir, "ckpt30k.pth")
            trainer4.save_checkpoint(ckpt30)

            model5 = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device=self.device)
            model5.create_from_pcd(_make_pcd(num_pts=16, seed=11), spatial_lr_scale=1.0)
            model5.training_setup(self.opt_args)
            trainer5 = SmolStageTrainer(
                model=model5,
                train_cameras=self.cams,
                pipe=self.pipe,
                config=SmolTrainerConfig(schedule=SmolStageScheduleConfig(), seed=0),
                compression_hooks=SmolCoordinateCompressionHooks(SmolCoordinateCompressionConfig()),
            )
            trainer5.load_checkpoint(ckpt30)
            trainer5.ensure_coordinate_compression_initialized()
            for _ in range(4):
                trainer5.run_single_iteration()
            return trainer5.model, trainer5.bg_color

    def test_snapshot_validation_rejects_uncommitted_and_non_center(self) -> None:
        uncommitted = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device=self.device)
        uncommitted.create_from_pcd(_make_pcd(num_pts=32), spatial_lr_scale=1.0)
        uncommitted.training_setup(self.opt_args)
        with self.assertRaises(RuntimeError):
            validate_final_encoding_snapshot(uncommitted)

        model, _ = self._build_committed_stage5_model()
        info = validate_final_encoding_snapshot(model)
        self.assertLess(info["coord_voxel_center_max_abs"], 1e-6)
        self.assertGreater(info["num_gaussians"], 0)

        # Corrupt _xyz away from voxel center
        saved_xyz = model._xyz.detach().clone()
        with torch.no_grad():
            model._xyz.data[0, 0] += 0.123
        with self.assertRaises(ValueError):
            validate_final_encoding_snapshot(model)
        with torch.no_grad():
            model._xyz.data.copy_(saved_xyz)

    def test_export_decode_roundtrip_13_checks_fp32_and_fp16_and_isolated_subprocess(self) -> None:
        model, bg_color = self._build_committed_stage5_model()
        feat_snapshot_before = model._feature.detach().clone()
        xyz_snapshot_before = model._xyz.detach().clone()

        with tempfile.TemporaryDirectory() as tmpdir:
            for dtype in ("float32", "float16"):
                zip_path = os.path.join(tmpdir, f"pkg_{dtype}.zip")
                enc_out = export_smol_package(
                    model=model,
                    zip_path=zip_path,
                    mlp_dtype=dtype,
                    context_batch_size=32,
                    cuda_chunk_size=64,
                    return_int_cdf_hashes=True,
                )
                # Ensure source model was NOT mutated
                self.assertTrue(torch.equal(model._feature.detach(), feat_snapshot_before))
                self.assertTrue(torch.equal(model._xyz.detach(), xyz_snapshot_before))

                with zipfile.ZipFile(zip_path, "r") as zf:
                    self.assertEqual(set(zf.namelist()), set(ALL_ARCHIVE_FILES))
                    manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                    self.assertEqual(manifest["format_name"], SMOL_PACKAGE_FORMAT_NAME)
                    self.assertEqual(manifest["model_format_version"], SMOL_PACKAGE_FORMAT_VERSION)
                    self.assertEqual(manifest["network_dtype"]["mlp_h"], dtype)
                    self.assertEqual(manifest["network_dtype"]["mlp_color"], dtype)

                dec_out = decode_smol_package(
                    zip_path=zip_path,
                    device=self.device,
                    verify_integrity=True,
                    return_int_cdf_hashes=True,
                )
                rt = compare_encoder_snapshot_vs_decoded_model(
                    enc_out=enc_out,
                    dec_out=dec_out,
                    test_cams=self.cams,
                    pipe=self.pipe,
                    bg_color=bg_color,
                    use_prefilter=True,
                )
                self.assertTrue(rt["integer_voxel_coordinates_exact"])
                self.assertTrue(rt["morton_codes_exact"])
                self.assertTrue(rt["binary_hash_weights_exact"])
                self.assertTrue(rt["feature_symbols_exact"])
                self.assertTrue(rt["scaling_symbols_exact"])
                self.assertTrue(rt["feature_int_cdf_exact"])
                self.assertTrue(rt["scaling_int_cdf_exact"])
                self.assertEqual(rt["quantized_xyz"]["max_abs_diff"], 0.0)
                self.assertEqual(rt["quantized_feature"]["max_abs_diff"], 0.0)
                self.assertEqual(rt["quantized_log_scaling"]["max_abs_diff"], 0.0)
                self.assertEqual(rt["effective_scaling_controller"]["max_abs_diff"], 0.0)
                self.assertEqual(rt["octree_embedding"]["max_abs_diff"], 0.0)
                self.assertLessEqual(rt["predicted_color_max_abs_diff"], 1e-6)
                self.assertLessEqual(rt["predicted_opacity_max_abs_diff"], 1e-6)
                self.assertLessEqual(rt["predicted_scale_max_abs_diff"], 1e-6)
                self.assertLessEqual(rt["predicted_rotation_max_abs_diff"], 1e-6)
                self.assertLessEqual(rt["rendered_image_max_abs_diff"], 1e-5)

                q_res = evaluate_decoded_model_quality_and_fps(
                    model=dec_out["model"],
                    test_cams=self.cams[:2],
                    pipe=self.pipe,
                    bg_color=bg_color,
                    fps_repeats=1,
                )
                self.assertGreater(q_res["rendering_fps"], 0.0)
                self.assertTrue(math.isfinite(q_res["psnr"]))

                # Independent fresh subprocess decode in an isolated temp cwd with ONLY the .zip
                with tempfile.TemporaryDirectory() as iso_dir:
                    iso_zip = os.path.join(iso_dir, os.path.basename(zip_path))
                    shutil.copy2(zip_path, iso_zip)
                    out_json = os.path.join(iso_dir, "decode_only.json")
                    env = dict(os.environ)
                    env["PYTHONPATH"] = REPO_ROOT
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "utils.smol_package_codec",
                            "decode-only",
                            "--zip-path",
                            iso_zip,
                            "--out-json",
                            out_json,
                            "--device",
                            "cuda",
                        ],
                        cwd=iso_dir,
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                    with open(out_json, "r", encoding="utf-8") as f:
                        iso_meta = json.load(f)
                    self.assertEqual(iso_meta["num_gaussians"], enc_out["snapshot_info"]["num_gaussians"])
                    self.assertEqual(
                        iso_meta["feature_int_cdf_hashes"],
                        enc_out["feature_stats"].int_cdf_hashes,
                    )
                    self.assertEqual(
                        iso_meta["scaling_int_cdf_hashes"],
                        enc_out["scaling_stats"].int_cdf_hashes,
                    )
                    expected_xyz_sha = hashlib.sha256(enc_out["xyz"].cpu().numpy().tobytes()).hexdigest()
                    self.assertEqual(iso_meta["xyz_checksum"], expected_xyz_sha)

    def test_corrupted_tampered_and_incomplete_zip_rejected(self) -> None:
        model, _ = self._build_committed_stage5_model()
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_ok = os.path.join(tmpdir, "ok.zip")
            export_smol_package(model, zip_ok, context_batch_size=32, cuda_chunk_size=64)

            with zipfile.ZipFile(zip_ok, "r") as zf:
                members = {name: zf.read(name) for name in zf.namelist()}

            # Case 1: Tamper payload byte (fails manifest SHA-256 check)
            zip_tamper = os.path.join(tmpdir, "tamper.zip")
            with zipfile.ZipFile(zip_tamper, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for k, v in members.items():
                    if k == "features.smolac":
                        ba = bytearray(v)
                        ba[-1] ^= 0xFF
                        v = bytes(ba)
                    zf.writestr(k, v)
            with self.assertRaises(ValueError):
                decode_smol_package(zip_tamper, device=self.device, verify_integrity=True)

            # Case 2: Missing required archive member
            zip_missing = os.path.join(tmpdir, "missing.zip")
            with zipfile.ZipFile(zip_missing, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for k, v in members.items():
                    if k != "decoder_mlps.pt":
                        zf.writestr(k, v)
            with self.assertRaises(ValueError):
                decode_smol_package(zip_missing, device=self.device)

            # Case 3: Unexpected extra archive member rejected
            zip_extra = os.path.join(tmpdir, "extra.zip")
            with zipfile.ZipFile(zip_extra, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for k, v in members.items():
                    zf.writestr(k, v)
                zf.writestr("stray.txt", b"unexpected")
            with self.assertRaises(ValueError):
                decode_smol_package(zip_extra, device=self.device)


if __name__ == "__main__":
    unittest.main()
