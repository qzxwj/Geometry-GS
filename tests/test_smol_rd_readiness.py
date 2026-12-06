"""Tests verifying all P0 + P1 RD-experiment readiness fixes for Smol-GS."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

import lpips
import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as tf
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.eval_metrics import compute_view_metrics, evaluate_image_directories, quantize_image_uint8
from utils.graphics_utils import BasicPointCloud
from utils.image_utils import psnr as compute_psnr
from utils.loss_utils import ssim as compute_ssim
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
)
from utils.smol_feature_compression import (
    SmolFeatureCompressionConfig,
    SmolFeatureCompressionHooks,
)
from utils.smol_package_codec import (
    decode_smol_package,
    evaluate_decoded_model_quality_and_fps,
    export_smol_package,
)
from utils.smol_scheduler import SmolStageScheduleConfig, SmolStageTrainer, SmolTrainerConfig
from utils.smol_stage_entry import assert_smol_target_steps


def _make_camera(idx: int = 0, width: int = 64, height: int = 64) -> Camera:
    rng = np.random.default_rng(idx + 101)
    gt_np = rng.uniform(0.05, 0.95, size=(3, height, width)).astype(np.float32)
    fov_rad = math.radians(60.0)
    return Camera(
        colmap_id=idx,
        R=np.eye(3, dtype=np.float32),
        T=np.array([0.0, 0.0, 4.0], dtype=np.float32),
        FoVx=fov_rad,
        FoVy=fov_rad,
        image=torch.from_numpy(gt_np),
        gt_alpha_mask=None,
        image_name=f"cam_{idx}",
        uid=idx,
        data_device="cuda",
    )


def _make_pcd(num_pts: int = 64, seed: int = 33) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-0.8, -0.8, -0.4], [0.8, 0.8, 0.4], size=(num_pts, 3)).astype(np.float32)
    cols = rng.uniform(0.1, 0.9, size=(num_pts, 3)).astype(np.float32)
    norms = np.zeros_like(pts, dtype=np.float32)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


class TestSmolRDReadiness(unittest.TestCase):
    def test_arguments_eval_negation_flags(self) -> None:
        parser_default = argparse.ArgumentParser()
        mp_default = ModelParams(parser_default)
        d_default = mp_default.extract(parser_default.parse_args([]))
        self.assertTrue(d_default.eval)

        parser_no1 = argparse.ArgumentParser()
        mp_no1 = ModelParams(parser_no1)
        d_no1 = mp_no1.extract(parser_no1.parse_args(["--no_eval"]))
        self.assertFalse(d_no1.eval)

        parser_no2 = argparse.ArgumentParser()
        mp_no2 = ModelParams(parser_no2)
        d_no2 = mp_no2.extract(parser_no2.parse_args(["--no-eval"]))
        self.assertFalse(d_no2.eval)

    def test_assert_smol_target_steps_bounds(self) -> None:
        sched = SmolStageScheduleConfig()
        assert_smol_target_steps(20_000, sched)
        assert_smol_target_steps(35_000, sched)
        with self.assertRaises(ValueError):
            assert_smol_target_steps(0, sched)
        with self.assertRaises(ValueError):
            assert_smol_target_steps(35_001, sched)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for metric & pipeline tests")
    def test_eval_metrics_lpips_normalization_and_png_parity(self) -> None:
        torch.manual_seed(7)
        pred = torch.rand((3, 64, 64), device="cuda", dtype=torch.float32)
        gt = torch.rand((3, 64, 64), device="cuda", dtype=torch.float32)
        lp_fn = lpips.LPIPS(net="vgg").to("cuda").eval()

        res = compute_view_metrics(pred, gt, lpips_fn=lp_fn, quantize_uint8=False)
        expected_psnr = float(compute_psnr(pred.unsqueeze(0), gt.unsqueeze(0)).mean().item())
        expected_ssim = float(compute_ssim(pred.unsqueeze(0), gt.unsqueeze(0)).mean().item())
        expected_lpips = float(
            lp_fn(pred.unsqueeze(0) * 2.0 - 1.0, gt.unsqueeze(0) * 2.0 - 1.0).mean().item()
        )
        self.assertAlmostEqual(res["psnr"], expected_psnr, places=6)
        self.assertAlmostEqual(res["ssim"], expected_ssim, places=6)
        self.assertAlmostEqual(res["lpips"], expected_lpips, places=6)

        res_u8 = compute_view_metrics(pred, gt, lpips_fn=lp_fn, quantize_uint8=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            rdir = os.path.join(tmpdir, "renders")
            gdir = os.path.join(tmpdir, "gt")
            os.makedirs(rdir)
            os.makedirs(gdir)
            torchvision.utils.save_image(pred, os.path.join(rdir, "00000.png"))
            torchvision.utils.save_image(gt, os.path.join(gdir, "00000.png"))
            dir_res = evaluate_image_directories(rdir, gdir, device="cuda", lpips_fn=lp_fn)
            self.assertAlmostEqual(res_u8["psnr"], dir_res["psnr"], places=5)
            self.assertAlmostEqual(res_u8["ssim"], dir_res["ssim"], places=5)
            self.assertAlmostEqual(res_u8["lpips"], dir_res["lpips"], places=4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for multi-stage RD tests")
    def test_lambda_q_override_pos_encoding_manifest_and_export_zip_cli(self) -> None:
        torch.manual_seed(0)
        pipe = PipelineParams(argparse.ArgumentParser()).extract(argparse.ArgumentParser().parse_args([]))
        opt_args = OptimizationParams(argparse.ArgumentParser()).extract(argparse.ArgumentParser().parse_args([]))
        cams = [_make_camera(i) for i in range(4)]

        sched = SmolStageScheduleConfig(
            warmup_end=2,
            densification_end=4,
            compaction_end=6,
            feature_compression_end=10,
            coordinate_compression_end=14,
            densify_interval=2,
            prune_interval=2,
            lambda_q=5e-4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Train Stage 1-3 up to compaction_end (step 6)
            m1 = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
            m1.create_from_pcd(_make_pcd(), spatial_lr_scale=1.0)
            m1.training_setup(opt_args)
            t1 = SmolStageTrainer(
                m1,
                cams,
                pipe,
                SmolTrainerConfig(schedule=sched, seed=0),
                compression_hooks=None,
            )
            t1.train_until(6)
            ckpt_20k_equiv = os.path.join(tmpdir, "ckpt_compaction.pth")
            t1.save_checkpoint(ckpt_20k_equiv)

            # Branch into Stage 4-5 with a DIFFERENT lambda_q (0.002) and verify checkpoint override!
            m2 = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
            m2.create_from_pcd(_make_pcd(num_pts=16, seed=9), spatial_lr_scale=1.0)
            m2.training_setup(opt_args)
            t2 = SmolStageTrainer(
                m2,
                cams,
                pipe,
                SmolTrainerConfig(schedule=sched, seed=0),
                compression_hooks=SmolCoordinateCompressionHooks(SmolCoordinateCompressionConfig()),
            )
            restored = t2.load_checkpoint(ckpt_20k_equiv, override_lambda_q=0.002)
            self.assertEqual(restored, 6)
            self.assertAlmostEqual(t2.config.schedule.lambda_q, 0.002, places=12)
            self.assertAlmostEqual(t2.scheduler.config.lambda_q, 0.002, places=12)

            logs = t2.train_until(14)
            self.assertEqual(t2.global_step, 14)
            self.assertTrue(m2.geometry_committed)
            self.assertTrue(m2.xyz_frozen)
            self.assertAlmostEqual(logs[-1]["lambda_q"], 0.002, places=12)
            self.assertIn("feature_max_abs_symbol", logs[-1]["compression_metrics"]["lower_bound_stats"])
            self.assertIn("scaling_max_abs_symbol", logs[-1]["compression_metrics"]["lower_bound_stats"])

            # Verify audit_optimizer_state accurately marks hash & mlp_h active once stepped
            audit = m2.audit_optimizer_state()
            groups_by_name = {g["name"]: g for g in audit["groups"]}
            self.assertEqual(groups_by_name["hash"]["status"], "active")
            self.assertEqual(groups_by_name["mlp_h"]["status"], "active")

            ckpt_final = os.path.join(tmpdir, "ckpt_final.pth")
            t2.save_checkpoint(ckpt_final)

            # Export via CLI `export-zip`
            cli_zip = os.path.join(tmpdir, "cli_out.zip")
            cli_json = os.path.join(tmpdir, "cli_export.json")
            env = dict(os.environ)
            env["PYTHONPATH"] = REPO_ROOT
            proc_exp = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "utils.smol_package_codec",
                    "export-zip",
                    "--ckpt",
                    ckpt_final,
                    "--out-zip",
                    cli_zip,
                    "--mlp-dtype",
                    "float16",
                    "--context-batch-size",
                    "32",
                    "--cuda-chunk-size",
                    "64",
                    "--out-json",
                    cli_json,
                ],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_exp.returncode, 0, msg=proc_exp.stderr)
            with zipfile.ZipFile(cli_zip, "r") as zf:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                self.assertEqual(manifest["pos_encoding_mode"], "octree_code")
                self.assertEqual(manifest["positional_encoding"], "octree")

            dec_out = decode_smol_package(cli_zip, device="cuda")
            self.assertEqual(dec_out["model"].pos_encoding_mode, "octree_code")
            q_both = evaluate_decoded_model_quality_and_fps(
                model=dec_out["model"],
                test_cams=cams[:2],
                pipe=pipe,
                bg_color=t2.bg_color,
                fps_repeats=1,
                eval_protocol="both",
            )
            self.assertIn("png_uint8_metrics", q_both)
            self.assertTrue(math.isfinite(q_both["png_uint8_metrics"]["psnr"]))

            # Also verify zero_placeholder pos_encoding_mode persists cleanly across export/decode
            m2.set_positional_encoding("none")
            zp_zip = os.path.join(tmpdir, "zp_out.zip")
            export_smol_package(m2, zp_zip, context_batch_size=32, cuda_chunk_size=64)
            dec_zp = decode_smol_package(zp_zip, device="cuda")
            self.assertEqual(dec_zp["model"].pos_encoding_mode, "zero_placeholder")


if __name__ == "__main__":
    unittest.main()
