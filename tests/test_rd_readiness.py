"""Tests verifying RD-experiment readiness (CLI overrides, manifest, export)."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import unittest

import lpips
import torch
import torchvision

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams
from utils.eval_metrics import compute_view_metrics, evaluate_image_directories
from utils.image_utils import psnr as compute_psnr
from utils.loss_utils import ssim as compute_ssim
from utils.stage_scheduler import StageScheduleConfig
from utils.stage_entry import assert_target_steps


class TestRDReadiness(unittest.TestCase):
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

    def test_assert_target_steps_bounds(self) -> None:
        sched = StageScheduleConfig()
        assert_target_steps(20_000, sched)
        assert_target_steps(35_000, sched)
        with self.assertRaises(ValueError):
            assert_target_steps(0, sched)
        with self.assertRaises(ValueError):
            assert_target_steps(35_001, sched)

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

if __name__ == "__main__":
    unittest.main()
