"""Unit & CUDA autograd verification tests for Grabber A (saturated/bimodal opacity reg)
and Grabber B (differentiable edge-aware log-depth ray compactness loss).
"""

from __future__ import annotations

import argparse
import math
import unittest

import numpy as np
import torch

from arguments import ModelParams, OptimizationParams, PipelineParams
from scene.cameras import MiniCam
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import getProjectionMatrix, getWorld2View2
from utils.smol_adc import (
    SmolOpacityRegularizationConfig,
    apply_opacity_penalty,
    compute_opacity_regularization,
    compute_opacity_regularization_from_tensor,
)
from utils.smol_depth_compactness import (
    SmolDepthCompactnessConfig,
    compute_ray_depth_compactness_loss,
)


def _make_pipe() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    _ = ModelParams(parser)
    _ = OptimizationParams(parser)
    pp = PipelineParams(parser)
    return pp.extract(parser.parse_args([]))


def _make_synthetic_camera(width: int = 64, height: int = 64) -> MiniCam:
    # Camera at origin looking along +Z (standard OpenGL/COLMAP world->cam identity)
    R = np.eye(3, dtype=np.float32)
    T = np.zeros(3, dtype=np.float32)
    fovx = math.radians(60.0)
    fovy = math.radians(60.0)
    wvt = torch.tensor(getWorld2View2(R, T), dtype=torch.float32).transpose(0, 1).cuda()
    proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
    full_proj = (wvt.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
    return MiniCam(
        width=width,
        height=height,
        fovy=fovy,
        fovx=fovx,
        znear=0.01,
        zfar=100.0,
        world_view_transform=wvt,
        full_proj_transform=full_proj,
    )


class TestSurfaceCompactness(unittest.TestCase):
    def test_grabber_a_penalties_and_exact_derivatives(self) -> None:
        o = torch.tensor([0.01, 0.20, 0.50, 0.85], dtype=torch.float64, requires_grad=True)
        # L1
        l1 = apply_opacity_penalty(o, penalty="l1")
        l1.sum().backward()
        self.assertTrue(torch.allclose(o.grad, torch.ones_like(o)))

        # exp_cap: d/do = exp(-o/tau)
        o2 = o.detach().clone().requires_grad_(True)
        tau = 0.20
        ec = apply_opacity_penalty(o2, penalty="exp_cap", cap_tau=tau)
        ec.sum().backward()
        expected_grad = torch.exp(-o2.detach() / tau)
        self.assertTrue(torch.allclose(o2.grad, expected_grad, atol=1e-10))
        # Near 0 gradient ~ 1, high opacity gradient << 1
        self.assertGreater(float(o2.grad[0].item()), 0.94)
        self.assertLess(float(o2.grad[-1].item()), 0.02)

        # bimodal: d/do = 1 - 2o
        o3 = o.detach().clone().requires_grad_(True)
        bm = apply_opacity_penalty(o3, penalty="bimodal")
        bm.sum().backward()
        self.assertTrue(torch.allclose(o3.grad, 1.0 - 2.0 * o3.detach(), atol=1e-10))
        self.assertGreater(float(o3.grad[0].item()), 0.0)
        self.assertLess(float(o3.grad[-1].item()), 0.0)

        # Tensor helper parity
        loss_val, w_val = compute_opacity_regularization_from_tensor(
            o.detach(), lambda_opacity=3e-7, penalty="exp_cap", cap_tau=0.20
        )
        self.assertAlmostEqual(float(loss_val.item()), float(ec.sum().item()), places=10)
        self.assertAlmostEqual(float(w_val.item()), float(3e-7 * ec.sum().item()), places=14)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_grabber_a_chunked_matches_reused_render_pkg(self) -> None:
        torch.manual_seed(7)
        model = SmolGaussianModel(
            feat_dim=8,
            use_mlp_scaling=False,
            device="cuda",
        )
        n = 64
        model._xyz = torch.nn.Parameter(torch.randn((n, 3), device="cuda") * 0.5 + torch.tensor([0.0, 0.0, 3.0], device="cuda"))
        model._feature = torch.nn.Parameter(torch.randn((n, 8), device="cuda") * 0.5)
        model._scaling_controller = torch.nn.Parameter(torch.full((n, 3), -2.5, device="cuda"))

        cam = _make_synthetic_camera()
        for pen in ("l1", "exp_cap", "bimodal"):
            cfg = SmolOpacityRegularizationConfig(
                lambda_opacity=3e-7, chunk_size=16, use_checkpoint=False, mode="full", penalty=pen, cap_tau=0.20
            )
            full_res = compute_opacity_regularization(model, cam, render_pkg=None, config=cfg)

            # Build partial render_pkg reusing first 30 splats
            active_mask = torch.zeros(n, dtype=torch.bool, device="cuda")
            active_mask[:30] = True
            dec = model.attribute_decoder.decode_attributes(
                xyz=model._xyz[active_mask],
                abstract_feature=model._feature[active_mask],
                scaling_controller=model.get_scaling_controller[active_mask],
                camera_center=cam.camera_center,
                pos_encoding_mode="zero_placeholder",
            )
            fake_pkg = {
                "opacity": dec["opacity"],
                "active_mask": active_mask,
                "pos_encoding_mode": "zero_placeholder",
            }
            reused_res = compute_opacity_regularization(model, cam, render_pkg=fake_pkg, config=cfg)
            self.assertAlmostEqual(
                float(full_res["opacity_loss"].item()),
                float(reused_res["opacity_loss"].item()),
                places=5,
            )

    def test_grabber_b_schedule_ramp_and_bounds(self) -> None:
        cfg = SmolDepthCompactnessConfig(
            lambda_depth_var=0.05, start_step=15000, end_step=30000, ramp_steps=500
        )
        self.assertEqual(cfg.effective_lambda(14999), 0.0)
        self.assertAlmostEqual(cfg.effective_lambda(15000), 0.05 * (1.0 / 500.0), places=9)
        self.assertAlmostEqual(cfg.effective_lambda(15249), 0.05 * (250.0 / 500.0), places=9)
        self.assertAlmostEqual(cfg.effective_lambda(15499), 0.05, places=9)
        self.assertAlmostEqual(cfg.effective_lambda(29999), 0.05, places=9)
        self.assertEqual(cfg.effective_lambda(30000), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_grabber_b_cuda_autograd_analytical_signs(self) -> None:
        """Verify on REAL CUDA rasterizer that Var(log z) pushes:
        1. Off-surface outlier opacity DOWN (dL/do_outlier > 0)
        2. Core on-surface opacity UP (dL/do_core < 0)
        3. Far outlier z CLOSER to core (dL/dz_far > 0)
        4. Near outlier z FURTHER toward core (dL/dz_near < 0)
        """
        cam = _make_synthetic_camera(width=64, height=64)
        pipe = _make_pipe()
        gt_flat = torch.full((3, 64, 64), 0.5, dtype=torch.float32, device="cuda")

        # 3 overlapping splats centered on optical axis:
        #   0: near outlier at z=2.0 (o=0.25)
        #   1: core surface at z=4.0 (o=0.85)
        #   2: far outlier  at z=6.0 (o=0.85, visible behind translucent layers)
        means = torch.tensor(
            [[0.0, 0.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, 6.0]],
            dtype=torch.float32,
            device="cuda",
            requires_grad=True,
        )
        # Make core splat at z=4.0 have strong weight while near(z=2) & far(z=6) are symmetric outliers
        # Wait: alpha-blending weights are w0 = o0, w1 = (1-o0)*o1, w2 = (1-o0)*(1-o1)*o2.
        # Choose o0=0.20 (w0=0.20), o1=0.80 (w1=0.64), o2=0.95 (w2=0.152) -> A = 0.992 > 0.90!
        # Mean log-depth sits near u(4.0), so splat 1 is core (|u1-ubar| < sigma) while 0 & 2 are outliers!
        opac = torch.tensor([[0.20], [0.80], [0.95]], dtype=torch.float32, device="cuda", requires_grad=True)
        scales = torch.tensor(
            [[1.5, 1.5, 0.05], [2.5, 2.5, 0.05], [3.5, 3.5, 0.05]],
            dtype=torch.float32,
            device="cuda",
            requires_grad=True,
        )
        rots = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
            device="cuda",
            requires_grad=True,
        )

        cfg = SmolDepthCompactnessConfig(
            lambda_depth_var=1.0,
            start_step=0,
            end_step=0,
            ramp_steps=0,
            eps_rel=0.05,
            alpha_min=0.90,
            edge_sigma=0.10,
        )
        out = compute_ray_depth_compactness_loss(
            viewpoint_camera=cam,
            means3d=means,
            opacity=opac,
            scales=scales,
            rotations=rots,
            gt_image=gt_flat,
            pipe=pipe,
            config=cfg,
            effective_lambda=1.0,
        )
        loss = out["weighted_depth_var_loss"]
        self.assertGreater(float(loss.item()), 0.0)
        self.assertGreater(out["valid_pixel_frac"], 0.2)
        loss.backward()

        self.assertTrue(torch.isfinite(means.grad).all())
        self.assertTrue(torch.isfinite(opac.grad).all())
        self.assertTrue(torch.isfinite(scales.grad).all())

        # Analytical gradient sign checks:
        # 1. Near outlier (idx 0) opacity pushed DOWN (> 0), z pushed TOWARD core (< 0)
        self.assertGreater(float(opac.grad[0, 0].item()), 0.0)
        self.assertLess(float(means.grad[0, 2].item()), 0.0)
        # 2. Core surface (idx 1) opacity pushed UP (< 0)
        self.assertLess(float(opac.grad[1, 0].item()), 0.0)
        # 3. Far outlier (idx 2) opacity pushed DOWN (> 0), z pushed TOWARD core (> 0)
        self.assertGreater(float(opac.grad[2, 0].item()), 0.0)
        self.assertGreater(float(means.grad[2, 2].item()), 0.0)

        # Single-layer zero-variance sanity check
        means_single = torch.tensor([[0.0, 0.0, 4.0]], dtype=torch.float32, device="cuda")
        opac_single = torch.tensor([[0.99]], dtype=torch.float32, device="cuda")
        scales_single = torch.tensor([[3.0, 3.0, 0.05]], dtype=torch.float32, device="cuda")
        rots_single = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")
        out_single = compute_ray_depth_compactness_loss(
            viewpoint_camera=cam,
            means3d=means_single,
            opacity=opac_single,
            scales=scales_single,
            rotations=rots_single,
            gt_image=gt_flat,
            pipe=pipe,
            config=cfg,
            effective_lambda=1.0,
        )
        self.assertLess(float(out_single["depth_var_loss"].item()), 1e-3)
        self.assertLess(float(out_single["rel_sigma_p50"]), 1e-3)


if __name__ == "__main__":
    unittest.main()
