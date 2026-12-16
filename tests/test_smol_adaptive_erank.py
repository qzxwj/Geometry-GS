"""Unit tests for CUDA footprint-integrated adaptive dual-2D effective rank regularization."""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np
import torch
from diff_gaussian_rasterization import _C as dgr_C

from gaussian_renderer.smol_renderer import _make_raster_settings
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix, getWorld2View2
from utils.smol_adaptive_erank import (
    SmolAdaptiveErankConfig,
    compute_adaptive_erank_loss,
    compute_dual_2d_erank_from_log_scales,
    compute_image_1d_structure_map,
    compute_projective_depth_1d_map,
    get_footprint_structure_cuda_extension,
)


def _make_simple_cam(w: int = 64, h: int = 64) -> MiniCam:
    R = np.eye(3, dtype=np.float32)
    T = np.array([0.0, 0.0, 3.0], dtype=np.float32)
    wvt = torch.tensor(getWorld2View2(R, T), dtype=torch.float32, device="cuda").transpose(0, 1)
    fov = math.radians(60.0)
    proj = getProjectionMatrix(0.01, 100.0, fov, fov).transpose(0, 1).cuda()
    full_proj = (wvt.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
    return MiniCam(w, h, fov, fov, 0.01, 100.0, wvt, full_proj)


class TestSmolAdaptiveErank(unittest.TestCase):
    def test_dual_2d_erank_values_and_permutation_invariance(self) -> None:
        scales = torch.tensor(
            [
                [1.0, 1.0, 0.01],     # flat circular disk
                [10.0, 1.0, 0.01],    # flat needle/ribbon
                [10.0, 0.1, 0.1],     # cylinder needle
                [1.0, 1.0, 1.0],      # sphere
                [1e6, 1e-6, 1e-12],   # extreme ratio stability
            ],
            dtype=torch.float32,
        )
        log_s = torch.log(scales)
        er_par, er_perp = compute_dual_2d_erank_from_log_scales(log_s)
        self.assertTrue(torch.isfinite(er_par).all())
        self.assertTrue(torch.isfinite(er_perp).all())

        # Flat circular disk
        self.assertAlmostEqual(float(er_par[0]), 2.0, places=5)
        self.assertLess(float(er_perp[0]), 1.005)
        # Flat needle: erank_par ~ 1.056, erank_perp ~ 1.0
        self.assertLess(float(er_par[1]), 1.07)
        self.assertLess(float(er_perp[1]), 1.005)
        # Cylinder needle: erank_par ~ 1.0, erank_perp == 2.0
        self.assertLess(float(er_par[2]), 1.005)
        self.assertAlmostEqual(float(er_perp[2]), 2.0, places=5)
        # Sphere: both == 2.0
        self.assertAlmostEqual(float(er_par[3]), 2.0, places=5)
        self.assertAlmostEqual(float(er_perp[3]), 2.0, places=5)

        # Permutation invariance
        base_s = torch.tensor([[0.5, -0.8, -2.5]], dtype=torch.float32)
        p0, q0 = compute_dual_2d_erank_from_log_scales(base_s)
        for perm in itertools.permutations([0, 1, 2]):
            p, q = compute_dual_2d_erank_from_log_scales(base_s[:, list(perm)])
            self.assertAlmostEqual(float(p), float(p0), places=6)
            self.assertAlmostEqual(float(q), float(q0), places=6)

    def test_gradient_isolation_and_zero_sphere_inflation(self) -> None:
        # 3 Gaussians:
        #   0: flat needle on smooth plane (s_k=1.0) -> par active, perp inactive
        #   1: cylinder needle on 1D spoke (s_k=0.0) -> strictly 0 grad
        #   2: healthy flat disk on smooth plane (s_k=1.0) -> strictly 0 grad
        log_s = torch.log(
            torch.tensor(
                [
                    [5.0, 1.0, 0.05],   # needle on smooth plane
                    [5.0, 0.1, 0.1],    # 1D spoke
                    [1.2, 1.0, 0.1],    # healthy disk (erank_par~1.96 >= 1.80, erank_perp~1.05 <= 1.25)
                ],
                dtype=torch.float32,
            )
        ).requires_grad_(True)
        smooth = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
        valid = torch.tensor([True, True, True], dtype=torch.bool)

        # Case A: only tangential erank_par -> grad on smallest axis l3 MUST be strictly 0
        cfg_par = SmolAdaptiveErankConfig(lambda_par=1.0, lambda_perp=0.0, tau_par_max=1.80, tau_perp=1.25)
        out = compute_adaptive_erank_loss(log_s, smooth, valid, cfg_par)
        out["weighted_loss"].backward()
        g = log_s.grad.detach()
        self.assertTrue(torch.isfinite(g).all())
        # Needle on smooth plane: l1 pushed down (>0 grad), l2 pushed up (<0 grad), l3 strictly 0!
        self.assertGreater(float(g[0, 0]), 0.0)
        self.assertLess(float(g[0, 1]), 0.0)
        self.assertEqual(float(g[0, 2]), 0.0)
        # 1D spoke (s_k=0) and healthy disk: strictly 0 grad on all 3 axes
        self.assertTrue(torch.all(g[1] == 0.0))
        self.assertTrue(torch.all(g[2] == 0.0))

        # Case B: cylinder needle on smooth plane with perp enabled -> shrinks l3 (grad > 0)
        log_s2 = torch.log(torch.tensor([[5.0, 0.2, 0.19]], dtype=torch.float32)).requires_grad_(True)
        cfg_perp = SmolAdaptiveErankConfig(lambda_par=0.0, lambda_perp=1.0, tau_par_max=1.80, tau_perp=1.25)
        out2 = compute_adaptive_erank_loss(
            log_s2, torch.tensor([1.0]), torch.tensor([True]), cfg_perp
        )
        out2["weighted_loss"].backward()
        g2 = log_s2.grad.detach()
        self.assertEqual(float(g2[0, 0]), 0.0)   # l1 untouched by perp
        self.assertLess(float(g2[0, 1]), 0.0)    # l2 pushed up
        self.assertGreater(float(g2[0, 2]), 0.0) # l3 pushed down (flattened!)

    def test_projective_depth_plane_invariance_and_thin_bar_spike(self) -> None:
        h, w = 96, 96
        yy, xx = torch.meshgrid(
            torch.arange(h, dtype=torch.float32),
            torch.arange(w, dtype=torch.float32),
            indexing="ij",
        )
        # Steeply tilted 3D flat plane: 1/z is strictly affine in (x, y)
        inv_z = 0.25 + 0.004 * xx - 0.003 * yy
        alpha = torch.ones_like(inv_z)
        a_plane = compute_projective_depth_1d_map(inv_z, alpha, sigma_depth=0.05)
        # Interior away from replicate-padded frame border must be ~0
        interior = a_plane[8:-8, 8:-8]
        self.assertLess(float(interior.max().item()), 1e-4)

        # Insert a 3-pixel-wide foreground thin bar (z=1.0 -> inv_z=1.0) in front of the plane
        inv_z_bar = inv_z.clone()
        inv_z_bar[20:76, 46:49] = 1.0
        a_bar = compute_projective_depth_1d_map(inv_z_bar, alpha, sigma_depth=0.05)
        self.assertGreater(float(a_bar[48, 47].item()), 0.90)
        # Far from bar on plane stays ~0
        self.assertLess(float(a_bar[48, 20].item()), 1e-3)

    def test_image_structure_tensor_discriminates_smooth_checker_and_1d_line(self) -> None:
        h, w = 64, 64
        # 1. Smooth uniform image
        smooth_img = torch.full((3, h, w), 0.5, dtype=torch.float32)
        a_smooth = compute_image_1d_structure_map(smooth_img, sigma_img=0.08)
        self.assertLess(float(a_smooth.max().item()), 1e-4)

        # 2. High-frequency isotropic checkerboard (2x2 blocks)
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        checker = (((yy // 2) + (xx // 2)) % 2).float()
        checker_img = checker.unsqueeze(0).expand(3, -1, -1).contiguous()
        a_checker = compute_image_1d_structure_map(checker_img, sigma_img=0.08)

        # 3. Sharp 1D vertical stripe
        stripe = torch.zeros((h, w), dtype=torch.float32)
        stripe[:, 30:33] = 1.0
        stripe_img = stripe.unsqueeze(0).expand(3, -1, -1).contiguous()
        a_stripe = compute_image_1d_structure_map(stripe_img, sigma_img=0.08)

        mean_checker = float(a_checker[8:-8, 8:-8].mean().item())
        peak_stripe = float(a_stripe[32, 30:33].mean().item())
        self.assertGreater(peak_stripe, 0.75)
        self.assertLess(mean_checker, 0.20)
        self.assertGreater(peak_stripe, mean_checker * 3.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for footprint kernel test")
    def test_cuda_footprint_integrator_exactness_and_occlusion_immunity(self) -> None:
        cam = _make_simple_cam(64, 64)
        # 2 Gaussians at same screen center:
        #   0: front opaque disk at z=2.0 (in camera frame z_cam=2.0 -> world z=-1.0 since T=[0,0,3])
        #   1: back occluded "fog" Gaussian directly behind it at z=3.5 (world z=0.5)
        means3d = torch.tensor(
            [
                [0.0, 0.0, -1.0],  # front (z_cam = 2.0)
                [0.0, 0.0, 0.5],   # behind front (z_cam = 3.5)
            ],
            dtype=torch.float32,
            device="cuda",
        )
        # Constant color = 1.0 on channel 1 to measure exact total rendered alpha
        colors = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32, device="cuda")
        opacity = torch.tensor([[0.9999], [0.5]], dtype=torch.float32, device="cuda")
        scales = torch.tensor([[0.4, 0.4, 0.05], [0.1, 0.1, 0.05]], dtype=torch.float32, device="cuda")
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")

        bg = torch.zeros(3, dtype=torch.float32, device="cuda")
        settings = _make_raster_settings(cam, bg, scaling_modifier=1.0, debug=False)
        empty_t = torch.empty((0,), dtype=torch.float32, device="cuda")
        num_rendered, rendered, _, geom_buf, bin_buf, img_buf = dgr_C.rasterize_gaussians(
            settings.bg,
            means3d,
            colors,
            opacity,
            scales,
            rotations,
            float(settings.scale_modifier),
            empty_t,
            settings.viewmatrix,
            settings.projmatrix,
            float(settings.tanfovx),
            float(settings.tanfovy),
            64,
            64,
            empty_t,
            int(settings.sh_degree),
            settings.campos,
            False,
            False,
        )

        # Constant pixel map a_img = 0.25, a_depth = 0.75, a_comb = 0.50
        pix_img = torch.full((64, 64), 0.25, dtype=torch.float32, device="cuda")
        pix_dep = torch.full((64, 64), 0.75, dtype=torch.float32, device="cuda")
        pix_cmb = torch.full((64, 64), 0.50, dtype=torch.float32, device="cuda")

        ext = get_footprint_structure_cuda_extension()
        w_sum, a_img_sum, a_dep_sum, a_cmb_sum, hit_px = ext.integrate_footprint_structure(
            pix_img, pix_dep, pix_cmb, geom_buf, bin_buf, img_buf, 64, 64, 2, int(num_rendered)
        )

        # Sum of w_sum across all Gaussians must match sum of rendered alpha channel exactly!
        total_alpha = float(rendered[1].sum().item())
        self.assertAlmostEqual(float(w_sum.sum().item()), total_alpha, delta=1e-2)
        # Ratios on front Gaussian must match constant map values exactly
        self.assertGreater(float(w_sum[0].item()), 10.0)
        self.assertAlmostEqual(float(a_img_sum[0] / w_sum[0]), 0.25, places=4)
        self.assertAlmostEqual(float(a_dep_sum[0] / w_sum[0]), 0.75, places=4)
        self.assertAlmostEqual(float(a_cmb_sum[0] / w_sum[0]), 0.50, places=4)
        # Back Gaussian occluded by front opaque Gaussian has tiny/near-zero contribution (< 2% of front)
        self.assertLess(float(w_sum[1].item()), 0.02 * float(w_sum[0].item()))


if __name__ == "__main__":
    unittest.main()
