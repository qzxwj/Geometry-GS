"""Unit tests verifying exactness of the standalone read-only CUDA importance scorer."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import torch

from diff_gaussian_rasterization import GaussianRasterizer
from gaussian_renderer.smol_renderer import _make_raster_settings
from utils.smol_importance_cuda import (
    get_importance_cuda_extension,
    score_view_importance_raw,
)


def _make_synthetic_camera(width: int = 64, height: int = 64, device: str = "cuda") -> SimpleNamespace:
    """Create a simple pinhole camera at z=0 looking down +z."""
    fov = math.radians(60.0)
    tan_half = math.tan(0.5 * fov)
    znear, zfar = 0.01, 100.0

    world_view = torch.eye(4, dtype=torch.float32, device=device)
    # Row-vector convention matching 3DGS getProjectionMatrix().transpose(0, 1)
    proj = torch.zeros((4, 4), dtype=torch.float32, device=device)
    proj[0, 0] = 1.0 / tan_half
    proj[1, 1] = 1.0 / tan_half
    proj[2, 2] = zfar / (zfar - znear)
    proj[2, 3] = 1.0
    proj[3, 2] = -(zfar * znear) / (zfar - znear)

    full_proj = world_view @ proj
    cam_center = torch.zeros((3,), dtype=torch.float32, device=device)
    return SimpleNamespace(
        image_width=width,
        image_height=height,
        FoVx=fov,
        FoVy=fov,
        world_view_transform=world_view,
        full_proj_transform=full_proj,
        camera_center=cam_center,
    )


def _render_standard(cam, means3d, colors, opacity, scales, rotations, bg_color):
    settings = _make_raster_settings(cam, bg_color, scaling_modifier=1.0, debug=False)
    rast = GaussianRasterizer(raster_settings=settings)
    ss = torch.zeros_like(means3d)
    return rast(
        means3D=means3d,
        means2D=ss,
        shs=None,
        colors_precomp=colors,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for smol_importance_scorer tests.")
class TestSmolImportanceCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ext = get_importance_cuda_extension(verbose=False)

    def test_exact_leave_one_out_synthetic_multilayer(self) -> None:
        """Compare CUDA scorer outputs directly against ground-truth single-splat deletion."""
        dev = "cuda"
        cam = _make_synthetic_camera(64, 64, device=dev)
        bg = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=dev)

        # 4 overlapping splats at increasing depths along optical axis:
        # 0: semi-transparent red front
        # 1: identical-color red redundant middle
        # 2: green shifted slightly
        # 3: blue back layer
        means3d = torch.tensor(
            [
                [0.0, 0.0, 3.0],
                [0.05, -0.05, 3.5],
                [-0.15, 0.1, 4.0],
                [0.0, 0.0, 4.5],
            ],
            dtype=torch.float32,
            device=dev,
        )
        colors = torch.tensor(
            [
                [0.9, 0.1, 0.1],
                [0.9, 0.1, 0.1],
                [0.1, 0.85, 0.2],
                [0.1, 0.2, 0.95],
            ],
            dtype=torch.float32,
            device=dev,
        )
        opacity = torch.tensor([[0.55], [0.65], [0.75], [0.80]], dtype=torch.float32, device=dev)
        scales = torch.tensor(
            [
                [0.35, 0.35, 0.1],
                [0.40, 0.40, 0.1],
                [0.30, 0.30, 0.1],
                [0.50, 0.50, 0.1],
            ],
            dtype=torch.float32,
            device=dev,
        )
        rotations = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]] * 4, dtype=torch.float32, device=dev
        )

        # Bit-exact render check vs standard GaussianRasterizer
        std_img, std_radii = _render_standard(cam, means3d, colors, opacity, scales, rotations, bg)
        out = score_view_importance_raw(cam, means3d, colors, opacity, scales, rotations, bg)
        self.assertTrue(torch.equal(std_img, out["render"]))
        self.assertTrue(torch.equal(std_radii, out["radii"]))

        # Render full alpha map with colors=1, bg=0
        ones_c = torch.ones_like(colors)
        bg_zero = torch.zeros(3, dtype=torch.float32, device=dev)
        alpha_img, _ = _render_standard(cam, means3d, ones_c, opacity, scales, rotations, bg_zero)
        alpha_sum = float(alpha_img[0].sum().item())
        self.assertAlmostEqual(float(out["w_sum"].sum().item()), alpha_sum, places=3)

        # Ground-truth leave-one-out deletion for EVERY splat i = 0..3
        for i in range(4):
            op_del = opacity.clone()
            op_del[i, 0] = 0.0
            img_del, _ = _render_standard(cam, means3d, colors, op_del, scales, rotations, bg)
            alpha_del, _ = _render_standard(cam, means3d, ones_c, op_del, scales, rotations, bg_zero)

            dc = (img_del - std_img).abs()
            gt_d_l1 = float(dc.sum().item())
            gt_d_l2 = float((dc * dc).sum().item())
            gt_d_peak = float(torch.sqrt((dc * dc).sum(dim=0)).max().item())
            gt_hole_l1 = float((alpha_img[0] - alpha_del[0]).abs().sum().item())

            self.assertLess(abs(float(out["d_l1"][i].item()) - gt_d_l1) / max(1e-6, gt_d_l1), 1e-4)
            self.assertLess(abs(float(out["d_l2"][i].item()) - gt_d_l2) / max(1e-6, gt_d_l2), 1e-4)
            self.assertLess(abs(float(out["d_peak"][i].item()) - gt_d_peak) / max(1e-6, gt_d_peak), 1e-4)
            self.assertLess(abs(float(out["hole_l1"][i].item()) - gt_hole_l1) / max(1e-6, gt_hole_l1), 1e-4)

            # Ground-truth w_sum & w_peak by rendering with indicator color e_i
            ind_c = torch.zeros_like(colors)
            ind_c[i, 0] = 1.0
            w_map, _ = _render_standard(cam, means3d, ind_c, opacity, scales, rotations, bg_zero)
            gt_w_sum = float(w_map[0].sum().item())
            gt_w_peak = float(w_map[0].max().item())
            gt_w_sq = float((w_map[0] * w_map[0]).sum().item())
            gt_hits = float((w_map[0] > 0.0).sum().item())

            self.assertLess(abs(float(out["w_sum"][i].item()) - gt_w_sum) / max(1e-6, gt_w_sum), 1e-4)
            self.assertLess(abs(float(out["w_peak"][i].item()) - gt_w_peak) / max(1e-6, gt_w_peak), 1e-4)
            self.assertLess(abs(float(out["w_sq_sum"][i].item()) - gt_w_sq) / max(1e-6, gt_w_sq), 1e-4)
            self.assertEqual(float(out["hit_pixels"][i].item()), gt_hits)

    def test_early_termination_occluded_back_splat(self) -> None:
        """Verify exactness even when a huge opaque wall behind a front splat triggers early termination."""
        dev = "cuda"
        cam = _make_synthetic_camera(64, 64, device=dev)
        bg = torch.zeros(3, dtype=torch.float32, device=dev)

        # Front small splat (0) + two huge opaque wall splats (1, 2) behind it so T < 0.0001 triggers
        means3d = torch.tensor(
            [[0.0, 0.0, 3.0], [0.0, 0.0, 3.2], [0.0, 0.0, 3.4]], dtype=torch.float32, device=dev
        )
        colors = torch.tensor(
            [[0.8, 0.6, 0.4], [0.8, 0.6, 0.4], [0.2, 0.7, 0.9]], dtype=torch.float32, device=dev
        )
        opacity = torch.tensor([[0.99], [0.999], [0.999]], dtype=torch.float32, device=dev)
        scales = torch.tensor(
            [[0.25, 0.25, 0.1], [2.5, 2.5, 0.1], [0.15, 0.15, 0.1]], dtype=torch.float32, device=dev
        )
        rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=torch.float32, device=dev)

        std_img, _ = _render_standard(cam, means3d, colors, opacity, scales, rotations, bg)
        out = score_view_importance_raw(cam, means3d, colors, opacity, scales, rotations, bg)

        # Ground-truth deleting front splat 0: huge identical-color wall 1 sits right behind it!
        op_del0 = opacity.clone()
        op_del0[0, 0] = 0.0
        img_del0, _ = _render_standard(cam, means3d, colors, op_del0, scales, rotations, bg)
        gt_d_l1_0 = float((img_del0 - std_img).abs().sum().item())

        # Front splat has huge w_sum (>50 pixels), yet d_l1 is tiny (~1% of naive w_sum * ||c||_1)
        self.assertGreater(float(out["w_sum"][0].item()), 50.0)
        self.assertLess(float(out["d_l1"][0].item()), 0.02 * float(out["w_sum"][0].item()) * 1.8)
        # Hole exposure of front splat is also near-zero because wall 1 backs it up
        self.assertLess(float(out["hole_l1"][0].item()), 0.02 * float(out["w_sum"][0].item()))
        # Matches ground-truth leave-one-out deletion accurately across early termination
        self.assertLess(abs(float(out["d_l1"][0].item()) - gt_d_l1_0) / max(1.0, float(out["w_sum"][0].item())), 0.01)
        # Back-most splat 2 is heavily occluded behind front splat 0 + wall 1 and matches exact GT w_sum
        ind2 = torch.zeros_like(colors)
        ind2[2, 0] = 1.0
        w2_map, _ = _render_standard(cam, means3d, ind2, opacity, scales, rotations, bg)
        gt_w_sum_2 = float(w2_map[0].sum().item())
        self.assertLess(abs(float(out["w_sum"][2].item()) - gt_w_sum_2) / max(1e-6, gt_w_sum_2), 1e-4)
        self.assertLess(float(out["w_sum"][2].item()), 0.01 * float(out["w_sum"][0].item()))

    def test_empty_inputs_safe(self) -> None:
        dev = "cuda"
        cam = _make_synthetic_camera(32, 32, device=dev)
        bg = torch.zeros(3, dtype=torch.float32, device=dev)
        out = score_view_importance_raw(
            cam,
            means3d=torch.empty((0, 3), dtype=torch.float32, device=dev),
            colors=torch.empty((0, 3), dtype=torch.float32, device=dev),
            opacity=torch.empty((0, 1), dtype=torch.float32, device=dev),
            scales=torch.empty((0, 3), dtype=torch.float32, device=dev),
            rotations=torch.empty((0, 4), dtype=torch.float32, device=dev),
            bg_color=bg,
        )
        self.assertEqual(out["w_sum"].numel(), 0)
        self.assertEqual(tuple(out["render"].shape), (3, 32, 32))


if __name__ == "__main__":
    unittest.main()
