import math
import os
import sys
import tempfile
import unittest
from argparse import ArgumentParser

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_smol
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import l1_loss, ssim


def make_synthetic_pcd(num_points: int = 8, seed: int = 42, scale: float = 1.0) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    points = rng.uniform(-scale, scale, size=(num_points, 3)).astype(np.float32)
    colors = rng.uniform(0.1, 0.9, size=(num_points, 3)).astype(np.float32)
    normals = np.zeros_like(points, dtype=np.float32)
    return BasicPointCloud(points=points, colors=colors, normals=normals)


def make_camera(width: int = 64, height: int = 64, device: str = "cuda") -> Camera:
    fov_rad = math.radians(60.0)
    gt = torch.full((3, height, width), 0.4, dtype=torch.float32)
    return Camera(
        colmap_id=0,
        R=np.eye(3, dtype=np.float32),
        T=np.array([0.0, 0.0, 4.0], dtype=np.float32),
        FoVx=fov_rad,
        FoVy=fov_rad,
        image=gt,
        gt_alpha_mask=None,
        image_name="adc_stat_cam",
        uid=0,
        data_device=device,
    )


def make_synthetic_render_pkg(
    rendered_idx: list,
    vis_mask: list,
    grad_xy: list,
    opacities: list,
    device: torch.device,
) -> dict:
    """Build a synthetic render_pkg with real leaf-tensor .grad on viewspace_points."""
    m = len(rendered_idx)
    vs_pts = torch.zeros((m, 3), dtype=torch.float32, device=device, requires_grad=True)
    if m > 0:
        grad_tensor = torch.zeros((m, 3), dtype=torch.float32, device=device)
        for row, (gx, gy) in enumerate(grad_xy):
            grad_tensor[row, 0] = gx
            grad_tensor[row, 1] = gy
        vs_pts.grad = grad_tensor
    opa_tensor = torch.tensor(opacities, dtype=torch.float32, device=device).reshape(m, 1)
    idx_tensor = torch.tensor(rendered_idx, dtype=torch.int64, device=device)
    vis_tensor = torch.tensor(vis_mask, dtype=torch.bool, device=device)
    return {
        "viewspace_points": vs_pts,
        "rendered_to_abstract_idx": idx_tensor,
        "visibility_filter": vis_tensor,
        "visible_abstract_idx": idx_tensor[vis_tensor],
        "opacity": opa_tensor,
    }


class TestSmolADCStatistics(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        opt_parser = ArgumentParser()
        self.opt_args = OptimizationParams(opt_parser).extract(opt_parser.parse_args([]))
        pipe_parser = ArgumentParser()
        self.pipe_args = PipelineParams(pipe_parser).extract(pipe_parser.parse_args([]))

    def _build_model(self, num_points: int, seed: int = 42) -> SmolGaussianModel:
        torch.manual_seed(seed)
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        model.create_from_pcd(make_synthetic_pcd(num_points, seed=seed), spatial_lr_scale=1.0, generator=gen)
        model.training_setup(self.opt_args)
        return model

    def test_manual_reference_observations_and_unobserved_nan(self) -> None:
        model = self._build_model(num_points=4, seed=201)
        dev = model.device

        # Observation 1 (iter=10):
        #   Gaussian 0 visible: grad=(1e-4, 0) -> norm 1e-4, opacity=0.001
        #   Gaussian 1 visible: grad=(2e-4, 0) -> norm 2e-4, opacity=0.100
        #   Gaussian 2 rendered but radii==0 (visibility_filter=False)
        #   Gaussian 3 not rendered at all
        pkg1 = make_synthetic_render_pkg(
            rendered_idx=[0, 1, 2],
            vis_mask=[True, True, False],
            grad_xy=[(1e-4, 0.0), (2e-4, 0.0), (9.9, 9.9)],
            opacities=[0.001, 0.100, 0.999],
            device=dev,
        )
        model.update_gaussian_statistics(pkg1, iteration=10)

        # Observation 2 (iter=11):
        #   Gaussian 0 visible: grad=(0, 3e-4) -> norm 3e-4, opacity=0.003
        #   Gaussian 1 visible: grad=(0, 4e-4) -> norm 4e-4, opacity=0.200
        #   Gaussian 2 visible: grad=(6e-4, 0) -> norm 6e-4, opacity=0.500
        pkg2 = make_synthetic_render_pkg(
            rendered_idx=[0, 1, 2],
            vis_mask=[True, True, True],
            grad_xy=[(0.0, 3e-4), (0.0, 4e-4), (6e-4, 0.0)],
            opacities=[0.003, 0.200, 0.500],
            device=dev,
        )
        model.update_gaussian_statistics(pkg2, iteration=11)

        # Observation 3 (iter=12):
        #   Gaussian 0 visible: grad=(3e-4, 4e-4) -> norm 5e-4, opacity=0.005
        #   Gaussian 1 & 2 invisible; Gaussian 3 never observed
        pkg3 = make_synthetic_render_pkg(
            rendered_idx=[0, 2],
            vis_mask=[True, False],
            grad_xy=[(3e-4, 4e-4), (7.7, 7.7)],
            opacities=[0.005, 0.888],
            device=dev,
        )
        model.update_gaussian_statistics(pkg3, iteration=12)

        grad_info = model.compute_gradient_scores(min_grad_observations=1)
        opa_info = model.compute_average_opacity(min_opacity_observations=1)
        vis_info = model.get_visibility_statistics()

        # Gaussian 0 hand-calculated exact values: (1e-4+3e-4+5e-4)/3 = 3e-4, (0.001+0.003+0.005)/3 = 0.003
        self.assertEqual(int(grad_info["grad_count"][0].item()), 3)
        self.assertAlmostEqual(float(grad_info["gradient_score"][0].item()), 3e-4, places=9)
        self.assertEqual(int(opa_info["opacity_count"][0].item()), 3)
        self.assertAlmostEqual(float(opa_info["average_opacity"][0].item()), 0.003, places=9)
        self.assertTrue(bool(grad_info["valid_mask"][0].item()))
        self.assertTrue(bool(opa_info["valid_mask"][0].item()))
        self.assertEqual(int(vis_info["visibility_count"][0].item()), 3)
        self.assertEqual(int(vis_info["consecutive_invisible_steps"][0].item()), 0)
        self.assertEqual(int(vis_info["last_visible_iter"][0].item()), 12)
        self.assertEqual(int(vis_info["observation_steps"][0].item()), 3)

        # Gaussian 2: visible only on iter 11
        self.assertEqual(int(grad_info["grad_count"][2].item()), 1)
        self.assertAlmostEqual(float(grad_info["gradient_score"][2].item()), 6e-4, places=9)
        self.assertAlmostEqual(float(opa_info["average_opacity"][2].item()), 0.500, places=9)
        self.assertEqual(int(vis_info["visibility_count"][2].item()), 1)
        self.assertEqual(int(vis_info["consecutive_invisible_steps"][2].item()), 1)
        self.assertEqual(int(vis_info["last_visible_iter"][2].item()), 11)
        self.assertEqual(int(vis_info["observation_steps"][2].item()), 3)

        # Gaussian 3: never observed -> NaN & invalid (NEVER zero!)
        self.assertEqual(int(grad_info["grad_count"][3].item()), 0)
        self.assertEqual(int(opa_info["opacity_count"][3].item()), 0)
        self.assertEqual(int(vis_info["visibility_count"][3].item()), 0)
        self.assertEqual(int(vis_info["last_visible_iter"][3].item()), -1)
        self.assertEqual(int(vis_info["consecutive_invisible_steps"][3].item()), 3)
        self.assertEqual(int(vis_info["observation_steps"][3].item()), 3)
        self.assertTrue(bool(vis_info["never_visible_mask"][3].item()))
        self.assertTrue(bool(torch.isnan(opa_info["average_opacity"][3]).item()))
        self.assertFalse(bool(opa_info["valid_mask"][3].item()))
        self.assertTrue(bool(opa_info["unobserved_mask"][3].item()))
        self.assertTrue(bool(torch.isnan(grad_info["gradient_score"][3]).item()))
        self.assertFalse(bool(grad_info["valid_mask"][3].item()))

    def test_index_consistency_all_six_scenarios(self) -> None:
        model = self._build_model(num_points=5, seed=202)
        dev = model.device

        # 1. All Gaussians visible
        pkg_all = make_synthetic_render_pkg(
            rendered_idx=[0, 1, 2, 3, 4],
            vis_mask=[True] * 5,
            grad_xy=[(1e-3, 0.0)] * 5,
            opacities=[0.1, 0.2, 0.3, 0.4, 0.5],
            device=dev,
        )
        model.update_gaussian_statistics(pkg_all, iteration=1)
        self.assertTrue(torch.equal(model.visibility_count[:, 0], torch.ones(5, dtype=torch.int64, device=dev)))

        # 2. Partial Gaussians visible (M < N and M_vis < M)
        pkg_part = make_synthetic_render_pkg(
            rendered_idx=[1, 3, 4],
            vis_mask=[True, False, True],
            grad_xy=[(2e-3, 0.0), (9.0, 9.0), (4e-3, 0.0)],
            opacities=[0.2, 0.9, 0.5],
            device=dev,
        )
        model.update_gaussian_statistics(pkg_part, iteration=2)
        self.assertEqual(model.visibility_count[:, 0].tolist(), [1, 2, 1, 1, 2])
        self.assertEqual(model.consecutive_invisible_steps[:, 0].tolist(), [1, 0, 1, 1, 0])

        # 3a. Zero visible (M > 0, all False)
        pkg_none_vis = make_synthetic_render_pkg(
            rendered_idx=[0, 2],
            vis_mask=[False, False],
            grad_xy=[(1.0, 1.0), (1.0, 1.0)],
            opacities=[0.5, 0.5],
            device=dev,
        )
        res_nv = model.update_gaussian_statistics(pkg_none_vis, iteration=3)
        self.assertFalse(res_nv["grad_updated"])
        self.assertFalse(res_nv["opacity_updated"])
        self.assertEqual(model.consecutive_invisible_steps[:, 0].tolist(), [2, 1, 2, 2, 1])

        # 3b. Zero rendered (M == 0)
        pkg_empty = make_synthetic_render_pkg([], [], [], [], device=dev)
        res_empty = model.update_gaussian_statistics(pkg_empty, iteration=4)
        self.assertEqual(res_empty["num_rendered"], 0)
        self.assertEqual(res_empty["num_visible"], 0)
        self.assertEqual(model.observation_steps[:, 0].tolist(), [4, 4, 4, 4, 4])

        # 4. Shuffled visible Gaussian order (and duplicate index rejection)
        pkg_shuf = make_synthetic_render_pkg(
            rendered_idx=[4, 0, 2],
            vis_mask=[True, True, False],
            grad_xy=[(3e-3, 0.0), (5e-3, 0.0), (8.0, 8.0)],
            opacities=[0.8, 0.9, 0.7],
            device=dev,
        )
        model.update_gaussian_statistics(pkg_shuf, iteration=5)
        self.assertAlmostEqual(float(model.grad_accum[0, 0].item()), 1e-3 + 5e-3, places=7)
        self.assertAlmostEqual(float(model.grad_accum[4, 0].item()), 1e-3 + 4e-3 + 3e-3, places=7)
        self.assertAlmostEqual(float(model.opacity_accum[0, 0].item()), 0.1 + 0.9, places=7)
        self.assertAlmostEqual(float(model.opacity_accum[4, 0].item()), 0.5 + 0.5 + 0.8, places=7)
        self.assertEqual(int(model.last_visible_iter[0, 0].item()), 5)
        self.assertEqual(int(model.last_visible_iter[4, 0].item()), 5)

        pkg_dup = make_synthetic_render_pkg(
            rendered_idx=[1, 1],
            vis_mask=[True, True],
            grad_xy=[(1e-3, 0.0), (1e-3, 0.0)],
            opacities=[0.1, 0.1],
            device=dev,
        )
        with self.assertRaisesRegex(ValueError, "Duplicate indices"):
            model.update_gaussian_statistics(pkg_dup, iteration=6)

        # 5. Append Gaussians -> verify new point initialization and subsequent accumulation
        model.current_iteration = 6
        model.append_gaussians(
            torch.randn((2, 3), dtype=torch.float32, device=dev),
            torch.randn((2, 8), dtype=torch.float32, device=dev),
            torch.zeros((2, 3), dtype=torch.float32, device=dev),
        )
        self.assertEqual(model.num_gaussians, 7)
        self.assertEqual(model.last_visible_iter[5:, 0].tolist(), [-1, -1])
        self.assertEqual(model.created_iter[5:, 0].tolist(), [6, 6])
        self.assertEqual(model.observation_steps[5:, 0].tolist(), [0, 0])

        pkg_new = make_synthetic_render_pkg(
            rendered_idx=[6, 5],
            vis_mask=[True, False],
            grad_xy=[(2e-4, 0.0), (1.0, 1.0)],
            opacities=[0.4, 0.1],
            device=dev,
        )
        model.update_gaussian_statistics(pkg_new, iteration=7)
        self.assertEqual(int(model.last_visible_iter[6, 0].item()), 7)
        self.assertEqual(int(model.last_visible_iter[5, 0].item()), -1)
        self.assertAlmostEqual(float(model.grad_accum[6, 0].item()), 2e-4, places=8)

        # 6. Prune Gaussians -> verify surviving IDs keep stats aligned and update cleanly
        keep_mask = torch.tensor([True, False, True, False, True, True, True], dtype=torch.bool, device=dev)
        expected_g6_accum = float(model.grad_accum[6, 0].item())
        model.prune_gaussians(keep_mask=keep_mask)
        self.assertEqual(model.gaussian_id.tolist(), [0, 2, 4, 5, 6])
        row_6 = int(model.get_row_indices_by_ids([6]).item())
        self.assertAlmostEqual(float(model.grad_accum[row_6, 0].item()), expected_g6_accum, places=8)
        pkg_post_prune = make_synthetic_render_pkg(
            rendered_idx=[row_6],
            vis_mask=[True],
            grad_xy=[(4e-4, 0.0)],
            opacities=[0.6],
            device=dev,
        )
        model.update_gaussian_statistics(pkg_post_prune, iteration=8)
        self.assertAlmostEqual(float(model.grad_accum[row_6, 0].item()), 6e-4, places=8)
        self.assertAlmostEqual(float(model.opacity_accum[row_6, 0].item()), 1.0, places=7)

    def test_window_lifecycle_reset_and_checkpoint_roundtrip(self) -> None:
        model = self._build_model(num_points=4, seed=203)
        dev = model.device

        # Missing retain_grad=True raises explicit RuntimeError
        vs_no_grad = torch.zeros((4, 3), dtype=torch.float32, device=dev, requires_grad=True)
        bad_pkg = {
            "viewspace_points": vs_no_grad,
            "rendered_to_abstract_idx": torch.arange(4, dtype=torch.int64, device=dev),
            "visibility_filter": torch.ones(4, dtype=torch.bool, device=dev),
            "opacity": torch.full((4, 1), 0.2, dtype=torch.float32, device=dev),
        }
        with self.assertRaisesRegex(RuntimeError, "retain_grad=True"):
            model.update_gaussian_statistics(bad_pkg, iteration=1)

        # Reset bad_pkg side effects on observation_steps by re-initializing clean state
        model.init_adc_state(4, created_iter=0)
        for it in (1, 2, 3):
            pkg = make_synthetic_render_pkg(
                rendered_idx=[0, 1, 2],
                vis_mask=[True, True, False],
                grad_xy=[(1e-4, 0.0), (2e-4, 0.0), (0.0, 0.0)],
                opacities=[0.1, 0.2, 0.3],
                device=dev,
            )
            model.update_gaussian_statistics(pkg, iteration=it)

        # Ensure buffers do not hold autograd graphs
        for buf_name, _, _ in SmolGaussianModel.ADC_BUFFER_SPECS:
            buf = getattr(model, buf_name)
            self.assertFalse(buf.requires_grad)
            self.assertIsNone(buf.grad_fn)

        # Save & restore dynamic checkpoint with all 9 ADC buffers
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "adc_stats_ckpt.pth")
            model.save_checkpoint(ckpt_path, iteration=3)
            restored = SmolGaussianModel(feat_dim=8, device=self.device)
            restored.load_checkpoint(ckpt_path)
            for buf_name, _, _ in SmolGaussianModel.ADC_BUFFER_SPECS:
                self.assertTrue(torch.equal(getattr(restored, buf_name), getattr(model, buf_name)))

        # Reset window accumulators and verify persistent lifecycle fields survive
        model.reset_adc_window_statistics()
        self.assertTrue(torch.equal(model.grad_accum, torch.zeros_like(model.grad_accum)))
        self.assertTrue(torch.equal(model.grad_count, torch.zeros_like(model.grad_count)))
        self.assertTrue(torch.equal(model.opacity_accum, torch.zeros_like(model.opacity_accum)))
        self.assertTrue(torch.equal(model.opacity_count, torch.zeros_like(model.opacity_count)))
        self.assertTrue(torch.equal(model.visibility_count, torch.zeros_like(model.visibility_count)))
        self.assertEqual(model.observation_steps[:, 0].tolist(), [3, 3, 3, 3])
        self.assertEqual(model.consecutive_invisible_steps[:, 0].tolist(), [0, 0, 3, 3])
        self.assertEqual(model.last_visible_iter[:, 0].tolist(), [3, 3, -1, -1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for render_smol test")
    def test_real_render_smol_prefilter_parity_and_grad_spaces(self) -> None:
        cam = make_camera(device=self.device)
        bg = torch.zeros(3, dtype=torch.float32, device=self.device)
        gt = cam.original_image.cuda()

        # Run identical initial models under use_prefilter=False vs True
        m_full = self._build_model(num_points=48, seed=204)
        m_pre = self._build_model(num_points=48, seed=204)
        m_world = self._build_model(num_points=48, seed=204)

        for m, prefilter, gspace in (
            (m_full, False, "viewspace"),
            (m_pre, True, "viewspace"),
            (m_world, True, "world"),
        ):
            m.update_learning_rate(1)
            pkg = render_smol(cam, m, self.pipe_args, bg, use_prefilter=prefilter, retain_grad=True)
            loss = 0.8 * l1_loss(pkg["render"], gt) + 0.2 * (1.0 - ssim(pkg["render"], gt))
            loss.backward()
            m.update_gaussian_statistics(pkg, iteration=1, grad_space=gspace)
            m.optimizer.step()
            m.optimizer.zero_grad(set_to_none=True)
            self.assertEqual(m.num_gaussians, 48)

        # Prefilter False and True must yield identical visible set, opacities, and viewspace grads
        self.assertTrue(torch.equal(m_full.visibility_count, m_pre.visibility_count))
        self.assertTrue(torch.allclose(m_full.opacity_accum, m_pre.opacity_accum, atol=1e-6))
        self.assertTrue(torch.allclose(m_full.grad_accum, m_pre.grad_accum, atol=1e-6))
        self.assertTrue(torch.equal(m_full.last_visible_iter, m_pre.last_visible_iter))

        # World grad space must also accumulate finite non-zero gradients on visible Gaussians
        self.assertTrue(torch.equal(m_world.visibility_count, m_pre.visibility_count))
        self.assertGreater(float(m_world.grad_accum.sum().item()), 0.0)
        summary = m_pre.summarize_adc_statistics(min_opacity_observations=1)
        self.assertEqual(summary["num_gaussians"], 48)
        self.assertGreater(summary["gradient"]["count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
