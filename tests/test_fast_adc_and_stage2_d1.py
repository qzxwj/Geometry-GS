"""Unit tests for 3DGS clone/split ADC (preserving large background splats) and sparse depth_var."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from scene.dataset_readers import BasicPointCloud
from scene.smol_gaussian_model import SmolGaussianModel
from utils.smol_adc import (
    SmolDensificationConfig,
    SmolPruningConfig,
    densify_and_prune_gaussians,
    select_pruning_candidates,
)
from utils.smol_depth_compactness import SmolDepthCompactnessConfig


class _DummyCam:
    def __init__(self, device: torch.device) -> None:
        self.camera_center = torch.tensor([0.0, 0.0, 5.0], dtype=torch.float32, device=device)


class TestFastADCAndSparseDepthVar(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(0)

    def _make_model(self, n: int = 8) -> SmolGaussianModel:
        model = SmolGaussianModel(
            feat_dim=8,
            use_mlp_scaling=False,
            use_explicit_rotation=True,
            rotation_param_mode="quat",
            scale_param_mode="unordered_log",
            device=self.device,
        )
        pts = np.random.RandomState(0).randn(n, 3).astype(np.float32) * 0.5
        cols = np.random.RandomState(1).rand(n, 3).astype(np.float32)
        model.create_from_pcd(
            BasicPointCloud(points=pts, colors=cols, normals=np.zeros_like(pts)),
            spatial_lr_scale=1.0,
        )
        opt = type(
            "Opt",
            (),
            {
                "position_lr_init": 1.6e-4,
                "position_lr_final": 1.6e-6,
                "position_lr_delay_mult": 0.01,
                "position_lr_max_steps": 30000,
                "feature_lr": 0.0025,
                "scaling_lr": 0.005,
                "rotation_lr": 0.001,
            },
        )()
        model.training_setup(opt)
        return model

    def test_3dgs_clone_and_split_preserves_large_low_grad_background_splats(self) -> None:
        # scene_extent = 10.0, percent_dense = 0.01 -> split_thresh = 0.1
        # Indices 0..2: small high-grad (scale=0.05 -> clone)
        # Indices 3..4: large high-grad (scale=0.30 -> split into 4 children with scale/1.6, remove 2 parents)
        # Index 5: very large low-grad background/wall splat (scale=5.0 -> MUST NOT be hard-pruned!)
        # Indices 6..7: small low-grad (untouched)
        model = self._make_model(n=8)
        with torch.no_grad():
            log_s = torch.full((8, 3), math.log(0.05), device=self.device)
            log_s[3:5] = math.log(0.30)
            log_s[5] = math.log(5.0)
            model._scaling_controller.copy_(log_s)
            model.grad_accum.zero_()
            model.grad_count.zero_()
            model.grad_accum[:5, 0] = 1e-2
            model.grad_count[:5, 0] = 1
            model.grad_accum[5:, 0] = 1e-6
            model.grad_count[5:, 0] = 1
            model.opacity_accum[:, 0] = 5.0
            model.opacity_count[:, 0] = 10
            model.observation_steps.fill_(10)
            model.consecutive_invisible_steps.zero_()

        d_cfg = SmolDensificationConfig(
            gradient_threshold=2e-4,
            min_grad_observations=1,
            percent_dense=0.01,
            scene_extent=10.0,
            split_num_children=2,
            split_scale_factor=1.6,
        )
        p_cfg = SmolPruningConfig(opacity_threshold=0.005)

        sel = select_pruning_candidates(model, config=p_cfg, completed_step=6000)
        self.assertEqual(sel["unique_prune_count"], 0)

        res = densify_and_prune_gaussians(
            model=model,
            viewpoint_camera=_DummyCam(self.device),
            densify_config=d_cfg,
            prune_config=p_cfg,
            completed_step=6000,
        )
        # Total N = 8 - 2 (split parents) + 3 (clone) + 4 (split children) = 13
        self.assertEqual(res["num_cloned"], 3)
        self.assertEqual(res["num_split_parents"], 2)
        self.assertEqual(res["num_split_children"], 4)
        self.assertEqual(res["num_added"], 7)
        self.assertEqual(res["num_pruned"], 2)
        self.assertEqual(res["num_after"], 13)
        self.assertEqual(model.num_gaussians, 13)
        model.verify_optimizer_registration()

        # Verify large background splat survived intact
        s_max = torch.exp(model._scaling_controller.detach()).max(dim=-1).values
        self.assertGreater(float(s_max.max().item()), 4.9)

        # Verify split children have exact scale / 1.6
        expected_split_log = math.log(0.30) - math.log(1.6)
        split_children_log = model._scaling_controller[-4:].detach()
        self.assertTrue(
            torch.allclose(
                split_children_log,
                torch.full_like(split_children_log, expected_split_log),
                atol=1e-5,
            )
        )

    def test_sparse_depth_var_interval_aligned_to_completed_step(self) -> None:
        cfg = SmolDepthCompactnessConfig(
            lambda_depth_var=0.004,
            start_step=15000,
            end_step=30000,
            ramp_steps=0,
            interval=4,
        )
        # completed_step = step + 1; triggers at completed_step = 15004, 15008, ..., 15100 (step=15099)
        self.assertEqual(cfg.effective_lambda(14999), 0.0)
        self.assertEqual(cfg.effective_lambda(15000), 0.0)  # completed=15001
        self.assertEqual(cfg.effective_lambda(15002), 0.0)  # completed=15003
        self.assertAlmostEqual(cfg.effective_lambda(15003), 0.004)  # completed=15004
        self.assertAlmostEqual(cfg.effective_lambda(15099), 0.004)  # completed=15100 (matches log_interval=50)
        self.assertEqual(cfg.effective_lambda(30000), 0.0)

    def test_split_max_sampling_scale_clamps_giant_background_offset(self) -> None:
        model = self._make_model(n=4)
        with torch.no_grad():
            model._xyz.zero_()
            model._scaling_controller.fill_(math.log(20.0))
            model.grad_accum[:, 0] = 1e-2
            model.grad_count[:, 0] = 1
            model.opacity_accum[:, 0] = 5.0
            model.opacity_count[:, 0] = 10
            model.observation_steps.fill_(10)
            model.consecutive_invisible_steps.zero_()

        d_cfg = SmolDensificationConfig(
            gradient_threshold=2e-4,
            min_grad_observations=1,
            max_sampling_scale=0.25 * 6.0,
            percent_dense=0.01,
            scene_extent=6.0,
            split_num_children=2,
            split_scale_factor=1.6,
        )
        p_cfg = SmolPruningConfig(opacity_threshold=0.005)
        res = densify_and_prune_gaussians(
            model=model,
            viewpoint_camera=_DummyCam(self.device),
            densify_config=d_cfg,
            prune_config=p_cfg,
            completed_step=2000,
        )
        self.assertEqual(res["num_split_parents"], 4)
        self.assertEqual(res["num_split_children"], 8)
        max_r = float(torch.linalg.norm(model._xyz.detach(), dim=-1).max().item())
        # With clamped sigma=1.5 instead of 20.0, children stay tightly bounded (< 10.0)
        self.assertLess(max_r, 10.0)


if __name__ == "__main__":
    unittest.main()
