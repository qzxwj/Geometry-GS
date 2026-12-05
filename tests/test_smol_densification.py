"""Unit and integration tests for Step 5.5 Smol-GS gradient-based densification."""

from __future__ import annotations

import argparse
import os
import sys
import unittest
import warnings

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_smol
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.general_utils import build_rotation
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import l1_loss
from utils.smol_adc import (
    SmolDensificationConfig,
    decode_parent_render_attributes,
    densify_gaussians,
    quaternion_to_rotation_matrix,
    sample_new_centers_from_covariance,
    select_densification_parents,
)


def _make_camera(width: int = 64, height: int = 64, device: str = "cuda") -> Camera:
    rot = np.eye(3, dtype=np.float32)
    trans = np.array([0.0, 0.0, 4.0], dtype=np.float32)
    image = torch.full((3, height, width), 0.3, dtype=torch.float32)
    return Camera(
        colmap_id=0,
        R=rot,
        T=trans,
        FoVx=0.9,
        FoVy=0.9,
        image=image,
        gt_alpha_mask=None,
        image_name="test_cam",
        uid=0,
        data_device=device,
    )


def _make_pipe() -> PipelineParams:
    parser = argparse.ArgumentParser()
    return PipelineParams(parser).extract(argparse.Namespace())


def _make_opt_args() -> OptimizationParams:
    parser = argparse.ArgumentParser()
    return OptimizationParams(parser).extract(argparse.Namespace())


class TestSmolDensificationSampling(unittest.TestCase):
    """Tests A-F covering covariance sampling, rotation, seeding, and inheritance."""

    def test_a_isotropic_covariance_sampling(self) -> None:
        n_samples = 60000
        xyz_parent = torch.tensor([[1.2, -0.5, 2.4]], dtype=torch.float32).repeat(n_samples, 1)
        scale = torch.tensor([[0.3, 0.3, 0.3]], dtype=torch.float32).repeat(n_samples, 1)
        rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(n_samples, 1)

        gen = torch.Generator(device="cpu").manual_seed(101)
        xyz_new, offset = sample_new_centers_from_covariance(xyz_parent, scale, rot, generator=gen)

        empirical_mean = xyz_new.mean(dim=0)
        empirical_cov = torch.cov(offset.T)
        expected_cov = torch.diag(torch.tensor([0.09, 0.09, 0.09], dtype=torch.float32))

        self.assertTrue(torch.allclose(empirical_mean, xyz_parent[0], atol=0.01))
        self.assertTrue(torch.allclose(empirical_cov, expected_cov, atol=0.008))

    def test_b_anisotropic_covariance_and_scale_distinction(self) -> None:
        n_samples = 60000
        xyz_parent = torch.zeros((n_samples, 3), dtype=torch.float32)
        predicted_scale = torch.tensor([[0.1, 0.4, 0.9]], dtype=torch.float32).repeat(n_samples, 1)
        rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(n_samples, 1)

        gen = torch.Generator(device="cpu").manual_seed(202)
        _, offset = sample_new_centers_from_covariance(xyz_parent, predicted_scale, rot, generator=gen)

        empirical_cov = torch.cov(offset.T)
        expected_cov = torch.diag(torch.tensor([0.01, 0.16, 0.81], dtype=torch.float32))
        self.assertTrue(torch.allclose(empirical_cov, expected_cov, atol=0.015))
        # Ensure variance ratio along z vs x reflects predicted_scale^2 (0.81 / 0.01 = 81).
        self.assertGreater(empirical_cov[2, 2].item() / empirical_cov[0, 0].item(), 60.0)

    def test_c_rotated_covariance_and_quaternion_equivalence(self) -> None:
        n_samples = 60000
        xyz_parent = torch.tensor([[-0.4, 0.8, 1.5]], dtype=torch.float32).repeat(n_samples, 1)
        predicted_scale = torch.tensor([[0.15, 0.45, 0.85]], dtype=torch.float32).repeat(n_samples, 1)
        raw_q = torch.tensor([[0.7, -0.3, 0.5, 0.4]], dtype=torch.float32)

        rot_cpu = quaternion_to_rotation_matrix(raw_q)[0]
        eye = torch.eye(3, dtype=torch.float32)
        self.assertTrue(torch.allclose(rot_cpu.T @ rot_cpu, eye, atol=1e-5))
        self.assertAlmostEqual(float(torch.det(rot_cpu).item()), 1.0, places=5)

        if torch.cuda.is_available():
            q_cuda = raw_q.cuda()
            rot_adc_cuda = quaternion_to_rotation_matrix(q_cuda)[0]
            rot_ref_cuda = build_rotation(q_cuda)[0]
            self.assertTrue(torch.allclose(rot_adc_cuda, rot_ref_cuda, atol=1e-6))

        gen = torch.Generator(device="cpu").manual_seed(303)
        xyz_new, offset = sample_new_centers_from_covariance(
            xyz_parent,
            predicted_scale,
            raw_q.repeat(n_samples, 1),
            generator=gen,
        )

        empirical_cov = torch.cov(offset.T)
        diag_s2 = torch.diag(predicted_scale[0] ** 2)
        expected_cov = rot_cpu @ diag_s2 @ rot_cpu.T
        local_cov = rot_cpu.T @ empirical_cov @ rot_cpu

        self.assertTrue(torch.allclose(xyz_new.mean(dim=0), xyz_parent[0], atol=0.015))
        self.assertTrue(torch.allclose(empirical_cov, expected_cov, atol=0.018))
        self.assertTrue(torch.allclose(local_cov, diag_s2, atol=0.018))

    def test_d_reproducible_seed(self) -> None:
        xyz = torch.randn((16, 3), dtype=torch.float32)
        scale = torch.full((16, 3), 0.25, dtype=torch.float32)
        rot = torch.tensor([[1.0, 0.2, -0.1, 0.3]], dtype=torch.float32).repeat(16, 1)

        g1 = torch.Generator(device="cpu").manual_seed(777)
        g2 = torch.Generator(device="cpu").manual_seed(777)
        g3 = torch.Generator(device="cpu").manual_seed(778)

        x1, off1 = sample_new_centers_from_covariance(xyz, scale, rot, generator=g1)
        x2, off2 = sample_new_centers_from_covariance(xyz, scale, rot, generator=g2)
        x3, _ = sample_new_centers_from_covariance(xyz, scale, rot, generator=g3)

        self.assertTrue(torch.equal(x1, x2))
        self.assertTrue(torch.equal(off1, off2))
        self.assertFalse(torch.allclose(x1, x3))

    def test_e_and_f_empty_and_validation_edges(self) -> None:
        empty_xyz = torch.empty((0, 3), dtype=torch.float32)
        empty_scale = torch.empty((0, 3), dtype=torch.float32)
        empty_rot = torch.empty((0, 4), dtype=torch.float32)

        x_out, off_out = sample_new_centers_from_covariance(empty_xyz, empty_scale, empty_rot)
        self.assertEqual(tuple(x_out.shape), (0, 3))
        self.assertEqual(tuple(off_out.shape), (0, 3))
        self.assertEqual(tuple(quaternion_to_rotation_matrix(empty_rot).shape), (0, 3, 3))

        with self.assertRaises(ValueError):
            sample_new_centers_from_covariance(
                torch.zeros((2, 3)),
                torch.tensor([[0.1, 0.0, 0.2], [0.1, 0.1, 0.1]]),
                torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
            )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SmolGaussianModel integration test")
class TestSmolDensificationIntegration(unittest.TestCase):
    """Integration tests covering parent selection, decoding, Adam state, AABB/PE, and training."""

    def _build_five_gaussian_model(
        self,
        positional_encoding: str = "octree",
    ) -> tuple[SmolGaussianModel, Camera, PipelineParams]:
        torch.manual_seed(1234)
        # Put Gaussians 0..3 inside camera frustum (cam at z=-4 looking +z),
        # and Gaussian 4 far behind camera (off-frustum).
        points = np.array(
            [
                [-0.3, -0.2, 0.0],
                [0.2, -0.1, 0.2],
                [0.0, 0.3, -0.2],
                [0.4, 0.2, 0.1],
                [5.0, 5.0, -50.0],
            ],
            dtype=np.float32,
        )
        colors = np.full((5, 3), 0.5, dtype=np.float32)
        normals = np.zeros((5, 3), dtype=np.float32)
        pcd = BasicPointCloud(points=points, colors=colors, normals=normals)

        model = SmolGaussianModel(
            feat_dim=8,
            octree_depth=8,
            positional_encoding=positional_encoding,
            aabb_update_mode="dynamic",
            device="cuda",
        )
        gen = torch.Generator(device="cuda").manual_seed(5678)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0, generator=gen)
        model.training_setup(_make_opt_args())

        cam = _make_camera(width=64, height=64, device="cuda")
        pipe = _make_pipe()

        # Run 2 real training steps to initialize Adam momentum buffers for Gaussians and MLPs.
        bg = torch.zeros((3,), device="cuda", dtype=torch.float32)
        for step_idx in range(2):
            pkg = render_smol(cam, model, pipe, bg, use_prefilter=True, retain_grad=True)
            loss = l1_loss(pkg["render"], cam.original_image)
            loss.backward()
            model.update_gaussian_statistics(pkg, iteration=step_idx)
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

        # Reset stats and inject controlled gradient accumulation to test exact threshold selection:
        # 0 (A): 1e-4 (<2e-4), 1 (B): 3e-4 (>2e-4), 2 (C): 5e-4 (>2e-4),
        # 3 (D): unobserved (grad_count=0), 4 (E): off-frustum 4e-4 (>2e-4).
        model.reset_adc_window_statistics(reset_grad=True, reset_opacity=False, reset_visibility_window=False)
        with torch.no_grad():
            model.grad_accum.copy_(
                torch.tensor([[2e-4], [6e-4], [1e-3], [9e-4], [8e-4]], device="cuda", dtype=torch.float32)
            )
            model.grad_count.copy_(
                torch.tensor([[2], [2], [2], [0], [2]], device="cuda", dtype=torch.int64)
            )
        return model, cam, pipe

    def test_selection_decoding_state_aabb_and_training_continuation(self) -> None:
        model, cam, pipe = self._build_five_gaussian_model(positional_encoding="octree")

        # 1. Selection & safety cap checks.
        sel_default = select_densification_parents(model, gradient_threshold=2e-4, min_grad_observations=1)
        self.assertEqual(sel_default["selected_indices"].tolist(), [1, 2, 4])
        self.assertFalse(sel_default["safety_cap_triggered"])
        self.assertTrue(bool(sel_default["unobserved_mask"][3].item()))

        # Require >= 3 observations -> none satisfy since grad_count is at most 2.
        sel_min_obs = select_densification_parents(model, gradient_threshold=2e-4, min_grad_observations=3)
        self.assertEqual(sel_min_obs["selected_count"], 0)

        # Safety cap warning check (cap=1 selects highest score C=2).
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sel_capped = select_densification_parents(
                model,
                gradient_threshold=2e-4,
                min_grad_observations=1,
                max_new_gaussians=1,
            )
        self.assertTrue(sel_capped["safety_cap_triggered"])
        self.assertEqual(sel_capped["selected_indices"].tolist(), [2])
        self.assertTrue(any("safety cap" in str(w.message).lower() for w in caught))

        # 2. Verify off-frustum parent E (index 4) decodes with global octree code accurately.
        decoded_e = decode_parent_render_attributes(model, torch.tensor([4], device="cuda"), cam)
        all_octree_codes = model.compute_octree_positional_code()
        self.assertTrue(torch.equal(decoded_e["octree_code"][0], all_octree_codes[4]))
        self.assertTrue(torch.all(decoded_e["predicted_scale"] > 0.0))

        # Snapshot pre-densification parameters, optimizer states, MLPs, and Morton codes.
        old_xyz = model._xyz.detach().clone()
        old_feat = model._feature.detach().clone()
        old_sc = model._scaling_controller.detach().clone()
        old_ids = model.gaussian_id.detach().clone()
        old_opacity_accum = model.opacity_accum.detach().clone()
        old_opacity_count = model.opacity_count.detach().clone()

        param_state_snap = {}
        for p_attr in ("_xyz", "_feature", "_scaling_controller"):
            param = getattr(model, p_attr)
            st = model.optimizer.state[param]
            param_state_snap[p_attr] = {
                "exp_avg": st["exp_avg"].detach().clone(),
                "exp_avg_sq": st["exp_avg_sq"].detach().clone(),
                "step": st["step"].detach().clone() if torch.is_tensor(st["step"]) else st["step"],
            }

        mlp_params_before = [p.detach().clone() for p in model.attribute_decoder.parameters()]
        mlp_states_before = {
            idx: {
                k: v.detach().clone() if torch.is_tensor(v) else v
                for k, v in model.optimizer.state[p].items()
            }
            for idx, p in enumerate(model.attribute_decoder.parameters())
            if p in model.optimizer.state
        }

        # Boost parent scale slightly for clear sampling spread & possible AABB expansion,
        # OR verify octree code refresh directly by making parent B/E scale moderately large.
        with torch.no_grad():
            model._scaling_controller[4] = torch.tensor([0.5, 0.5, 0.5], device="cuda")

        # Refresh old_sc snapshot after intentionally adjusting parent 4's scaling_controller.
        old_sc = model._scaling_controller.detach().clone()
        for p_attr in ("_xyz", "_feature", "_scaling_controller"):
            param = getattr(model, p_attr)
            st = model.optimizer.state[param]
            param_state_snap[p_attr] = {
                "exp_avg": st["exp_avg"].detach().clone(),
                "exp_avg_sq": st["exp_avg_sq"].detach().clone(),
                "step": st["step"].detach().clone() if torch.is_tensor(st["step"]) else st["step"],
            }

        # Recompute decoded attributes to verify sampling uses predicted_scale rather than raw scaling_controller.
        parent_indices_expected = torch.tensor([1, 2, 4], device="cuda", dtype=torch.long)
        decoded_parents = decode_parent_render_attributes(model, parent_indices_expected, cam)

        # 3. Execute densify_gaussians with deterministic generator.
        gen = torch.Generator(device="cuda").manual_seed(2026)
        densify_out = densify_gaussians(
            model=model,
            viewpoint_camera=cam,
            config=SmolDensificationConfig(gradient_threshold=2e-4, min_grad_observations=1),
            generator=gen,
            reset_grad_stats=True,
        )

        self.assertFalse(densify_out["is_noop"])
        self.assertEqual(densify_out["num_before"], 5)
        self.assertEqual(densify_out["num_after"], 8)
        self.assertEqual(densify_out["num_added"], 3)
        self.assertEqual(densify_out["parent_indices"].tolist(), [1, 2, 4])
        self.assertEqual(densify_out["parent_gaussian_ids"].tolist(), old_ids[[1, 2, 4]].tolist())
        self.assertEqual(densify_out["new_gaussian_ids"].tolist(), [5, 6, 7])
        self.assertEqual(model.num_gaussians, 8)

        # Parent parameters and scaling controllers must remain completely unmodified (no shrink).
        self.assertTrue(torch.equal(model._xyz[:5], old_xyz))
        self.assertTrue(torch.equal(model._feature[:5], old_feat))
        self.assertTrue(torch.equal(model._scaling_controller[:5], old_sc))

        # Child Gaussians inherit parent feature and log-space scaling_controller directly.
        self.assertTrue(torch.equal(model._feature[5:], old_feat[[1, 2, 4]]))
        self.assertTrue(torch.equal(model._scaling_controller[5:], old_sc[[1, 2, 4]]))

        # Verify Adam states for old Gaussians preserved, new Gaussians zero-initialized, MLPs untouched.
        for p_attr in ("_xyz", "_feature", "_scaling_controller"):
            param = getattr(model, p_attr)
            st = model.optimizer.state[param]
            self.assertEqual(st["exp_avg"].shape[0], 8)
            self.assertEqual(st["exp_avg_sq"].shape[0], 8)
            self.assertTrue(torch.equal(st["exp_avg"][:5], param_state_snap[p_attr]["exp_avg"]))
            self.assertTrue(torch.equal(st["exp_avg_sq"][:5], param_state_snap[p_attr]["exp_avg_sq"]))
            self.assertEqual(torch.count_nonzero(st["exp_avg"][5:]).item(), 0)
            self.assertEqual(torch.count_nonzero(st["exp_avg_sq"][5:]).item(), 0)
            if torch.is_tensor(st["step"]):
                self.assertTrue(torch.equal(st["step"], param_state_snap[p_attr]["step"]))

        for before_p, after_p in zip(mlp_params_before, model.attribute_decoder.parameters()):
            self.assertTrue(torch.equal(before_p, after_p))
        for idx, p in enumerate(model.attribute_decoder.parameters()):
            if idx in mlp_states_before:
                for k, before_v in mlp_states_before[idx].items():
                    after_v = model.optimizer.state[p][k]
                    if torch.is_tensor(before_v):
                        self.assertTrue(torch.equal(before_v, after_v))
                    else:
                        self.assertEqual(before_v, after_v)

        # Verify grad stats reset while opacity buffers remain intact for old Gaussians.
        self.assertEqual(torch.count_nonzero(model.grad_count).item(), 0)
        self.assertEqual(torch.count_nonzero(model.grad_accum).item(), 0)
        self.assertTrue(torch.equal(model.opacity_accum[:5], old_opacity_accum))
        self.assertTrue(torch.equal(model.opacity_count[:5], old_opacity_count))

        # Verify no coordinate quantization/dedup took place (distances are continuous non-zero offsets).
        self.assertGreater(densify_out["offset_norm_mean"], 0.0)
        self.assertGreater(decoded_parents["predicted_scale"].mean().item(), 0.0)

        # Verify global AABB and Morton code compatibility: if child expanded AABB, old Gaussians'
        # octree codes automatically recompute cleanly without shape/bounds error.
        validation = model.validate_dynamic_state(check_optimizer=True)
        self.assertEqual(validation["num_gaussians"], 8)
        self.assertEqual(validation["next_gaussian_id"], 8)
        new_octree_codes = model.compute_octree_positional_code()
        self.assertEqual(tuple(new_octree_codes.shape), (8, model.octree_depth * 3))
        if densify_out["aabb_changed"]:
            # With dynamic AABB growth, at least one existing Gaussian's octree code shifts.
            self.assertFalse(torch.equal(new_octree_codes[:5], all_octree_codes))

        # 4. Run post-densification training steps on N=8 and assert gradients flow to new Gaussians.
        bg = torch.zeros((3,), device="cuda", dtype=torch.float32)
        xyz_before_train = model._xyz.detach().clone()
        for step_idx in range(2, 5):
            pkg = render_smol(cam, model, pipe, bg, use_prefilter=True, retain_grad=True)
            loss = l1_loss(pkg["render"], cam.original_image)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            model.update_gaussian_statistics(pkg, iteration=step_idx)
            self.assertIsNotNone(model._xyz.grad)
            self.assertTrue(torch.isfinite(model._xyz.grad).all().item())
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

        # Visible children (5 and 6) should have moved during training.
        self.assertFalse(torch.allclose(model._xyz[5:7], xyz_before_train[5:7]))

        # Calling densify again immediately with 0 above-threshold grads should safely no-op.
        model.reset_adc_window_statistics(reset_grad=True)
        noop_out = densify_gaussians(model, cam, SmolDensificationConfig(gradient_threshold=2e-4))
        self.assertTrue(noop_out["is_noop"])
        self.assertEqual(noop_out["num_added"], 0)
        self.assertEqual(model.num_gaussians, 8)

    def test_zero_placeholder_mode_densification(self) -> None:
        model, cam, pipe = self._build_five_gaussian_model(positional_encoding="none")
        gen = torch.Generator(device="cuda").manual_seed(99)
        out = densify_gaussians(
            model=model,
            viewpoint_camera=cam,
            config=SmolDensificationConfig(gradient_threshold=2e-4),
            generator=gen,
        )
        self.assertEqual(out["num_added"], 3)
        self.assertEqual(model.num_gaussians, 8)
        bg = torch.zeros((3,), device="cuda", dtype=torch.float32)
        pkg = render_smol(cam, model, pipe, bg, use_prefilter=True)
        loss = l1_loss(pkg["render"], cam.original_image)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)


if __name__ == "__main__":
    unittest.main()
