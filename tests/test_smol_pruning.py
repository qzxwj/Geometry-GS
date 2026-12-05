"""Unit tests for Step 5.6 Smol-GS opacity and persistent invisibility pruning."""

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
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import l1_loss
from utils.smol_adc import (
    SmolDensificationConfig,
    SmolPruningConfig,
    densify_and_prune_gaussians,
    prune_gaussians_by_criteria,
    resolve_invisible_steps_threshold,
    select_pruning_candidates,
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
        image_name="prune_cam",
        uid=0,
        data_device=device,
    )


def _make_pipe() -> PipelineParams:
    parser = argparse.ArgumentParser()
    return PipelineParams(parser).extract(argparse.Namespace())


def _make_opt_args() -> OptimizationParams:
    parser = argparse.ArgumentParser()
    return OptimizationParams(parser).extract(argparse.Namespace())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SmolGaussianModel pruning tests")
class TestSmolPruning(unittest.TestCase):
    """Tests covering low-opacity pruning, persistent invisibility, edge cases, and combined ADC."""

    def _build_model(
        self,
        points: np.ndarray,
        positional_encoding: str = "octree",
        run_steps: int = 2,
    ) -> tuple[SmolGaussianModel, Camera, PipelineParams]:
        torch.manual_seed(2026)
        n = int(points.shape[0])
        pcd = BasicPointCloud(
            points=points.astype(np.float32),
            colors=np.full((n, 3), 0.5, dtype=np.float32),
            normals=np.zeros((n, 3), dtype=np.float32),
        )
        model = SmolGaussianModel(
            feat_dim=8,
            octree_depth=8,
            positional_encoding=positional_encoding,
            aabb_update_mode="dynamic",
            device="cuda",
        )
        gen = torch.Generator(device="cuda").manual_seed(77)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0, generator=gen)
        model.training_setup(_make_opt_args())

        cam = _make_camera(device="cuda")
        pipe = _make_pipe()
        bg = torch.zeros((3,), device="cuda", dtype=torch.float32)

        for step_idx in range(run_steps):
            pkg = render_smol(cam, model, pipe, bg, use_prefilter=True, retain_grad=True)
            loss = l1_loss(pkg["render"], cam.original_image)
            loss.backward()
            model.update_gaussian_statistics(pkg, iteration=step_idx)
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

        return model, cam, pipe

    def test_four_gaussian_reference_pruning_state_and_post_train(self) -> None:
        # Place A (far outlier), B, C, D; A will expand AABB so pruning A refreshes AABB & octree code.
        points = np.array(
            [
                [-12.0, -12.0, 0.0],  # 0 (A): low avg opacity 0.003, valid obs
                [0.1, -0.1, 0.0],     # 1 (B): avg opacity 0.008, visible
                [-0.2, 0.2, 0.1],     # 2 (C): avg opacity 0.02, consistently invisible
                [0.2, 0.1, -0.1],     # 3 (D): never observed (opacity_count=0), age < T_invis
            ],
            dtype=np.float32,
        )
        model, cam, pipe = self._build_model(points, positional_encoding="octree", run_steps=2)

        with torch.no_grad():
            model.opacity_accum.copy_(
                torch.tensor([[0.015], [0.040], [0.100], [0.000]], device="cuda", dtype=torch.float32)
            )
            model.opacity_count.copy_(
                torch.tensor([[5], [5], [5], [0]], device="cuda", dtype=torch.int64)
            )
            model.observation_steps.copy_(
                torch.tensor([[10], [10], [500], [10]], device="cuda", dtype=torch.int64)
            )
            model.consecutive_invisible_steps.copy_(
                torch.tensor([[0], [0], [500], [10]], device="cuda", dtype=torch.int64)
            )
            model.visibility_count.copy_(
                torch.tensor([[5], [5], [0], [0]], device="cuda", dtype=torch.int64)
            )

        cfg = SmolPruningConfig(
            opacity_threshold=0.005,
            min_opacity_observations=5,
            invisible_steps_threshold=500,
        )

        # Snapshots before pruning for B (idx 1) and D (idx 3), plus MLP weights & states.
        kept_indices = [1, 3]
        old_xyz_kept = model._xyz[kept_indices].detach().clone()
        old_feat_kept = model._feature[kept_indices].detach().clone()
        old_sc_kept = model._scaling_controller[kept_indices].detach().clone()
        old_ids_kept = model.gaussian_id[kept_indices].detach().clone()
        old_obs_steps_kept = model.observation_steps[kept_indices].detach().clone()
        old_invis_kept = model.consecutive_invisible_steps[kept_indices].detach().clone()
        codes_before = model.compute_octree_positional_code()

        adam_snap = {}
        for attr in ("_xyz", "_feature", "_scaling_controller"):
            param = getattr(model, attr)
            st = model.optimizer.state[param]
            adam_snap[attr] = {
                "exp_avg": st["exp_avg"][kept_indices].detach().clone(),
                "exp_avg_sq": st["exp_avg_sq"][kept_indices].detach().clone(),
                "step": st["step"].detach().clone() if torch.is_tensor(st["step"]) else st["step"],
            }

        mlp_params_before = [p.detach().clone() for p in model.attribute_decoder.parameters()]

        out = prune_gaussians_by_criteria(model, config=cfg)

        self.assertFalse(out["is_noop"])
        self.assertEqual(out["num_before"], 4)
        self.assertEqual(out["num_after"], 2)
        self.assertEqual(out["num_pruned"], 2)
        self.assertEqual(out["low_opacity_only_count"], 1)   # A
        self.assertEqual(out["invisible_only_count"], 1)     # C
        self.assertEqual(out["both_conditions_count"], 0)
        self.assertEqual(out["unique_prune_count"], 2)
        self.assertEqual(out["kept_gaussian_ids"].tolist(), old_ids_kept.tolist())
        self.assertEqual(out["removed_gaussian_ids"].tolist(), [0, 2])
        self.assertTrue(out["aabb_changed"])

        # Parameter and Adam state preservation for B and D.
        self.assertTrue(torch.equal(model._xyz.detach(), old_xyz_kept))
        self.assertTrue(torch.equal(model._feature.detach(), old_feat_kept))
        self.assertTrue(torch.equal(model._scaling_controller.detach(), old_sc_kept))
        self.assertTrue(torch.equal(model.observation_steps, old_obs_steps_kept))
        self.assertTrue(torch.equal(model.consecutive_invisible_steps, old_invis_kept))

        for attr in ("_xyz", "_feature", "_scaling_controller"):
            param = getattr(model, attr)
            st = model.optimizer.state[param]
            self.assertTrue(torch.equal(st["exp_avg"], adam_snap[attr]["exp_avg"]))
            self.assertTrue(torch.equal(st["exp_avg_sq"], adam_snap[attr]["exp_avg_sq"]))
            if torch.is_tensor(st["step"]):
                self.assertTrue(torch.equal(st["step"], adam_snap[attr]["step"]))

        # Shared MLPs untouched; window accumulators reset cleanly.
        for before_p, after_p in zip(mlp_params_before, model.attribute_decoder.parameters()):
            self.assertTrue(torch.equal(before_p, after_p))
        self.assertEqual(torch.count_nonzero(model.opacity_accum).item(), 0)
        self.assertEqual(torch.count_nonzero(model.opacity_count).item(), 0)
        self.assertEqual(torch.count_nonzero(model.visibility_count).item(), 0)

        # Morton codes update automatically after AABB shrink.
        codes_after = model.compute_octree_positional_code()
        self.assertEqual(tuple(codes_after.shape), (2, model.octree_depth * 3))
        self.assertFalse(torch.equal(codes_after, codes_before[kept_indices]))

        validation = model.validate_dynamic_state(check_optimizer=True)
        self.assertEqual(validation["num_gaussians"], 2)

        # Continue forward/backward/step after pruning.
        bg = torch.zeros((3,), device="cuda", dtype=torch.float32)
        pkg = render_smol(cam, model, pipe, bg, use_prefilter=True, retain_grad=False)
        loss = l1_loss(pkg["render"], cam.original_image)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

    def test_exact_threshold_overlap_and_noop_cases(self) -> None:
        points = np.array(
            [
                [-0.2, 0.0, 0.0],  # 0: average_opacity == 0.005 exact boundary -> KEEP
                [0.2, 0.0, 0.0],   # 1: both low_opacity (0.002) AND invisible -> count in both_conditions once
                [0.0, 0.2, 0.0],   # 2: valid high opacity (0.5), visible -> KEEP
                [0.0, -0.2, 0.0],  # 3: new Gaussian, 0 obs & age=1 -> KEEP
            ],
            dtype=np.float32,
        )
        model, _, _ = self._build_model(points, positional_encoding="none", run_steps=1)

        with torch.no_grad():
            model.opacity_accum.copy_(
                torch.tensor([[0.025], [0.010], [2.500], [0.000]], device="cuda", dtype=torch.float32)
            )
            model.opacity_count.copy_(
                torch.tensor([[5], [5], [5], [0]], device="cuda", dtype=torch.int64)
            )
            model.observation_steps.copy_(
                torch.tensor([[10], [500], [10], [1]], device="cuda", dtype=torch.int64)
            )
            model.consecutive_invisible_steps.copy_(
                torch.tensor([[0], [500], [0], [1]], device="cuda", dtype=torch.int64)
            )

        cfg = SmolPruningConfig(
            opacity_threshold=0.005,
            min_opacity_observations=5,
            invisible_steps_threshold=500,
        )
        sel = select_pruning_candidates(model, cfg)
        self.assertFalse(bool(sel["prune_mask"][0].item()))  # == 0.005 kept
        self.assertTrue(bool(sel["prune_mask"][1].item()))   # both conditions
        self.assertFalse(bool(sel["prune_mask"][2].item()))  # healthy
        self.assertFalse(bool(sel["prune_mask"][3].item()))  # protected new point
        self.assertEqual(sel["low_opacity_only_count"], 0)
        self.assertEqual(sel["invisible_only_count"], 0)
        self.assertEqual(sel["both_conditions_count"], 1)
        self.assertEqual(sel["unique_prune_count"], 1)

        out = prune_gaussians_by_criteria(model, cfg)
        self.assertEqual(out["num_pruned"], 1)
        self.assertEqual(out["kept_gaussian_ids"].tolist(), [0, 2, 3])

        # Second call immediately with zero prune candidates -> clean no-op.
        out_noop = prune_gaussians_by_criteria(model, cfg)
        self.assertTrue(out_noop["is_noop"])
        self.assertEqual(out_noop["num_pruned"], 0)
        self.assertEqual(out_noop["num_after"], 3)

    def test_all_pruned_fallback_and_strict_rejection(self) -> None:
        points = np.array([[0.0, 0.0, 0.0], [0.2, 0.2, 0.0], [-0.2, 0.2, 0.0]], dtype=np.float32)
        model, _, _ = self._build_model(points, positional_encoding="none", run_steps=1)

        with torch.no_grad():
            model.opacity_accum.copy_(torch.tensor([[0.005], [0.020], [0.010]], device="cuda"))
            model.opacity_count.copy_(torch.tensor([[5], [5], [5]], device="cuda"))
            model.observation_steps.copy_(torch.tensor([[10], [10], [10]], device="cuda"))
            model.consecutive_invisible_steps.zero_()

        strict_cfg = SmolPruningConfig(allow_empty_fallback=False)
        with self.assertRaises(ValueError):
            prune_gaussians_by_criteria(model, strict_cfg)
        self.assertEqual(model.num_gaussians, 3)

        safe_cfg = SmolPruningConfig(min_num_gaussians=1, allow_empty_fallback=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = prune_gaussians_by_criteria(model, safe_cfg)
        self.assertTrue(out["fallback_triggered"])
        self.assertEqual(out["num_after"], 1)
        # Highest average opacity Gaussian (idx 1 -> avg 0.004) rescued.
        self.assertEqual(out["kept_gaussian_ids"].tolist(), [1])
        self.assertTrue(any("safety guard" in str(w.message).lower() for w in caught))

    def test_new_gaussian_protection_and_combined_densify_prune_overlap(self) -> None:
        points = np.array(
            [
                [-0.2, 0.0, 0.0],  # 0: high grad (4e-4) AND low opacity (0.001) -> overlap: exclude parent & prune!
                [0.2, 0.0, 0.0],   # 1: high grad (4e-4) AND healthy opacity (0.2) -> parent spawns child!
                [0.0, 0.2, 0.0],   # 2: low grad (1e-4) AND invisible (500) -> prune!
                [0.0, -0.2, 0.0],  # 3: low grad (1e-4) AND healthy opacity (0.2) -> keep untouched!
            ],
            dtype=np.float32,
        )
        model, cam, _ = self._build_model(points, positional_encoding="octree", run_steps=2)

        with torch.no_grad():
            model.grad_accum.copy_(torch.tensor([[8e-4], [8e-4], [2e-4], [2e-4]], device="cuda"))
            model.grad_count.copy_(torch.tensor([[2], [2], [2], [2]], device="cuda"))
            model.opacity_accum.copy_(torch.tensor([[0.005], [1.0], [1.0], [1.0]], device="cuda"))
            model.opacity_count.copy_(torch.tensor([[5], [5], [5], [5]], device="cuda"))
            model.observation_steps.copy_(torch.tensor([[10], [10], [500], [10]], device="cuda"))
            model.consecutive_invisible_steps.copy_(torch.tensor([[0], [0], [500], [0]], device="cuda"))

        d_cfg = SmolDensificationConfig(gradient_threshold=2e-4, min_grad_observations=1)
        p_cfg = SmolPruningConfig(
            opacity_threshold=0.005,
            min_opacity_observations=5,
            invisible_steps_threshold=resolve_invisible_steps_threshold(10, min_steps=500),
        )
        gen = torch.Generator(device="cuda").manual_seed(99)
        res = densify_and_prune_gaussians(
            model=model,
            viewpoint_camera=cam,
            densify_config=d_cfg,
            prune_config=p_cfg,
            generator=gen,
        )

        self.assertEqual(res["num_before"], 4)
        self.assertEqual(res["num_pruned"], 2)          # removed IDs 0 and 2
        self.assertEqual(res["num_added"], 1)           # only ID 1 spawned ID 4
        self.assertEqual(res["num_after"], 3)           # remaining IDs: [1, 3, 4]
        self.assertEqual(res["overlap_excluded_count"], 1)
        self.assertEqual(model.gaussian_id.tolist(), [1, 3, 4])
        self.assertEqual(res["densify_stats"]["parent_gaussian_ids"].tolist(), [1])
        self.assertEqual(res["densify_stats"]["new_gaussian_ids"].tolist(), [4])

        # New child (index 2, ID 4) has zero ADC accumulators and is protected against immediate pruning.
        self.assertEqual(int(model.opacity_count[2, 0].item()), 0)
        self.assertEqual(int(model.observation_steps[2, 0].item()), 0)
        self.assertEqual(int(model.consecutive_invisible_steps[2, 0].item()), 0)
        follow_sel = select_pruning_candidates(model, p_cfg)
        self.assertEqual(follow_sel["unique_prune_count"], 0)
        self.assertEqual(model.validate_dynamic_state(check_optimizer=True)["num_gaussians"], 3)


if __name__ == "__main__":
    unittest.main()
