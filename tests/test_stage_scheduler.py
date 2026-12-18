"""Unit tests for the five-stage scheduler, boundaries, compression block, and LR schedule."""

from __future__ import annotations

import argparse
import math
import os
import sys
import unittest

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import OptimizationParams
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.stage_scheduler import (
    CompressionHooks,
    StageScheduleConfig,
    StageScheduler,
    TrainingStage,
)


def _make_opt_args() -> OptimizationParams:
    parser = argparse.ArgumentParser()
    return OptimizationParams(parser).extract(argparse.Namespace())


class TestStageSchedulerBoundaries(unittest.TestCase):
    """Boundary, ADC trigger, compression blocking, and exponential learning rate tests."""

    def test_all_required_global_step_boundaries(self) -> None:
        scheduler = StageScheduler(StageScheduleConfig())

        expected_cases = [
            (0, TrainingStage.WARMUP, False, False, False, False, False, False, 0.0, 0.0),
            (1, TrainingStage.WARMUP, False, False, False, False, False, False, 0.0, 0.0),
            (499, TrainingStage.WARMUP, False, False, False, False, False, False, 0.0, 0.0),
            (500, TrainingStage.DENSIFICATION, False, True, True, False, False, False, 0.0, 0.0),
            (501, TrainingStage.DENSIFICATION, False, True, True, False, False, False, 0.0, 0.0),
            (14999, TrainingStage.DENSIFICATION, False, True, True, False, False, False, 0.0, 0.0),
            (15000, TrainingStage.COMPACTION, False, False, True, True, False, False, 3e-7, 0.0),
            (15001, TrainingStage.COMPACTION, False, False, True, True, False, False, 3e-7, 0.0),
            (19999, TrainingStage.COMPACTION, False, False, True, True, False, False, 3e-7, 0.0),
            (20000, TrainingStage.FEATURE_COMPRESSION, False, False, False, False, True, False, 0.0, 5e-4),
            (29999, TrainingStage.FEATURE_COMPRESSION, False, False, False, False, True, False, 0.0, 5e-4),
            (30000, TrainingStage.COORDINATE_COMPRESSION, False, False, False, False, False, True, 0.0, 5e-4),
            (34999, TrainingStage.COORDINATE_COMPRESSION, False, False, False, False, False, True, 0.0, 5e-4),
            (35000, None, True, False, False, False, False, False, 0.0, 0.0),
        ]

        for (
            gstep,
            exp_stage,
            exp_completed,
            exp_densify,
            exp_prune,
            exp_opa_reg,
            exp_feat_comp,
            exp_coord_comp,
            exp_lam_o,
            exp_lam_q,
        ) in expected_cases:
            d = scheduler.get_stage_info(gstep)
            self.assertEqual(d.stage, exp_stage, f"step={gstep}")
            self.assertEqual(d.is_completed, exp_completed, f"step={gstep}")
            self.assertEqual(d.enable_densification, exp_densify, f"step={gstep}")
            self.assertEqual(d.enable_pruning, exp_prune, f"step={gstep}")
            self.assertEqual(d.enable_opacity_reg, exp_opa_reg, f"step={gstep}")
            self.assertEqual(d.enable_feature_compression, exp_feat_comp, f"step={gstep}")
            self.assertEqual(d.enable_coordinate_compression, exp_coord_comp, f"step={gstep}")
            self.assertAlmostEqual(d.lambda_opacity, exp_lam_o, places=14, msg=f"step={gstep}")
            self.assertAlmostEqual(d.lambda_q, exp_lam_q, places=12, msg=f"step={gstep}")
            if not exp_completed:
                self.assertTrue(d.enable_reconstruction_loss)
                self.assertTrue(d.use_octree_pe)
            else:
                self.assertEqual(d.stage_name, "COMPLETED")

    def test_adc_event_triggers_and_no_duplicate_firing(self) -> None:
        scheduler = StageScheduler(StageScheduleConfig())

        # Warm-up never triggers densify or prune, even on multiples of 100.
        for step in (99, 199, 499):
            d = scheduler.get_stage_info(step)
            ev = scheduler.evaluate_adc_events(d, completed_step=step + 1)
            self.assertFalse(ev["should_densify"])
            self.assertFalse(ev["should_prune"])

        # Densification boundary step 500 (completed 501) -> no event; step 599 (completed 600) -> both!
        d_500 = scheduler.get_stage_info(500)
        self.assertEqual(
            scheduler.evaluate_adc_events(d_500, 501),
            {"should_densify": False, "should_prune": False},
        )
        d_599 = scheduler.get_stage_info(599)
        self.assertEqual(
            scheduler.evaluate_adc_events(d_599, 600),
            {"should_densify": True, "should_prune": True},
        )
        scheduler.mark_adc_executed(600, did_densify=True, did_prune=True, reset_window=True)

        # Re-evaluating completed_step=600 (e.g. accidental double call) must NOT duplicate.
        self.assertEqual(
            scheduler.evaluate_adc_events(d_599, 600),
            {"should_densify": False, "should_prune": False},
        )

        # Last Densification step 14999 (completed 15000) fires both; first Compaction step 15000 does not.
        d_14999 = scheduler.get_stage_info(14999)
        self.assertEqual(
            scheduler.evaluate_adc_events(d_14999, 15000),
            {"should_densify": True, "should_prune": True},
        )
        scheduler.mark_adc_executed(15000, did_densify=True, did_prune=True, reset_window=True)

        # Compaction [15000, 20000): prune-only at 15099 (completed 15100), never densifies.
        d_15000 = scheduler.get_stage_info(15000)
        self.assertEqual(
            scheduler.evaluate_adc_events(d_15000, 15001),
            {"should_densify": False, "should_prune": False},
        )
        d_15099 = scheduler.get_stage_info(15099)
        self.assertEqual(
            scheduler.evaluate_adc_events(d_15099, 15100),
            {"should_densify": False, "should_prune": True},
        )

    def test_compression_stages_refuse_silent_skip(self) -> None:
        scheduler = StageScheduler(StageScheduleConfig())
        hooks = CompressionHooks()

        # Up to 20,000 is runnable.
        scheduler.validate_runnable_range(0, 20000)

        # Any step >= 20,000 raises NotImplementedError unless compression hooks are implemented.
        with self.assertRaises(NotImplementedError):
            scheduler.validate_step_runnable(20000)
        with self.assertRaises(NotImplementedError):
            scheduler.validate_step_runnable(30000)
        with self.assertRaises(NotImplementedError):
            scheduler.validate_runnable_range(0, 20001)
        with self.assertRaises(RuntimeError):
            scheduler.validate_step_runnable(35000)

        with self.assertRaises(NotImplementedError):
            hooks.compute_feature_rate_loss(None, {}, 20000, 5e-4)  # type: ignore[arg-type]
        with self.assertRaises(NotImplementedError):
            hooks.prepare_coordinate_compression(None, 30000)  # type: ignore[arg-type]
        with self.assertRaises(NotImplementedError):
            hooks.compute_coordinate_rate_loss(None, {}, 30000, 5e-4)  # type: ignore[arg-type]

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GaussianModel LR test")
    def test_eq9_learning_rate_continuity_and_30k_horizon(self) -> None:
        points = np.array([[0.0, 0.0, 0.0], [0.5, -0.5, 0.5]], dtype=np.float32)
        pcd = BasicPointCloud(
            points=points,
            colors=np.full((2, 3), 0.5, dtype=np.float32),
            normals=np.zeros((2, 3), dtype=np.float32),
        )
        model = GaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
        model.create_from_pcd(pcd, spatial_lr_scale=5.0)
        model.training_setup(_make_opt_args())

        scheduler = StageScheduler(StageScheduleConfig())
        # The exponential LR always decays over 30,000 even when running a 20,000-step Stage 1-3 horizon.
        for gstep in (0, 499, 500, 14999, 15000, 19999, 20000, 30000, 34999):
            lrs = model.update_learning_rate(gstep)
            for group_name, actual_lr in lrs.items():
                cfg = model._lr_configs[group_name]
                self.assertEqual(cfg["max_steps"], 30000)
                exp_lr = scheduler.expected_eq9_lr(
                    lr_init=cfg["lr_init"],
                    lr_end=cfg["lr_final"],
                    global_step=gstep,
                    max_steps=30000,
                )
                self.assertTrue(
                    math.isclose(actual_lr, exp_lr, rel_tol=1e-7, abs_tol=1e-12),
                    f"Group {group_name} at step {gstep}: {actual_lr} != {exp_lr}",
                )

        # At step 20,000, xyz LR must NOT yet have hit lr_final (it's only 2/3 through 30k decay).
        lrs_20k = model.update_learning_rate(20000)
        self.assertGreater(lrs_20k["xyz"], model._lr_configs["xyz"]["lr_final"])

        # After append_gaussians and prune_gaussians + checkpoint restore, LR stays exact for global_step=15000.
        model.append_gaussians(
            torch.tensor([[0.1, 0.2, 0.3]], device="cuda"),
            torch.zeros((1, 8), device="cuda"),
            torch.full((1, 3), -1.0, device="cuda"),
        )
        lrs_after_append = model.update_learning_rate(15000)
        self.assertTrue(
            math.isclose(
                lrs_after_append["xyz"],
                scheduler.expected_eq9_lr(
                    model._lr_configs["xyz"]["lr_init"],
                    model._lr_configs["xyz"]["lr_final"],
                    15000,
                ),
                rel_tol=1e-7,
            )
        )
        ckpt = model.capture(iteration=15000)
        model2 = GaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
        restored_step = model2.restore(ckpt, training_args=None)
        self.assertEqual(restored_step, 15000)
        lrs_restored = model2.update_learning_rate(restored_step)
        self.assertTrue(math.isclose(lrs_restored["xyz"], lrs_after_append["xyz"], rel_tol=1e-7))
        self.assertTrue(math.isclose(lrs_restored["mlp_opacity"], lrs_after_append["mlp_opacity"], rel_tol=1e-7))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for StageTrainer MLP clip test")
    def test_mlp_grad_clip_norm_override(self) -> None:
        from unittest.mock import patch
        from arguments import PipelineParams
        from scene.cameras import Camera
        from utils.stage_scheduler import StageTrainer, TrainerConfig

        with self.assertRaises(ValueError):
            TrainerConfig(mlp_grad_clip_norm=-0.1)

        parser = argparse.ArgumentParser()
        pipe = PipelineParams(parser).extract(argparse.Namespace())
        cam = Camera(
            colmap_id=0,
            R=np.eye(3, dtype=np.float32),
            T=np.array([0.0, 0.0, 4.0], dtype=np.float32),
            FoVx=0.9,
            FoVy=0.9,
            image=torch.full((3, 32, 32), 0.3, dtype=torch.float32),
            gt_alpha_mask=None,
            image_name="mlp_clip_cam",
            uid=0,
            data_device="cuda",
        )
        pcd = BasicPointCloud(
            points=np.array([[-0.2, -0.2, 0.0], [0.2, -0.2, 0.1], [0.0, 0.2, -0.1]], dtype=np.float32),
            colors=np.full((3, 3), 0.5, dtype=np.float32),
            normals=np.zeros((3, 3), dtype=np.float32),
        )
        model = GaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        model.training_setup(_make_opt_args())

        model._scaling_controller.register_hook(lambda g: torch.full_like(g, 5.0))
        mlp_first_param = next(
            p for grp in model.optimizer.param_groups if str(grp.get("name", "")) == "mlp_color" for p in grp["params"]
        )
        mlp_first_param.register_hook(lambda g: torch.full_like(g, 5.0))

        captured_norms = {}
        orig_step = model.optimizer.step

        def _capture_step(*args, **kwargs):
            for grp in model.optimizer.param_groups:
                grads = [p.grad.detach() for p in grp["params"] if p.grad is not None]
                if grads:
                    captured_norms[str(grp.get("name", ""))] = float(
                        torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])).item()
                    )
            return orig_step(*args, **kwargs)

        trainer = StageTrainer(
            model=model,
            train_cameras=[cam],
            pipe=pipe,
            config=TrainerConfig(grad_clip_norm=2.0, mlp_grad_clip_norm=0.5),
        )
        with patch.object(model.optimizer, "step", side_effect=_capture_step):
            entry = trainer.run_single_iteration()

        self.assertGreaterEqual(entry["grad_clipped_groups"], 2)
        self.assertLessEqual(captured_norms["scaling_controller"], 2.0 + 1e-4)
        self.assertGreater(captured_norms["scaling_controller"], 1.5)
        self.assertLessEqual(captured_norms["mlp_color"], 0.5 + 1e-4)
        self.assertGreater(captured_norms["mlp_color"], 0.4)


if __name__ == "__main__":
    unittest.main()
