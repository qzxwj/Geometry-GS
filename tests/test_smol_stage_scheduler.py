"""Unit tests for Step 5.7 Smol-GS five-stage scheduler, boundaries, compression block, and Eq. (9) LR."""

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
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_scheduler import (
    SmolCompressionHooks,
    SmolStageScheduleConfig,
    SmolStageScheduler,
    SmolTrainingStage,
)


def _make_opt_args() -> OptimizationParams:
    parser = argparse.ArgumentParser()
    return OptimizationParams(parser).extract(argparse.Namespace())


class TestSmolStageSchedulerBoundaries(unittest.TestCase):
    """Boundary, ADC trigger, compression blocking, and Eq. (9) learning rate tests."""

    def test_all_required_global_step_boundaries(self) -> None:
        scheduler = SmolStageScheduler(SmolStageScheduleConfig())

        expected_cases = [
            (0, SmolTrainingStage.WARMUP, False, False, False, False, False, False, 0.0, 0.0),
            (1, SmolTrainingStage.WARMUP, False, False, False, False, False, False, 0.0, 0.0),
            (499, SmolTrainingStage.WARMUP, False, False, False, False, False, False, 0.0, 0.0),
            (500, SmolTrainingStage.DENSIFICATION, False, True, True, False, False, False, 0.0, 0.0),
            (501, SmolTrainingStage.DENSIFICATION, False, True, True, False, False, False, 0.0, 0.0),
            (14999, SmolTrainingStage.DENSIFICATION, False, True, True, False, False, False, 0.0, 0.0),
            (15000, SmolTrainingStage.COMPACTION, False, False, True, True, False, False, 3e-7, 0.0),
            (15001, SmolTrainingStage.COMPACTION, False, False, True, True, False, False, 3e-7, 0.0),
            (19999, SmolTrainingStage.COMPACTION, False, False, True, True, False, False, 3e-7, 0.0),
            (20000, SmolTrainingStage.FEATURE_COMPRESSION, False, False, False, False, True, False, 0.0, 5e-4),
            (29999, SmolTrainingStage.FEATURE_COMPRESSION, False, False, False, False, True, False, 0.0, 5e-4),
            (30000, SmolTrainingStage.COORDINATE_COMPRESSION, False, False, False, False, False, True, 0.0, 5e-4),
            (34999, SmolTrainingStage.COORDINATE_COMPRESSION, False, False, False, False, False, True, 0.0, 5e-4),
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
        scheduler = SmolStageScheduler(SmolStageScheduleConfig())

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
        scheduler = SmolStageScheduler(SmolStageScheduleConfig())
        hooks = SmolCompressionHooks()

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

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SmolGaussianModel LR test")
    def test_eq9_learning_rate_continuity_and_30k_horizon(self) -> None:
        points = np.array([[0.0, 0.0, 0.0], [0.5, -0.5, 0.5]], dtype=np.float32)
        pcd = BasicPointCloud(
            points=points,
            colors=np.full((2, 3), 0.5, dtype=np.float32),
            normals=np.zeros((2, 3), dtype=np.float32),
        )
        model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
        model.create_from_pcd(pcd, spatial_lr_scale=5.0)
        model.training_setup(_make_opt_args())

        scheduler = SmolStageScheduler(SmolStageScheduleConfig())
        # Eq. (9) always decays over 30,000 even when running a 20,000-step Stage 1-3 horizon.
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
        model2 = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
        restored_step = model2.restore(ckpt, training_args=None)
        self.assertEqual(restored_step, 15000)
        lrs_restored = model2.update_learning_rate(restored_step)
        self.assertTrue(math.isclose(lrs_restored["xyz"], lrs_after_append["xyz"], rel_tol=1e-7))
        self.assertTrue(math.isclose(lrs_restored["mlp_opacity"], lrs_after_append["mlp_opacity"], rel_tol=1e-7))


if __name__ == "__main__":
    unittest.main()
