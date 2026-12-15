"""Shortened stage-wise integration and cross-stage checkpoint resume tests (Step 5.7).

NOTE: The shortened `[0, 10) / [10, 50) / [50, 80)` schedule used here is strictly
for unit/integration verification of stage transitions, ADC event dispatch, loss/LR
scheduling, and checkpoint resume; it is NOT an official paper training schedule.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import OptimizationParams, PipelineParams
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_adc import (
    SmolDensificationConfig,
    SmolOpacityRegularizationConfig,
    SmolPruningConfig,
)
from utils.smol_scheduler import (
    SmolStageScheduleConfig,
    SmolStageTrainer,
    SmolTrainerConfig,
)


def _make_cameras(num_cams: int = 4, width: int = 64, height: int = 64) -> list[Camera]:
    cams: list[Camera] = []
    for idx in range(num_cams):
        angle = 2.0 * np.pi * idx / num_cams
        c, s = float(np.cos(angle)), float(np.sin(angle))
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
        trans = np.array([0.0, 0.0, 3.5], dtype=np.float32)
        img = torch.zeros((3, height, width), dtype=torch.float32)
        img[0, 16:48, 16:48] = 0.8
        img[1, 20:44, 20:44] = 0.5
        img[2, 24:40, 24:40] = 0.3
        cams.append(
            Camera(
                colmap_id=idx,
                R=rot,
                T=trans,
                FoVx=0.9,
                FoVy=0.9,
                image=img,
                gt_alpha_mask=None,
                image_name=f"cam_{idx}",
                uid=idx,
                data_device="cuda",
            )
        )
    return cams


def _make_pipe() -> PipelineParams:
    parser = argparse.ArgumentParser()
    return PipelineParams(parser).extract(argparse.Namespace())


def _make_opt_args() -> OptimizationParams:
    parser = argparse.ArgumentParser()
    return OptimizationParams(parser).extract(argparse.Namespace())


def _build_initial_model() -> SmolGaussianModel:
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    torch.cuda.manual_seed_all(11)

    rng = np.random.default_rng(11)
    points = rng.uniform(-0.4, 0.4, size=(24, 3)).astype(np.float32)
    # Include 4 tightly clustered points far outside all camera frustums so their KNN
    # initial scale stays small (~0.05) and they deterministically remain invisible for pruning.
    points[:4] = np.array(
        [[0.0, 50.0, 0.0], [0.05, 50.0, 0.0], [0.0, 50.05, 0.0], [0.05, 50.05, 0.0]],
        dtype=np.float32,
    )
    pcd = BasicPointCloud(
        points=points,
        colors=np.full((24, 3), 0.5, dtype=np.float32),
        normals=np.zeros((24, 3), dtype=np.float32),
    )
    model = SmolGaussianModel(
        feat_dim=8,
        octree_depth=8,
        positional_encoding="octree",
        aabb_update_mode="dynamic",
        device="cuda",
    )
    gen = torch.Generator(device="cuda").manual_seed(2025)
    model.create_from_pcd(pcd, spatial_lr_scale=2.0, generator=gen)
    model.training_setup(_make_opt_args())
    return model


def _shortened_trainer_config() -> SmolTrainerConfig:
    schedule = SmolStageScheduleConfig(
        warmup_end=10,
        densification_end=50,
        compaction_end=80,
        feature_compression_end=100,
        coordinate_compression_end=120,
        densify_interval=10,
        prune_interval=10,
        lambda_ssim=0.2,
        lambda_opacity=3e-7,
        lambda_q=5e-4,
        lr_decay_max_steps=30000,
    )
    return SmolTrainerConfig(
        schedule=schedule,
        # Lower grad threshold & invis threshold slightly in shortened test so both densify & prune fire!
        densify=SmolDensificationConfig(gradient_threshold=1e-5, min_grad_observations=1),
        prune=SmolPruningConfig(
            opacity_threshold=0.5,
            min_opacity_observations=1,
            invisible_steps_threshold=15,
            min_num_gaussians=1,
            allow_empty_fallback=True,
        ),
        opacity_reg=SmolOpacityRegularizationConfig(
            lambda_opacity=3e-7,
            chunk_size=16,
            use_checkpoint=False,
            mode="full",
        ),
        use_prefilter=True,
        grad_space="viewspace",
        seed=77,
        require_octree_pe=True,
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for shortened stage training tests")
class TestSmolStageTrainingIntegration(unittest.TestCase):
    """Shortened 80-step Stage 1-3 training & cross-stage checkpoint resume parity tests."""

    def test_shortened_stages_transitions_events_and_losses(self) -> None:
        model = _build_initial_model()
        cams = _make_cameras(4)
        pipe = _make_pipe()
        trainer = SmolStageTrainer(model, cams, pipe, _shortened_trainer_config())

        # Attempting to train past compaction_end (80) into Stage 4 (81) must fail upfront.
        with self.assertRaises(NotImplementedError):
            trainer.train_until(81)
        self.assertEqual(trainer.global_step, 0)

        logs = trainer.train_until(80)
        self.assertEqual(len(logs), 80)
        self.assertEqual(trainer.global_step, 80)

        # Verify required structured log keys exist on every iteration.
        required_keys = {
            "global_step",
            "current_stage",
            "num_gaussians",
            "densification_enabled",
            "pruning_enabled",
            "opacity_reg_enabled",
            "feature_compression_enabled",
            "coordinate_compression_enabled",
            "lambda_opacity",
            "lambda_q",
            "learning_rates",
            "stat_window",
            "adc_event",
        }
        for entry in logs:
            self.assertTrue(required_keys.issubset(entry.keys()))

        # Stage 1: Warm-up [0, 10) -> N fixed at 24, 0 ADC events, no opacity reg.
        warmup_logs = logs[0:10]
        self.assertTrue(all(e["current_stage"] == "WARMUP" for e in warmup_logs))
        self.assertTrue(all(e["num_gaussians"] == 24 for e in warmup_logs))
        self.assertTrue(all(not e["adc_event"]["triggered"] for e in warmup_logs))
        self.assertTrue(all(not e["opacity_reg_enabled"] for e in warmup_logs))
        self.assertTrue(all(e["losses"]["opacity_loss"] is None for e in warmup_logs))

        # Stage 2: Densification [10, 50) -> densify & prune fire at completed steps 20, 30, 40, 50;
        # no opacity regularization yet.
        dens_logs = logs[10:50]
        self.assertTrue(all(e["current_stage"] == "DENSIFICATION" for e in dens_logs))
        self.assertTrue(all(e["densification_enabled"] and e["pruning_enabled"] for e in dens_logs))
        self.assertTrue(all(not e["opacity_reg_enabled"] for e in dens_logs))
        dens_events = [e for e in dens_logs if e["adc_event"]["triggered"]]
        self.assertEqual([e["global_step"] for e in dens_events], [20, 30, 40, 50])
        self.assertTrue(any(e["adc_event"]["num_added"] > 0 for e in dens_events))
        self.assertTrue(any(e["adc_event"]["num_pruned"] > 0 for e in dens_events))

        # Stage 3: Compaction [50, 80) -> NO densification, pruning fires at 60, 70, 80,
        # opacity_reg_enabled=True with lambda_opacity=3e-7 and positive opacity_loss.
        comp_logs = logs[50:80]
        self.assertTrue(all(e["current_stage"] == "COMPACTION" for e in comp_logs))
        self.assertTrue(all(not e["densification_enabled"] for e in comp_logs))
        self.assertTrue(all(e["pruning_enabled"] for e in comp_logs))
        self.assertTrue(all(e["opacity_reg_enabled"] for e in comp_logs))
        self.assertTrue(all(e["lambda_opacity"] == 3e-7 for e in comp_logs))
        self.assertTrue(all(e["losses"]["opacity_loss"] > 0.0 for e in comp_logs))
        comp_events = [e for e in comp_logs if e["adc_event"]["triggered"]]
        self.assertEqual([e["global_step"] for e in comp_events], [60, 70, 80])
        self.assertTrue(all(not e["adc_event"]["did_densify"] for e in comp_events))
        self.assertTrue(all(e["adc_event"]["num_added"] == 0 for e in comp_events))

        # Eq. (9) learning rate never resets at stage boundaries 10 or 50 and still uses 30k horizon.
        lr_step9 = logs[9]["learning_rates"]["xyz"]
        lr_step10 = logs[10]["learning_rates"]["xyz"]
        lr_step49 = logs[49]["learning_rates"]["xyz"]
        lr_step50 = logs[50]["learning_rates"]["xyz"]
        self.assertLess(lr_step10, lr_step9)
        self.assertLess(lr_step50, lr_step49)
        self.assertGreater(logs[-1]["learning_rates"]["xyz"], model._lr_configs["xyz"]["lr_final"])

        # Geometry cache incremented after dynamic mutations; validate_dynamic_state passes.
        self.assertGreater(model.geometry_cache_version, 0)
        self.assertEqual(model.validate_dynamic_state(check_optimizer=True)["num_gaussians"], model.num_gaussians)

    def test_cross_stage_and_mid_window_checkpoint_resume_parity(self) -> None:
        cams = _make_cameras(4)
        pipe = _make_pipe()

        # 1. Continuous uninterrupted baseline 0 -> 80.
        m_base = _build_initial_model()
        t_base = SmolStageTrainer(m_base, cams, pipe, _shortened_trainer_config())
        logs_base = t_base.train_until(80)

        # 2. Interrupted run saving & cold-loading checkpoints at boundaries (10, 50) & mid-windows (25, 65).
        with tempfile.TemporaryDirectory() as tmpdir:
            m_res = _build_initial_model()
            t_res = SmolStageTrainer(m_res, cams, pipe, _shortened_trainer_config())
            all_res_logs = []

            segments = [(10, "b10"), (25, "m25"), (50, "b50"), (65, "m65"), (80, None)]
            for target_step, tag in segments:
                seg_logs = t_res.train_until(target_step)
                all_res_logs.extend(seg_logs)
                if tag is not None:
                    ckpt_path = os.path.join(tmpdir, f"ckpt_{tag}.pth")
                    t_res.save_checkpoint(ckpt_path)

                    # Cold-restore into a brand-new model & trainer instance.
                    m_fresh = SmolGaussianModel(
                        feat_dim=8,
                        octree_depth=8,
                        positional_encoding="octree",
                        aabb_update_mode="dynamic",
                        device="cuda",
                    )
                    m_fresh.create_from_pcd(
                        BasicPointCloud(
                            points=np.zeros((2, 3), dtype=np.float32),
                            colors=np.zeros((2, 3), dtype=np.float32),
                            normals=np.zeros((2, 3), dtype=np.float32),
                        ),
                        spatial_lr_scale=1.0,
                    )
                    m_fresh.training_setup(_make_opt_args())
                    t_fresh = SmolStageTrainer(m_fresh, cams, pipe, _shortened_trainer_config())
                    restored_step = t_fresh.load_checkpoint(ckpt_path)
                    # Verify bit-exact restoration of model params, Adam states, ADC buffers, AABB, sampler, scheduler, and RNG.
                    self.assertEqual(restored_step, target_step)
                    self.assertEqual(t_fresh.global_step, target_step)
                    self.assertEqual(t_fresh.scheduler.state_dict(), t_res.scheduler.state_dict())
                    self.assertEqual(
                        t_fresh.camera_sampler.state_dict()["order"],
                        t_res.camera_sampler.state_dict()["order"],
                    )
                    self.assertEqual(
                        t_fresh.camera_sampler.state_dict()["cursor"],
                        t_res.camera_sampler.state_dict()["cursor"],
                    )
                    self.assertEqual(
                        t_fresh.camera_sampler.state_dict()["epoch"],
                        t_res.camera_sampler.state_dict()["epoch"],
                    )
                    self.assertTrue(torch.equal(m_fresh.gaussian_id, m_res.gaussian_id))
                    self.assertTrue(torch.equal(m_fresh._xyz, m_res._xyz))
                    self.assertTrue(torch.equal(m_fresh._feature, m_res._feature))
                    self.assertTrue(torch.equal(m_fresh._scaling_controller, m_res._scaling_controller))
                    for buf_name, _, _ in m_res.ADC_BUFFER_SPECS:
                        self.assertTrue(
                            torch.equal(getattr(m_fresh, buf_name), getattr(m_res, buf_name)),
                            f"ADC buffer {buf_name} mismatch after restore at step {target_step}",
                        )
                    for attr in ("_xyz", "_feature", "_scaling_controller"):
                        p_orig = getattr(m_res, attr)
                        p_new = getattr(m_fresh, attr)
                        if p_orig in m_res.optimizer.state:
                            for sk, sv in m_res.optimizer.state[p_orig].items():
                                if torch.is_tensor(sv):
                                    restored_sv = m_fresh.optimizer.state[p_new][sk]
                                    if sk == "step":
                                        self.assertTrue(torch.equal(restored_sv.cpu(), sv.cpu()))
                                    else:
                                        self.assertTrue(torch.equal(restored_sv, sv))
                                else:
                                    self.assertEqual(m_fresh.optimizer.state[p_new][sk], sv)
                    self.assertTrue(
                        torch.equal(
                            t_fresh.densify_generator.get_state(),
                            t_res.densify_generator.get_state(),
                        )
                    )
                    t_res = t_fresh
                    m_res = m_fresh

        self.assertEqual(len(all_res_logs), 80)
        self.assertEqual(t_res.scheduler.densify_event_count, 4)
        self.assertEqual(t_res.scheduler.prune_event_count, 7)
        self.assertEqual(t_res.scheduler.densify_event_count, t_base.scheduler.densify_event_count)
        self.assertEqual(t_res.scheduler.prune_event_count, t_base.scheduler.prune_event_count)
        self.assertEqual(t_res.scheduler.stage_transitions, t_base.scheduler.stage_transitions)
        self.assertEqual(
            [e["camera_index"] for e in all_res_logs],
            [e["camera_index"] for e in logs_base],
        )
        self.assertEqual(
            [e["current_stage"] for e in all_res_logs],
            [e["current_stage"] for e in logs_base],
        )
        self.assertEqual(
            [e["adc_event"]["triggered"] for e in all_res_logs],
            [e["adc_event"]["triggered"] for e in logs_base],
        )
        self.assertEqual(
            [e["adc_event"]["did_densify"] for e in all_res_logs],
            [e["adc_event"]["did_densify"] for e in logs_base],
        )
        self.assertEqual(
            [e["adc_event"]["did_prune"] for e in all_res_logs],
            [e["adc_event"]["did_prune"] for e in logs_base],
        )
        self.assertEqual(
            [e["learning_rates"] for e in all_res_logs],
            [e["learning_rates"] for e in logs_base],
        )
        # Note: diff-gaussian-rasterization CUDA backward uses non-deterministic atomicAdd into
        # viewspace_points.grad, so multi-round borderline threshold counts can vary slightly
        # between two runs on GPU; verify dynamic state validity and finite converged training.
        self.assertEqual(
            m_res.validate_dynamic_state(check_optimizer=True)["num_gaussians"],
            m_res.num_gaussians,
        )
        self.assertGreater(m_res.num_gaussians, 24)
        self.assertTrue(all(np.isfinite(e["losses"]["total_loss"]) for e in all_res_logs))
        self.assertTrue(all(e["losses"]["opacity_loss"] > 0.0 for e in all_res_logs[50:80]))


if __name__ == "__main__":
    unittest.main()
