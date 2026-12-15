"""Unit tests for Stage 3 Exact CUDA D_L1 Compaction Pruning."""

from __future__ import annotations

import argparse
import random
import unittest

import numpy as np
import torch

from arguments import OptimizationParams, PipelineParams
from scene.smol_gaussian_model import SmolGaussianModel
from tests.test_smol_importance_cuda import _make_synthetic_camera
from utils.graphics_utils import BasicPointCloud
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
)
from utils.smol_entropy_model import SmolEntropyContextConfig, SmolProbabilityMLPConfig
from utils.smol_scheduler import (
    SmolStageScheduleConfig,
    SmolStageTrainer,
    SmolTrainerConfig,
)
from utils.smol_stage3_pruning import (
    SmolStage3D1PruningConfig,
    execute_stage3_d1_pruning,
)


def _default_opt_and_pipe():
    parser = argparse.ArgumentParser(add_help=False)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    args = parser.parse_args([])
    return op.extract(args), pp.extract(args)


def _make_camera_with_gt(width: int = 32, height: int = 32, device: str = "cuda"):
    cam = _make_synthetic_camera(width=width, height=height, device=device)
    cam.original_image = torch.full((3, height, width), 0.35, dtype=torch.float32, device=device)
    return cam


class TestSmolStage3PruningConfig(unittest.TestCase):
    def test_stage3_d1_config_validation_and_roundtrip(self) -> None:
        cfg_default = SmolStage3D1PruningConfig()
        self.assertFalse(cfg_default.enabled)
        for mode in ("d_l1_abs", "d_l1_rel"):
            cfg = SmolStage3D1PruningConfig(
                mode=mode,
                threshold=9e-8,
                max_round_prune_frac=0.35,
                stop_step=19500,
            )
            self.assertTrue(cfg.enabled)
            self.assertEqual(SmolStage3D1PruningConfig.from_dict(cfg.to_dict()), cfg)
        with self.assertRaises(ValueError):
            SmolStage3D1PruningConfig(mode="bad_mode")
        with self.assertRaises(ValueError):
            SmolStage3D1PruningConfig(mode="d_l1_abs", max_round_prune_frac=0.0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Stage 3 D_L1 pruning tests.")
class TestSmolStage3PruningIntegration(unittest.TestCase):
    def _build_stage3_trainer(self, prune_cfg: SmolStage3D1PruningConfig) -> SmolStageTrainer:
        torch.manual_seed(11)
        opt, pipe = _default_opt_and_pipe()
        model = SmolGaussianModel(
            feat_dim=8,
            octree_depth=12,
            octree_embedding_dim=8,
            mlp_hidden_dim=32,
            octree_hidden_dim=16,
            mlp_num_layers=2,
            positional_encoding="octree",
            aabb_update_mode="frozen",
            aabb_oob_policy="clamp",
            use_mlp_scaling=False,
            use_explicit_rotation=True,
            device="cuda",
        )
        n_pts = 100
        rng = np.random.default_rng(11)
        pts = np.zeros((n_pts, 3), dtype=np.float32)
        pts[:, 0] = np.linspace(-0.7, 0.7, n_pts, dtype=np.float32)
        pts[:, 1] = np.cos(np.linspace(0, 6.28, n_pts, dtype=np.float32)) * 0.4
        pts[:, 2] = np.linspace(2.2, 4.5, n_pts, dtype=np.float32)
        cols = rng.uniform(0.0, 1.0, size=(n_pts, 3)).astype(np.float32)
        model.create_from_pcd(
            BasicPointCloud(points=pts, colors=cols, normals=np.zeros_like(pts)),
            spatial_lr_scale=2.0,
        )
        model.training_setup(opt)

        cams = [_make_camera_with_gt(32, 32, device="cuda")]
        sched = SmolStageScheduleConfig(
            warmup_end=1,
            densification_end=2,
            compaction_end=8,
            feature_compression_end=10,
            coordinate_compression_end=12,
            densify_interval=100,
            prune_interval=100,
            compaction_prune_interval=2,
            lambda_q=2e-3,
        )
        comp_hooks = SmolCoordinateCompressionHooks(
            SmolCoordinateCompressionConfig(
                entropy_context_config=SmolEntropyContextConfig(
                    mlp_config=SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, gmm_components=1),
                    lr_start_step=8,
                ),
                feature_nll_start_step=8,
                octree_depth=12,
            )
        )
        trainer_cfg = SmolTrainerConfig(
            schedule=sched,
            stage3_d1_prune=prune_cfg,
            seed=42,
        )
        return SmolStageTrainer(
            model=model,
            train_cameras=cams,
            pipe=pipe,
            config=trainer_cfg,
            compression_hooks=comp_hooks,
        )

    def test_rng_and_mode_preservation_across_stage3_pruning(self) -> None:
        """Calling execute_stage3_d1_pruning must preserve all RNG states & decoder train mode."""
        trainer = self._build_stage3_trainer(SmolStage3D1PruningConfig(mode="opacity"))
        trainer.train_until(3)
        self.assertTrue(trainer.model.attribute_decoder.training)

        py_before = random.getstate()
        np_before = np.random.get_state()
        cpu_before = torch.get_rng_state().clone()
        cuda_before = [s.clone() for s in torch.cuda.get_rng_state_all()]

        ev = execute_stage3_d1_pruning(
            model=trainer.model,
            train_cameras=trainer.train_cameras,
            pipe=trainer.pipe,
            bg_color=trainer.bg_color,
            config=SmolStage3D1PruningConfig(
                mode="d_l1_abs",
                threshold=1.0,
                max_round_prune_frac=0.20,
                stop_step=6,
            ),
            completed_step=3,
        )
        self.assertTrue(ev["triggered"])
        self.assertTrue(ev["cap_hit"])
        self.assertGreater(ev["num_pruned"], 0)
        self.assertEqual(random.getstate(), py_before)
        self.assertTrue(np.array_equal(np.random.get_state()[1], np_before[1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_before))
        for a, b in zip(torch.cuda.get_rng_state_all(), cuda_before):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(trainer.model.attribute_decoder.training)
        trainer.model.validate_dynamic_state(check_optimizer=True)

    def test_stage3_d1_pruning_cap_stop_step_and_full_pipeline(self) -> None:
        """Stage 3 D_L1 pruning enforces round cap, respects stop_step polish, and reaches Stage 5 cleanly."""
        trainer = self._build_stage3_trainer(
            SmolStage3D1PruningConfig(
                mode="d_l1_abs",
                threshold=1.0,  # large threshold so round cap (25%) is strictly exercised
                max_round_prune_frac=0.25,
                stop_step=6,
            )
        )
        logs = trainer.train_until(12)

        s3_events = [
            e["adc_event"]["stage3_d1_prune_event"]
            for e in logs
            if isinstance(e["adc_event"].get("stage3_d1_prune_event"), dict)
            and e["adc_event"]["stage3_d1_prune_event"].get("triggered")
        ]
        # Pruned at steps 4 and 6; step 8 skipped as polish (> stop_step=6)
        self.assertEqual([e["completed_step"] for e in s3_events], [4, 6])
        self.assertTrue(logs[7]["adc_event"].get("stage3_d1_polish_skip", False))
        for ev in s3_events:
            self.assertTrue(ev["cap_hit"])
            self.assertGreater(ev["active_pruned"], 0)
        self.assertTrue(trainer.model.geometry_committed)
        trainer.model.validate_dynamic_state(check_optimizer=True)


if __name__ == "__main__":
    unittest.main()
