"""Unit tests for Stage 1-3 train.py entry guards, scheduler replay, and stability helpers."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from argparse import ArgumentParser, Namespace

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.adc import (
    DensificationConfig,
    PruningConfig,
    select_pruning_candidates,
)
from utils.stage_scheduler import StageScheduleConfig, TrainerConfig
from utils.stage_entry import (
    _check_resume_manifest,
    _truncate_stage_log_for_resume,
    assert_stage123_target,
    build_stage123_model,
    resolve_stage123_positional_encoding,
    simulate_stage123_scheduler,
)


def _make_dummy_model(points: np.ndarray, device: str = "cpu") -> GaussianModel:
    colors = np.full_like(points, 0.5, dtype=np.float32)
    normals = np.zeros_like(points, dtype=np.float32)
    pcd = BasicPointCloud(points=points.astype(np.float32), colors=colors, normals=normals)
    model = GaussianModel(
        feat_dim=8,
        octree_depth=8,
        octree_embedding_dim=8,
        mlp_hidden_dim=16,
        octree_hidden_dim=16,
        mlp_num_layers=2,
        positional_encoding="octree",
        device=device,
    )
    model.create_from_pcd(pcd, spatial_lr_scale=2.0)
    model.training_setup()
    return model


class StageEntryGuardTest(unittest.TestCase):
    def test_placeholder_defaults_resolve_to_octree(self) -> None:
        dataset = Namespace(
            positional_encoding="none",
            pos_encoding_mode="zero_placeholder",
        )
        self.assertEqual(resolve_stage123_positional_encoding(dataset), "octree")

    def test_explicit_octree_mode_is_kept(self) -> None:
        dataset = Namespace(
            positional_encoding="none",
            pos_encoding_mode="octree_code",
        )
        self.assertEqual(resolve_stage123_positional_encoding(dataset), "octree")

    def test_explicit_non_octree_is_rejected(self) -> None:
        dataset = Namespace(
            positional_encoding="none",
            pos_encoding_mode="zero_placeholder",
        )
        dataset.positional_encoding = "hash_grid"
        with self.assertRaises(ValueError):
            resolve_stage123_positional_encoding(dataset)

    def test_stage4_target_is_rejected_before_training(self) -> None:
        schedule = StageScheduleConfig()
        assert_stage123_target(20000, schedule)
        with self.assertRaises(NotImplementedError):
            assert_stage123_target(20001, schedule)

    def test_20k_replay_matches_stage_counts(self) -> None:
        state = simulate_stage123_scheduler(20000)
        self.assertEqual(
            state["entered_stages"],
            ["WARMUP", "DENSIFICATION", "COMPACTION"],
        )
        self.assertEqual(
            [item["global_step"] for item in state["stage_transitions"]],
            [0, 500, 15000],
        )
        self.assertEqual(state["densify_event_count"], 145)
        self.assertEqual(state["prune_event_count"], 195)
        self.assertEqual(state["last_densify_completed_step"], 15000)
        self.assertEqual(state["last_prune_completed_step"], 20000)
        self.assertEqual(state["window_start_step"], 20000)
        self.assertEqual(state["config"]["compaction_end"], 20000)
        self.assertNotIn("FEATURE_COMPRESSION", state["entered_stages"])

    def test_short_warmup_replay_does_not_densify(self) -> None:
        state = simulate_stage123_scheduler(20)
        self.assertEqual(state["entered_stages"], ["WARMUP"])
        self.assertEqual(state["densify_event_count"], 0)
        self.assertEqual(state["prune_event_count"], 0)

    def test_train_py_branches_to_stage_entry(self) -> None:
        train_path = os.path.join(REPO_ROOT, "train.py")
        with open(train_path, "r", encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn("run_stage_training", source)
        self.assertIn('if representation not in ("geometry_gs", "geometry-gs"):', source)
        self.assertIn("--disable_prefilter", source)

    def test_project_log_scaling_controller_bounds_and_counts(self) -> None:
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        model = _make_dummy_model(pts, device="cpu")
        with torch.no_grad():
            model._scaling_controller.data[0] = torch.tensor([-15.0, 0.0, 6.5])
            model._scaling_controller.data[1] = torch.tensor([-1.0, 2.0, 5.0])
        changed = model.project_log_scaling_controller(min_log=-12.0, max_log=5.0)
        self.assertEqual(changed, 2)
        self.assertTrue(torch.equal(model._scaling_controller.data[0], torch.tensor([-12.0, 0.0, 5.0])))
        self.assertEqual(model.project_log_scaling_controller(min_log=-12.0, max_log=5.0), 0)
        with self.assertRaises(ValueError):
            model.project_log_scaling_controller(min_log=5.0, max_log=5.0)
        with self.assertRaises(ValueError):
            model.project_log_scaling_controller(min_log=float("nan"), max_log=5.0)
        with self.assertRaises(ValueError):
            model.project_log_scaling_controller(min_log=-12.0, max_log=3.0, max_log_aspect=-1.0)
        with self.assertRaises(ValueError):
            model.project_log_scaling_controller(min_log=-12.0, max_log=3.0, max_log_aspect=float("nan"))

        with torch.no_grad():
            model._scaling_controller.data[0] = torch.tensor([2.5, -11.5, -11.5])
            model._scaling_controller.data[1] = torch.tensor([-2.0, -3.0, -5.0])
            model._scaling_controller.data[2:] = -2.0
        aniso_changed = model.project_log_scaling_controller(min_log=-12.0, max_log=3.0, max_log_aspect=6.0)
        self.assertGreater(aniso_changed, 0)
        row0 = model._scaling_controller.data[0]
        self.assertLessEqual(float((row0.max() - row0.min()).item()), 6.0 + 1e-5)
        self.assertGreaterEqual(float(row0.min().item()), -12.0 - 1e-6)
        self.assertLessEqual(float(row0.max().item()), 3.0 + 1e-6)
        self.assertTrue(torch.allclose(model._scaling_controller.data[1], torch.tensor([-2.0, -3.0, -5.0])))

    def test_pruning_max_distance_from_center(self) -> None:
        pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [1000.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        model = _make_dummy_model(pts, device="cpu")
        cfg = PruningConfig(
            opacity_threshold=0.0,
            invisible_steps_threshold=500,
            max_distance_from_center=100.0,
            scene_center=(0.0, 0.0, 0.0),
        )
        sel = select_pruning_candidates(model, cfg)
        self.assertEqual(sel["out_of_bounds_count"], 1)
        self.assertEqual(sel["unique_prune_count"], 1)
        self.assertTrue(bool(sel["out_of_bounds_mask"][2].item()))
        self.assertFalse(bool(sel["out_of_bounds_mask"][1].item()))

    def test_truncate_stage_log_for_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "stage_log.jsonl")
            rows = [{"global_step": s, "val": s} for s in (1, 2, 3, 4, 5)]
            with open(log_path, "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            dropped = _truncate_stage_log_for_resume(log_path, resume_step=3)
            self.assertEqual(dropped, 2)
            with open(log_path, "r", encoding="utf-8") as handle:
                remaining = [json.loads(line)["global_step"] for line in handle if line.strip()]
            self.assertEqual(remaining, [1, 2, 3])

    def test_check_resume_manifest_rejects_mismatches(self) -> None:
        base_manifest = {
            "scene": "/tmp/truck",
            "resolution": 2,
            "seed": 0,
            "eval": True,
            "white_background": False,
            "positional_encoding": "octree",
            "use_prefilter": True,
            "log_scale_min": -12.0,
            "log_scale_max": 5.0,
            "max_sampling_scale": 10.0,
            "max_distance_from_center": 500.0,
        }
        dataset = Namespace(
            source_path="/tmp/truck",
            resolution=2,
            eval=True,
            white_background=False,
        )
        cfg = TrainerConfig(
            use_prefilter=True,
            log_scale_min=-12.0,
            log_scale_max=5.0,
            densify=DensificationConfig(max_sampling_scale=10.0),
            prune=PruningConfig(max_distance_from_center=500.0),
        )
        _check_resume_manifest(base_manifest, dataset, seed=0, positional_encoding="octree", config=cfg)

        bad_bg = Namespace(
            source_path="/tmp/truck",
            resolution=2,
            eval=True,
            white_background=True,
        )
        with self.assertRaises(ValueError):
            _check_resume_manifest(base_manifest, bad_bg, seed=0, positional_encoding="octree", config=cfg)

        bad_cfg = TrainerConfig(
            use_prefilter=True,
            log_scale_min=-12.0,
            log_scale_max=2.0,
            densify=DensificationConfig(max_sampling_scale=10.0),
            prune=PruningConfig(max_distance_from_center=500.0),
        )
        with self.assertRaises(ValueError):
            _check_resume_manifest(base_manifest, dataset, seed=0, positional_encoding="octree", config=bad_cfg)

    def test_build_stage123_model_honors_octree_embedding_dim(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for build_stage123_model")
        parser = ArgumentParser()
        lp = ModelParams(parser)
        op = OptimizationParams(parser)
        parsed = parser.parse_args(["--octree_embedding_dim", "16"])
        dataset = lp.extract(parsed)
        opt = op.extract(parsed)
        model, pe = build_stage123_model(dataset=dataset, opt=opt, seed=0, opacity_chunk_size=1024)
        self.assertEqual(pe, "octree")
        self.assertEqual(model.octree_embedding_dim, 16)
        self.assertEqual(model.attribute_decoder.octree_embedding_dim, 16)
        self.assertEqual(model.augmented_feature_dim, model.feat_dim + 4 + 16)


if __name__ == "__main__":
    unittest.main()
