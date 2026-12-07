"""Unit tests for Stage 1-3 train.py entry guards, scheduler replay, and stability helpers."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_adc import (
    SmolDensificationConfig,
    SmolPruningConfig,
    _drop_unsampleable_parents,
    densify_and_prune_gaussians,
    densify_gaussians,
    select_pruning_candidates,
)
from utils.smol_scheduler import SmolStageScheduleConfig, SmolTrainerConfig
from utils.smol_stage_entry import (
    _check_resume_manifest,
    _truncate_stage_log_for_resume,
    assert_smol_stage123_target,
    resolve_stage123_positional_encoding,
    simulate_stage123_scheduler,
)


def _make_dummy_model(points: np.ndarray, device: str = "cpu") -> SmolGaussianModel:
    colors = np.full_like(points, 0.5, dtype=np.float32)
    normals = np.zeros_like(points, dtype=np.float32)
    pcd = BasicPointCloud(points=points.astype(np.float32), colors=colors, normals=normals)
    model = SmolGaussianModel(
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


class _DummyCam:
    def __init__(self, device: str = "cpu") -> None:
        self.camera_center = torch.tensor([0.0, 0.0, -5.0], dtype=torch.float32, device=device)


class StageEntryGuardTest(unittest.TestCase):
    def test_placeholder_defaults_resolve_to_octree(self) -> None:
        dataset = Namespace(
            smol_positional_encoding="none",
            smol_pos_encoding_mode="zero_placeholder",
        )
        self.assertEqual(resolve_stage123_positional_encoding(dataset), "octree")

    def test_explicit_octree_mode_is_kept(self) -> None:
        dataset = Namespace(
            smol_positional_encoding="none",
            smol_pos_encoding_mode="octree_code",
        )
        self.assertEqual(resolve_stage123_positional_encoding(dataset), "octree")

    def test_explicit_non_octree_is_rejected(self) -> None:
        dataset = Namespace(
            smol_positional_encoding="none",
            smol_pos_encoding_mode="zero_placeholder",
        )
        dataset.smol_positional_encoding = "hash_grid"
        with self.assertRaises(ValueError):
            resolve_stage123_positional_encoding(dataset)

    def test_stage4_target_is_rejected_before_training(self) -> None:
        schedule = SmolStageScheduleConfig()
        assert_smol_stage123_target(20000, schedule)
        with self.assertRaises(NotImplementedError):
            assert_smol_stage123_target(20001, schedule)

    def test_paper_20k_replay_matches_stage_counts(self) -> None:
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
        self.assertIn("run_smol_stage_training", source)
        self.assertIn('representation == "smol"', source)
        self.assertIn("--smol_disable_prefilter", source)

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

    def test_max_sampling_scale_clamps_child_offset_without_mutating_parent(self) -> None:
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        model = _make_dummy_model(pts, device="cpu")
        with torch.no_grad():
            model._scaling_controller.data[:] = 10.0  # exp(10) >> 1.0
            model.grad_accum[:, 0] = 1.0
            model.grad_count[:, 0] = 1
        cfg = SmolDensificationConfig(gradient_threshold=0.0002, max_sampling_scale=0.5)
        gen = torch.Generator(device="cpu").manual_seed(7)
        res = densify_gaussians(model, _DummyCam("cpu"), config=cfg, generator=gen)
        self.assertEqual(res["num_added"], 4)
        self.assertEqual(res["selected_count"], 4)
        self.assertEqual(res["dropped_unsampleable_parents"], 0)
        # Child offset must stay bounded by max_sampling_scale * ~4 sigma rather than ~exp(10)
        self.assertLess(res["offset_norm_max"], 5.0)
        # Parent and child log-scale parameters remain untouched at 10.0
        self.assertTrue(torch.allclose(model._scaling_controller.data, torch.full((8, 3), 10.0)))

    def test_drop_unsampleable_parents_updates_selected_count(self) -> None:
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        model = _make_dummy_model(pts, device="cpu")
        with torch.no_grad():
            # Row 0 will underflow exp(-120) -> 0.0 in float32; rows 1..3 remain positive.
            model._scaling_controller.data[0] = -120.0
            model._scaling_controller.data[1:] = -1.0
            model.grad_accum[:, 0] = 1.0
            model.grad_count[:, 0] = 1

        # Also test _drop_unsampleable_parents directly
        pa = {
            "xyz_parent": torch.zeros((2, 3)),
            "predicted_scale": torch.tensor([[0.0, 1.0, 1.0], [0.5, 0.5, 0.5]]),
            "predicted_rotation": torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        }
        sliced, gids, sidx, ndrop = _drop_unsampleable_parents(
            pa, torch.tensor([10, 11]), torch.tensor([0, 1])
        )
        self.assertEqual(ndrop, 1)
        self.assertEqual(gids.tolist(), [11])
        self.assertEqual(sidx.tolist(), [1])
        self.assertEqual(sliced["xyz_parent"].shape[0], 1)

        with self.assertWarns(RuntimeWarning):
            d_res = densify_gaussians(
                model,
                _DummyCam("cpu"),
                config=SmolDensificationConfig(gradient_threshold=0.0002),
            )
        self.assertEqual(d_res["raw_candidate_count"], 4)
        self.assertEqual(d_res["dropped_unsampleable_parents"], 1)
        self.assertEqual(d_res["selected_count"], 3)
        self.assertEqual(len(d_res["parent_indices"]), 3)
        self.assertEqual(d_res["num_added"], 3)

        # Reset and test densify_and_prune_gaussians consistency
        with torch.no_grad():
            model.grad_accum[:7, 0] = 1.0
            model.grad_count[:7, 0] = 1
        with self.assertWarns(RuntimeWarning):
            dp_res = densify_and_prune_gaussians(
                model,
                _DummyCam("cpu"),
                densify_config=SmolDensificationConfig(gradient_threshold=0.0002),
                prune_config=SmolPruningConfig(opacity_threshold=0.0, min_opacity_observations=5),
            )
        ds = dp_res["densify_stats"]
        self.assertEqual(ds["dropped_unsampleable_parents"], 1)
        self.assertEqual(ds["selected_count"], len(ds["parent_indices"]))
        self.assertEqual(ds["selected_count"], dp_res["num_added"])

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
        cfg = SmolPruningConfig(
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
        cfg = SmolTrainerConfig(
            use_prefilter=True,
            log_scale_min=-12.0,
            log_scale_max=5.0,
            densify=SmolDensificationConfig(max_sampling_scale=10.0),
            prune=SmolPruningConfig(max_distance_from_center=500.0),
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

        bad_cfg = SmolTrainerConfig(
            use_prefilter=True,
            log_scale_min=-12.0,
            log_scale_max=2.0,
            densify=SmolDensificationConfig(max_sampling_scale=10.0),
            prune=SmolPruningConfig(max_distance_from_center=500.0),
        )
        with self.assertRaises(ValueError):
            _check_resume_manifest(base_manifest, dataset, seed=0, positional_encoding="octree", config=bad_cfg)


if __name__ == "__main__":
    unittest.main()
