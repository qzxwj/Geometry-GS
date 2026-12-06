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
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
    evaluate_stage5_boundary_abcd,
    export_stage5_bitstreams,
)
from utils.smol_feature_compression import (
    SmolFeatureCompressionConfig,
    SmolFeatureCompressionHooks,
)
from utils.smol_scheduler import SmolStageScheduleConfig, SmolStageTrainer, SmolTrainerConfig


def _make_camera(idx: int = 0, width: int = 64, height: int = 64) -> Camera:
    rng = np.random.default_rng(idx + 31)
    gt_np = rng.uniform(0.1, 0.9, size=(3, height, width)).astype(np.float32)
    fov_rad = math.radians(60.0)
    return Camera(
        colmap_id=idx,
        R=np.eye(3, dtype=np.float32),
        T=np.array([0.0, 0.0, 4.0], dtype=np.float32),
        FoVx=fov_rad,
        FoVy=fov_rad,
        image=torch.from_numpy(gt_np),
        gt_alpha_mask=None,
        image_name=f"synth_{idx}",
        uid=idx,
        data_device="cuda",
    )


def _make_pcd_with_optional_collisions(num_pts: int = 80, add_collisions: bool = True, seed: int = 29) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-1.0, -1.0, -0.5], [1.0, 1.0, 0.5], size=(num_pts, 3)).astype(np.float32)
    if add_collisions and num_pts >= 6:
        pts[1] = pts[0] + np.array([1e-6, 0.0, 0.0], dtype=np.float32)
        pts[3] = pts[2]
    cols = rng.uniform(0.1, 0.9, size=(num_pts, 3)).astype(np.float32)
    norms = np.zeros_like(pts, dtype=np.float32)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


def _clone_module_params(module: torch.nn.Module):
    return [p.detach().clone() for p in module.parameters()]


def _module_delta(before, module: torch.nn.Module) -> float:
    sq = 0.0
    for b, p in zip(before, module.parameters()):
        d = float((p.detach() - b).float().norm().item())
        sq += d * d
    return math.sqrt(sq)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Stage 5 coordinate compression tests")
class TestSmolCoordinateCompressionTraining(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.device = "cuda"
        self.pipe = PipelineParams(ArgumentParser()).extract(ArgumentParser().parse_args([]))
        self.opt_args = OptimizationParams(ArgumentParser()).extract(ArgumentParser().parse_args([]))
        self.cams = [_make_camera(i) for i in range(4)]

    def _build_stage4_30k_trainer(self, add_collisions: bool = True) -> SmolStageTrainer:
        model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device=self.device)
        model.create_from_pcd(
            _make_pcd_with_optional_collisions(num_pts=80, add_collisions=add_collisions),
            spatial_lr_scale=1.0,
        )
        model.training_setup(self.opt_args)
        hooks4 = SmolFeatureCompressionHooks(SmolFeatureCompressionConfig())
        trainer = SmolStageTrainer(
            model=model,
            train_cameras=self.cams,
            pipe=self.pipe,
            config=SmolTrainerConfig(schedule=SmolStageScheduleConfig(), seed=0),
            compression_hooks=hooks4,
        )
        trainer.global_step = 29_997
        model.current_iteration = 29_997
        trainer.ensure_feature_compression_initialized()
        for _ in range(3):
            trainer.run_single_iteration(collect_compression_metrics=True)
        self.assertEqual(trainer.global_step, 30_000)
        return trainer

    def test_commit_with_and_without_collisions_and_state_migration(self) -> None:
        # Both collision & zero-collision cases MUST quantize, sort by Morton, and freeze xyz
        for add_coll in (True, False):
            trainer = self._build_stage4_30k_trainer(add_collisions=add_coll)
            model = trainer.model

            feat_before = model._feature.detach().clone()
            scal_before = model._scaling_controller.detach().clone()
            gid_before = model.gaussian_id.detach().clone()
            opa_accum_before = model.opacity_accum.detach().clone()
            feat_adam_before = {
                k: v.detach().clone()
                for k, v in model.optimizer.state[model._feature].items()
            }
            scal_adam_before = {
                k: v.detach().clone()
                for k, v in model.optimizer.state[model._scaling_controller].items()
            }
            hash_adam_before = {
                id(p): {k: v.detach().clone() for k, v in model.optimizer.state[p].items()}
                for p in model.entropy_context.hash_grid.parameters()
            }

            commit_res = model.commit_coordinate_quantization(depth=16, policy="first", freeze_xyz=True)
            idx = commit_res["sorted_keep_indices"]

            if add_coll:
                self.assertGreater(commit_res["num_removed"], 0)
            else:
                self.assertEqual(commit_res["num_removed"], 0)

            self.assertTrue(model.geometry_committed)
            self.assertTrue(model.xyz_frozen)
            self.assertEqual(model.aabb_update_mode, "frozen")
            self.assertFalse(model._xyz.requires_grad)
            self.assertIsNone(model._xyz.grad)

            # Morton codes strictly increasing & cached octree_code avoids float drift
            mc = commit_res["morton_codes"]
            self.assertTrue(bool((mc[1:] > mc[:-1]).all().item()))
            self.assertTrue(torch.equal(model.compute_octree_positional_code(), commit_res["octree_code"]))

            # Gathered attributes, IDs, ADC buffers, and Adam states
            self.assertTrue(torch.equal(model._feature.detach(), feat_before[idx]))
            self.assertTrue(torch.equal(model._scaling_controller.detach(), scal_before[idx]))
            self.assertTrue(torch.equal(model.gaussian_id, gid_before[idx]))
            self.assertTrue(torch.equal(model.opacity_accum, opa_accum_before[idx]))
            self.assertTrue(
                torch.equal(model.optimizer.state[model._feature]["exp_avg"], feat_adam_before["exp_avg"][idx])
            )
            self.assertTrue(
                torch.equal(
                    model.optimizer.state[model._scaling_controller]["exp_avg_sq"],
                    scal_adam_before["exp_avg_sq"][idx],
                )
            )
            self.assertEqual(
                int(model.optimizer.state[model._feature]["step"].item()),
                int(feat_adam_before["step"].item()),
            )
            self.assertNotIn(model._xyz, model.optimizer.state)
            xyz_group = next(g for g in model.optimizer.param_groups if g["name"] == "xyz")
            self.assertEqual(float(xyz_group["lr"]), 0.0)

            # Shared Hash/MLP Adam untouched
            for p in model.entropy_context.hash_grid.parameters():
                for k, v in hash_adam_before[id(p)].items():
                    self.assertTrue(torch.equal(model.optimizer.state[p][k], v))

            # Second call raises RuntimeError (single atomic transaction)
            with self.assertRaises(RuntimeError):
                model.commit_coordinate_quantization(depth=16, policy="first", freeze_xyz=True)

    def test_stage5_abcd_training_loop_checkpoint_and_final_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Start from a Stage 4 30k checkpoint
            trainer4 = self._build_stage4_30k_trainer(add_collisions=True)
            ckpt_30k = os.path.join(tmpdir, "stage_ckpt_step30000.pth")
            trainer4.save_checkpoint(ckpt_30k)

            # 2. Reload into Stage 5 trainer using SmolCoordinateCompressionHooks
            model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device=self.device)
            model.create_from_pcd(_make_pcd_with_optional_collisions(num_pts=16, add_collisions=False), spatial_lr_scale=1.0)
            model.training_setup(self.opt_args)
            hooks5 = SmolCoordinateCompressionHooks(SmolCoordinateCompressionConfig())
            trainer5 = SmolStageTrainer(
                model=model,
                train_cameras=self.cams,
                pipe=self.pipe,
                config=SmolTrainerConfig(schedule=SmolStageScheduleConfig(), seed=0),
                compression_hooks=hooks5,
            )
            self.assertEqual(trainer5.load_checkpoint(ckpt_30k), 30_000)
            self.assertFalse(model.geometry_committed)

            # 3. Non-destructive A, B1, B2, C1, D boundary evaluation BEFORE commit
            abcd = evaluate_stage5_boundary_abcd(
                model=model,
                test_cams=self.cams[:2],
                pipe=self.pipe,
                bg_color=trainer5.bg_color,
                depth=16,
                policy="first",
            )
            self.assertFalse(model.geometry_committed)
            self.assertFalse(abcd["B1_quant_xyz_no_dedup_old_attrs_diagnostic"]["is_legal_bitstream"])
            self.assertFalse(abcd["C1_quant_xyz_dedup_old_attrs_diagnostic"]["is_legal_bitstream"])
            self.assertTrue(abcd["B2_quant_xyz_no_dedup_requeried"]["is_legal_bitstream"])
            self.assertTrue(abcd["D_quant_xyz_dedup_requeried_legal"]["is_legal_bitstream"])
            self.assertGreater(abcd["dedup_stats"]["num_removed"], 0)
            self.assertGreater(abcd["hash_and_entropy_context_shift_A_to_D"]["hash_feature"]["max_abs"], 0.0)

            # 4. Initialize Stage 5 & run 5 steps (30000 -> 30005)
            commit_info = trainer5.ensure_coordinate_compression_initialized()
            self.assertTrue(commit_info["newly_committed"])
            self.assertTrue(model.geometry_committed)
            self.assertTrue(model.xyz_frozen)
            committed_xyz_ref = model._xyz.detach().clone()
            committed_n = model.num_gaussians

            feat_before = model._feature.detach().clone()
            scal_before = model._scaling_controller.detach().clone()
            mlp_before = {m: _clone_module_params(getattr(model, m)) for m in model.MLP_ATTR_NAMES}
            hash_before = _clone_module_params(model.entropy_context.hash_grid)
            mlp_h_before = _clone_module_params(model.entropy_context.mlp_h)

            for _ in range(5):
                entry = trainer5.run_single_iteration(collect_compression_metrics=True)
                self.assertTrue(entry["coordinate_compression_enabled"])
                self.assertFalse(entry["feature_compression_enabled"])
                self.assertFalse(entry["densification_enabled"])
                self.assertFalse(entry["pruning_enabled"])
                self.assertFalse(entry["opacity_reg_enabled"])
                self.assertTrue(entry["geometry_committed"])
                self.assertTrue(entry["xyz_frozen"])
                self.assertEqual(entry["num_gaussians"], committed_n)
                self.assertEqual(float(entry["learning_rates"]["xyz"]), 0.0)
                self.assertGreater(float(entry["learning_rates"]["hash"]), 1e-5)
                self.assertTrue(torch.equal(model._xyz.detach(), committed_xyz_ref))
                self.assertIsNone(model._xyz.grad)

            self.assertEqual(trainer5.global_step, 30_005)
            self.assertGreater(float((model._feature.detach() - feat_before).norm().item()), 0.0)
            self.assertGreater(float((model._scaling_controller.detach() - scal_before).norm().item()), 0.0)
            for m in model.MLP_ATTR_NAMES:
                self.assertGreater(_module_delta(mlp_before[m], getattr(model, m)), 0.0)
            self.assertGreater(_module_delta(hash_before, model.entropy_context.hash_grid), 0.0)
            self.assertGreater(_module_delta(mlp_h_before, model.entropy_context.mlp_h), 0.0)

            # 5. Checkpoint save/load roundtrip preserves committed geometry & frozen xyz
            ckpt_30005 = os.path.join(tmpdir, "stage_ckpt_step30005.pth")
            trainer5.save_checkpoint(ckpt_30005)

            model_re = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device=self.device)
            model_re.create_from_pcd(_make_pcd_with_optional_collisions(num_pts=16, add_collisions=False), spatial_lr_scale=1.0)
            model_re.training_setup(self.opt_args)
            trainer_re = SmolStageTrainer(
                model=model_re,
                train_cameras=self.cams,
                pipe=self.pipe,
                config=SmolTrainerConfig(schedule=SmolStageScheduleConfig(), seed=0),
                compression_hooks=SmolCoordinateCompressionHooks(),
            )
            self.assertEqual(trainer_re.load_checkpoint(ckpt_30005), 30_005)
            self.assertTrue(model_re.geometry_committed)
            self.assertTrue(model_re.xyz_frozen)
            self.assertFalse(model_re._xyz.requires_grad)
            self.assertTrue(torch.equal(model_re._xyz.detach(), committed_xyz_ref))
            self.assertTrue(torch.equal(model_re._committed_morton_codes, model._committed_morton_codes))

            # 6. Export final Stage 5 bitstreams & verify in-process + subprocess decode
            bit_dir = os.path.join(tmpdir, "final_bitstreams")
            export_res = export_stage5_bitstreams(
                model=model_re,
                out_dir=bit_dir,
                context_batch_size=64,
                cuda_chunk_size=128,
                verify_decode=True,
                verify_subprocess=True,
            )
            self.assertEqual(export_res["decode_verification"]["geometry_xyz_max_abs_diff"], 0.0)
            self.assertTrue(export_res["decode_verification"]["feature_symbols_exact_match"])
            self.assertTrue(export_res["decode_verification"]["scaling_symbols_exact_match"])
            self.assertTrue(export_res["subprocess_verification"]["feature_symbols_exact_match"])
            self.assertTrue(export_res["subprocess_verification"]["scaling_symbols_exact_match"])
            self.assertEqual(export_res["subprocess_verification"]["xyz_max_abs_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
