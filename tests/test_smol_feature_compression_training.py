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
from gaussian_renderer.smol_renderer import render_smol
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_feature_compression import (
    SmolFeatureCompressionConfig,
    SmolFeatureCompressionHooks,
    evaluate_stage4_snapshot,
    run_real_attribute_bitrate_snapshot,
)
from utils.smol_scheduler import SmolStageScheduleConfig, SmolStageTrainer, SmolTrainerConfig


def _make_camera(idx: int = 0, width: int = 64, height: int = 64) -> Camera:
    rng = np.random.default_rng(idx + 7)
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


def _make_pcd(num_pts: int = 96, seed: int = 19) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-1.2, -1.2, -0.5], [1.2, 1.2, 0.5], size=(num_pts, 3)).astype(np.float32)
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


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Stage 4 feature compression tests")
class TestSmolFeatureCompressionTraining(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.device = "cuda"
        self.pipe = PipelineParams(ArgumentParser()).extract(ArgumentParser().parse_args([]))
        self.opt_args = OptimizationParams(ArgumentParser()).extract(ArgumentParser().parse_args([]))
        self.cams = [_make_camera(i) for i in range(4)]

    def _build_precompression_20k_ckpt(self, path: str) -> None:
        model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device=self.device)
        model.create_from_pcd(_make_pcd(num_pts=96), spatial_lr_scale=1.0)
        model.training_setup(self.opt_args)

        schedule = SmolStageScheduleConfig(
            warmup_end=2,
            densification_end=4,
            compaction_end=20_000,
            feature_compression_end=30_000,
            coordinate_compression_end=35_000,
        )
        cfg = SmolTrainerConfig(schedule=schedule, seed=0)
        trainer = SmolStageTrainer(model, self.cams, self.pipe, cfg)
        # Run 3 warmup/compaction steps at global_step=19997..20000 to populate Adam state
        trainer.global_step = 19_997
        model.current_iteration = 19_997
        for _ in range(3):
            trainer.run_single_iteration()
        self.assertEqual(trainer.global_step, 20_000)
        self.assertIsNone(trainer.model.entropy_context)
        trainer.save_checkpoint(path)

    def test_stage4_attach_lr_smoke_eval_and_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_20k = os.path.join(tmpdir, "stage_ckpt_step20000.pth")
            self._build_precompression_20k_ckpt(ckpt_20k)

            raw_payload = torch.load(ckpt_20k, map_location="cpu")

            # Load into fresh trainer WITH Stage 4 hooks
            model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device=self.device)
            model.create_from_pcd(_make_pcd(num_pts=16), spatial_lr_scale=1.0)
            model.training_setup(self.opt_args)
            hooks = SmolFeatureCompressionHooks(SmolFeatureCompressionConfig())
            trainer = SmolStageTrainer(
                model,
                self.cams,
                self.pipe,
                SmolTrainerConfig(seed=0),
                compression_hooks=hooks,
            )
            restored_step = trainer.restore_checkpoint(raw_payload)
            self.assertEqual(restored_step, 20_000)
            self.assertIsNone(model.entropy_context)

            # Snapshot original 8-group Adam states BEFORE attaching Hash + MLP_h
            old_adam = {}
            for group in model.optimizer.param_groups:
                gname = group["name"]
                old_adam[gname] = []
                for p in group["params"]:
                    st = model.optimizer.state.get(p, {})
                    old_adam[gname].append(
                        {
                            k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
                            for k, v in st.items()
                        }
                    )

            # Baseline unquantized render before Stage 4 attachment
            with torch.no_grad():
                pre_img = render_smol(self.cams[0], model, self.pipe, trainer.bg_color, use_prefilter=True)[
                    "render"
                ].clone()

            # Initialize Stage 4 at global_step == 20000
            init_info = trainer.ensure_feature_compression_initialized()
            self.assertEqual(init_info["global_step"], 20_000)
            self.assertTrue(init_info["newly_attached"])
            self.assertIsNotNone(model.entropy_context)
            self.assertEqual(len(model.optimizer.param_groups), 10)

            # Verify original 8 groups preserved EXACT Adam states
            for group in model.optimizer.param_groups[:8]:
                gname = group["name"]
                for idx, p in enumerate(group["params"]):
                    st = model.optimizer.state.get(p, {})
                    for k, v in old_adam[gname][idx].items():
                        if torch.is_tensor(v):
                            self.assertTrue(torch.equal(st[k].cpu(), v))
                        else:
                            self.assertEqual(st[k], v)

            # Verify LR curves: old 8 groups do NOT reset at 20k; hash & mlp_h start at 0.005
            lrs_20k = model.update_learning_rate(20_000)
            self.assertAlmostEqual(lrs_20k["hash"], 0.005, places=7)
            self.assertAlmostEqual(lrs_20k["mlp_h"], 0.005, places=7)
            self.assertLess(lrs_20k["xyz"], model._lr_configs["xyz"]["lr_init"])
            self.assertGreater(lrs_20k["xyz"], model._lr_configs["xyz"]["lr_final"])

            lrs_25k = model.update_learning_rate(25_000)
            self.assertLess(lrs_25k["hash"], lrs_20k["hash"])
            self.assertGreater(lrs_25k["hash"], 1e-5)

            lrs_29999 = model.update_learning_rate(29_999)
            self.assertLess(lrs_29999["hash"], lrs_25k["hash"])
            model.update_learning_rate(20_000)

            # Verify Hash Grid actually uses {-1, +1} binary weights in forward
            bin_flat = model.entropy_context.hash_grid.get_binary_params(flat=True)
            unique_vals = set(torch.unique(bin_flat).detach().cpu().tolist())
            self.assertTrue(unique_vals.issubset({-1.0, 1.0}))

            # Verify Renderer with quantized proxy differs from unquantized render
            eval_20k = evaluate_stage4_snapshot(
                model,
                self.cams[:2],
                self.pipe,
                trainer.bg_color,
                use_prefilter=True,
                eval_unquantized=True,
            )
            self.assertIsNotNone(eval_20k["unquantized_metrics"])
            self.assertGreater(eval_20k["quantization_errors"]["feature"]["mae"], 0.0)
            self.assertGreater(eval_20k["rate_metrics"]["rate_total_bits_per_splat"], 0.0)
            self.assertTrue(torch.equal(
                render_smol(self.cams[0], model, self.pipe, trainer.bg_color, use_prefilter=True)["render"],
                pre_img,
            ))

            # Save 20000_init checkpoint
            ckpt_init = os.path.join(tmpdir, "stage_ckpt_step20000_init.pth")
            trainer.save_checkpoint(ckpt_init)

            # Track all 10 parameter groups across 5 training iterations (20000 -> 20005)
            n_before = model.num_gaussians
            xyz_before = model._xyz.detach().clone()
            feat_before = model._feature.detach().clone()
            scal_before = model._scaling_controller.detach().clone()
            mlp_before = {m: _clone_module_params(getattr(model, m)) for m in model.MLP_ATTR_NAMES}
            hash_before = _clone_module_params(model.entropy_context.hash_grid)
            mlp_h_before = _clone_module_params(model.entropy_context.mlp_h)

            entries = []
            for _ in range(5):
                entry = trainer.run_single_iteration(collect_compression_metrics=True)
                entries.append(entry)
                self.assertTrue(entry["feature_compression_enabled"])
                self.assertFalse(entry["densification_enabled"])
                self.assertFalse(entry["pruning_enabled"])
                self.assertFalse(entry["opacity_reg_enabled"])
                self.assertFalse(entry["coordinate_compression_enabled"])
                self.assertEqual(entry["lambda_opacity"], 0.0)
                self.assertEqual(entry["num_gaussians"], n_before)
                losses = entry["losses"]
                self.assertAlmostEqual(
                    losses["total_loss"],
                    losses["recon_loss"] + losses["weighted_rate_loss"],
                    places=5,
                )
                self.assertEqual(losses["rate_unit"], "bits/splat")
                self.assertIsNotNone(losses["train_psnr"])
                cm = entry["compression_metrics"]
                self.assertGreater(cm["hash_grad_norm"], 0.0)
                self.assertGreater(cm["mlp_h_grad_norm"], 0.0)

            self.assertEqual(trainer.global_step, 20_005)
            self.assertGreater(float((model._xyz.detach() - xyz_before).norm().item()), 0.0)
            self.assertGreater(float((model._feature.detach() - feat_before).norm().item()), 0.0)
            self.assertGreater(
                float((model._scaling_controller.detach() - scal_before).norm().item()), 0.0
            )
            for m in model.MLP_ATTR_NAMES:
                self.assertGreater(_module_delta(mlp_before[m], getattr(model, m)), 0.0)
            self.assertGreater(_module_delta(hash_before, model.entropy_context.hash_grid), 0.0)
            self.assertGreater(_module_delta(mlp_h_before, model.entropy_context.mlp_h), 0.0)

            # Real attribute arithmetic bitrate snapshot (non-destructive)
            bitrate = run_real_attribute_bitrate_snapshot(model, verify_decode=True)
            self.assertTrue(bitrate["decode_verification"]["feature_symbols_exact_match"])
            self.assertTrue(bitrate["decode_verification"]["scaling_symbols_exact_match"])
            self.assertGreater(bitrate["actual_bytes"]["attributes_only_bytes"], 0)
            self.assertEqual(model.num_gaussians, n_before)

            # Checkpoint roundtrip at 20005 into a brand new trainer
            ckpt_20005 = os.path.join(tmpdir, "stage_ckpt_step20005.pth")
            trainer.save_checkpoint(ckpt_20005)

            model_re = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device=self.device)
            model_re.create_from_pcd(_make_pcd(num_pts=16), spatial_lr_scale=1.0)
            model_re.training_setup(self.opt_args)
            trainer_re = SmolStageTrainer(
                model_re,
                self.cams,
                self.pipe,
                SmolTrainerConfig(seed=0),
                compression_hooks=SmolFeatureCompressionHooks(),
            )
            self.assertEqual(trainer_re.load_checkpoint(ckpt_20005), 20_005)
            self.assertEqual(len(model_re.optimizer.param_groups), 10)
            self.assertTrue(torch.equal(model_re._xyz, model._xyz))
            self.assertTrue(
                torch.equal(
                    model_re.entropy_context.hash_grid.get_latent_params(flat=True),
                    model.entropy_context.hash_grid.get_latent_params(flat=True),
                )
            )

            # Stage 5 boundary at global_step=30000 MUST still raise NotImplementedError
            trainer_re.global_step = 30_000
            with self.assertRaises(NotImplementedError):
                trainer_re.scheduler.validate_step_runnable(30_000)


if __name__ == "__main__":
    unittest.main()
