"""Unit tests for Step 5.6 Smol-GS Opacity Regularization and loss combination."""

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
from utils.loss_utils import l1_loss, ssim
from utils.smol_adc import (
    SmolLossConfig,
    SmolOpacityRegularizationConfig,
    compute_opacity_regularization,
    compute_opacity_regularization_from_tensor,
    compute_smol_training_loss,
)


def _make_camera(width: int = 64, height: int = 64, device: str = "cuda") -> Camera:
    rot = np.eye(3, dtype=np.float32)
    trans = np.array([0.0, 0.0, 4.0], dtype=np.float32)
    image = torch.full((3, height, width), 0.25, dtype=torch.float32)
    return Camera(
        colmap_id=0,
        R=rot,
        T=trans,
        FoVx=0.9,
        FoVy=0.9,
        image=image,
        gt_alpha_mask=None,
        image_name="opa_cam",
        uid=0,
        data_device=device,
    )


def _make_pipe() -> PipelineParams:
    parser = argparse.ArgumentParser()
    return PipelineParams(parser).extract(argparse.Namespace())


def _make_opt_args() -> OptimizationParams:
    parser = argparse.ArgumentParser()
    return OptimizationParams(parser).extract(argparse.Namespace())


def _build_model(
    points: np.ndarray,
    positional_encoding: str = "octree",
) -> SmolGaussianModel:
    torch.manual_seed(31415)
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
    gen = torch.Generator(device="cuda").manual_seed(987)
    model.create_from_pcd(pcd, spatial_lr_scale=1.0, generator=gen)
    model.training_setup(_make_opt_args())
    return model


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for opacity regularization tests")
class TestSmolOpacityRegularization(unittest.TestCase):
    """Tests A-E for Eq. (8) opacity sum regularization and loss combination."""

    def test_a_manual_numeric_and_loss_combination(self) -> None:
        opacities = torch.tensor([[0.1], [0.2], [0.3]], dtype=torch.float32, device="cuda")
        opa_loss, weighted = compute_opacity_regularization_from_tensor(opacities, lambda_opacity=3e-7)
        self.assertAlmostEqual(float(opa_loss.item()), 0.6, places=6)
        self.assertAlmostEqual(float(weighted.item()), 1.8e-7, places=13)

        # Verify loss combination with enable_opacity_reg=False vs True and SSIM_loss = 1 - SSIM.
        points = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.0]], dtype=np.float32)
        model = _build_model(points, positional_encoding="octree")
        cam = _make_camera()
        pipe = _make_pipe()
        bg = torch.zeros((3,), device="cuda", dtype=torch.float32)

        pkg = render_smol(cam, model, pipe, bg, use_prefilter=True, return_octree_code=True)
        gt = cam.original_image.to(pkg["render"].device)
        expected_l1 = l1_loss(pkg["render"], gt)
        expected_ssim = ssim(pkg["render"], gt)
        expected_recon = 0.8 * expected_l1 + 0.2 * (1.0 - expected_ssim)

        loss_off = compute_smol_training_loss(
            pkg["render"],
            gt,
            model=model,
            viewpoint_camera=cam,
            render_pkg=pkg,
            config=SmolLossConfig(lambda_ssim=0.2, enable_opacity_reg=False),
        )
        self.assertIsNone(loss_off["opacity_loss"])
        self.assertIsNone(loss_off["weighted_opacity_loss"])
        self.assertTrue(torch.allclose(loss_off["total_loss"], expected_recon, atol=1e-7))

        loss_on = compute_smol_training_loss(
            pkg["render"],
            gt,
            model=model,
            viewpoint_camera=cam,
            render_pkg=pkg,
            config=SmolLossConfig(
                lambda_ssim=0.2,
                enable_opacity_reg=True,
                opacity_reg=SmolOpacityRegularizationConfig(lambda_opacity=3e-7),
            ),
        )
        self.assertAlmostEqual(
            float(loss_on["weighted_opacity_loss"].item()),
            3e-7 * float(loss_on["opacity_loss"].item()),
            places=12,
        )
        self.assertTrue(
            torch.allclose(
                loss_on["total_loss"],
                expected_recon + loss_on["weighted_opacity_loss"],
                atol=1e-7,
            )
        )

    def test_b_sum_vs_mean_scaling(self) -> None:
        base_pts = np.random.default_rng(1).uniform(-0.3, 0.3, size=(10, 3)).astype(np.float32)
        rep_pts = np.concatenate([base_pts, base_pts, base_pts, base_pts], axis=0)
        cam = _make_camera()

        # Use identical decoder weights & octree mode=none so view-dependent opacity is duplicated 4x.
        m1 = _build_model(base_pts, positional_encoding="none")
        m4 = _build_model(rep_pts, positional_encoding="none")
        with torch.no_grad():
            m4._feature.copy_(m1._feature.repeat(4, 1))
            m4._scaling_controller.copy_(m1._scaling_controller.repeat(4, 1))

        out1 = compute_opacity_regularization(m1, cam, config=SmolOpacityRegularizationConfig())
        out4 = compute_opacity_regularization(m4, cam, config=SmolOpacityRegularizationConfig())
        ratio = float(out4["opacity_loss"].item() / out1["opacity_loss"].item())
        self.assertAlmostEqual(ratio, 4.0, places=5)

    def test_c_gradient_propagation_to_feature_xyz_mlp_o_and_mlp_oct(self) -> None:
        points = np.array(
            [[-0.3, 0.1, 0.0], [0.2, -0.2, 0.1], [0.1, 0.3, -0.1]],
            dtype=np.float32,
        )
        model = _build_model(points, positional_encoding="octree")
        cam = _make_camera()

        out = compute_opacity_regularization(
            model=model,
            viewpoint_camera=cam,
            render_pkg=None,
            config=SmolOpacityRegularizationConfig(lambda_opacity=1.0),
        )
        out["weighted_opacity_loss"].backward()

        self.assertIsNotNone(model._feature.grad)
        self.assertTrue(torch.isfinite(model._feature.grad).all().item())
        self.assertGreater(float(model._feature.grad.abs().sum().item()), 0.0)

        self.assertIsNotNone(model._xyz.grad)
        self.assertTrue(torch.isfinite(model._xyz.grad).all().item())
        self.assertGreater(float(model._xyz.grad.abs().sum().item()), 0.0)

        # Scaling controller and non-opacity heads should receive no gradients from opacity reg.
        self.assertIsNone(model._scaling_controller.grad)
        for head_name in ("mlp_color", "mlp_rotation", "mlp_scaling"):
            for p in getattr(model.attribute_decoder, head_name).parameters():
                self.assertIsNone(p.grad)

        for head_name in ("mlp_opacity", "mlp_oct"):
            grad_sum = sum(
                float(p.grad.abs().sum().item())
                for p in getattr(model.attribute_decoder, head_name).parameters()
                if p.grad is not None
            )
            self.assertGreater(grad_sum, 0.0, f"Expected non-zero grad for {head_name}")

    def test_d_prefilter_full_coverage_equivalence_and_visible_only_warning(self) -> None:
        # 4 in-frustum Gaussians (cam at z=-4 looking +z) + 4 behind camera (z=-30, unseen).
        points = np.array(
            [
                [-0.2, -0.2, 0.0],
                [0.2, -0.2, 0.1],
                [-0.1, 0.2, -0.1],
                [0.2, 0.2, 0.0],
                [-1.0, 0.0, -30.0],
                [1.0, 0.5, -32.0],
                [0.0, -1.0, -28.0],
                [0.5, 1.0, -35.0],
            ],
            dtype=np.float32,
        )
        model = _build_model(points, positional_encoding="octree")
        cam = _make_camera()
        pipe = _make_pipe()
        bg = torch.zeros((3,), device="cuda", dtype=torch.float32)

        # 1. Exact reference path: use_prefilter=False decodes all N=8 points.
        model.optimizer.zero_grad(set_to_none=True)
        pkg_ref = render_smol(cam, model, pipe, bg, use_prefilter=False)
        self.assertEqual(pkg_ref["num_rendered"], 8)
        ref_out = compute_opacity_regularization(
            model,
            cam,
            render_pkg=pkg_ref,
            config=SmolOpacityRegularizationConfig(lambda_opacity=3e-7, mode="full"),
        )
        self.assertEqual(ref_out["num_reused_from_render"], 8)
        self.assertEqual(ref_out["num_computed_unseen"], 0)
        ref_out["opacity_loss"].backward()

        ref_xyz_grad = model._xyz.grad.detach().clone()
        ref_feat_grad = model._feature.grad.detach().clone()
        ref_mlp_o_grads = [
            p.grad.detach().clone() for p in model.attribute_decoder.mlp_opacity.parameters()
        ]
        ref_mlp_oct_grads = [
            p.grad.detach().clone() for p in model.attribute_decoder.mlp_oct.parameters()
        ]

        # 2. Prefiltered path: use_prefilter=True + return_octree_code=True.
        model.optimizer.zero_grad(set_to_none=True)
        pkg_pre = render_smol(
            cam, model, pipe, bg, use_prefilter=True, return_octree_code=True
        )
        self.assertLess(pkg_pre["num_rendered"], 8)
        self.assertEqual(pkg_pre["num_rendered"], 4)

        pre_out = compute_opacity_regularization(
            model,
            cam,
            render_pkg=pkg_pre,
            config=SmolOpacityRegularizationConfig(lambda_opacity=3e-7, mode="full"),
        )
        self.assertEqual(pre_out["num_total"], 8)
        self.assertEqual(pre_out["num_reused_from_render"], 4)
        self.assertEqual(pre_out["num_computed_unseen"], 4)
        self.assertTrue(
            torch.allclose(pre_out["opacity_loss"], ref_out["opacity_loss"], atol=1e-5, rtol=1e-5)
        )
        pre_out["opacity_loss"].backward()

        self.assertTrue(torch.allclose(model._xyz.grad, ref_xyz_grad, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(model._feature.grad, ref_feat_grad, atol=1e-5, rtol=1e-5))
        for g_ref, p in zip(ref_mlp_o_grads, model.attribute_decoder.mlp_opacity.parameters()):
            self.assertTrue(torch.allclose(p.grad, g_ref, atol=1e-5, rtol=1e-5))
        for g_ref, p in zip(ref_mlp_oct_grads, model.attribute_decoder.mlp_oct.parameters()):
            self.assertTrue(torch.allclose(p.grad, g_ref, atol=1e-5, rtol=1e-5))

        # 3. Non-paper visible_only mode must warn and yield strictly smaller loss.
        model.optimizer.zero_grad(set_to_none=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            vis_only_out = compute_opacity_regularization(
                model,
                cam,
                render_pkg=pkg_pre,
                config=SmolOpacityRegularizationConfig(lambda_opacity=3e-7, mode="visible_only"),
            )
        self.assertTrue(any("NON_PAPER_APPROXIMATION" in str(w.message) for w in caught))
        self.assertLess(float(vis_only_out["opacity_loss"].item()), float(ref_out["opacity_loss"].item()))

    def test_e_chunking_and_checkpointing_consistency(self) -> None:
        rng = np.random.default_rng(42)
        points = rng.uniform(-2.0, 2.0, size=(20000, 3)).astype(np.float32)
        model = _build_model(points, positional_encoding="octree")
        cam = _make_camera()
        octree_code = model.compute_octree_positional_code()

        # 1. Unchunked baseline.
        model.optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        out_full = compute_opacity_regularization(
            model,
            cam,
            render_pkg=None,
            config=SmolOpacityRegularizationConfig(
                lambda_opacity=3e-7, chunk_size=None, use_checkpoint=False
            ),
            octree_code=octree_code,
        )
        out_full["opacity_loss"].backward()
        mem_full = torch.cuda.max_memory_allocated()
        g_xyz_full = model._xyz.grad.detach().clone()
        g_feat_full = model._feature.grad.detach().clone()
        g_mlpo_full = [p.grad.detach().clone() for p in model.attribute_decoder.mlp_opacity.parameters()]
        g_oct_full = [p.grad.detach().clone() for p in model.attribute_decoder.mlp_oct.parameters()]

        # 2. Chunked (chunk_size=4096) without checkpointing.
        model.optimizer.zero_grad(set_to_none=True)
        out_chunk = compute_opacity_regularization(
            model,
            cam,
            render_pkg=None,
            config=SmolOpacityRegularizationConfig(
                lambda_opacity=3e-7, chunk_size=4096, use_checkpoint=False
            ),
            octree_code=octree_code,
        )
        out_chunk["opacity_loss"].backward()
        self.assertTrue(
            torch.allclose(out_chunk["opacity_loss"], out_full["opacity_loss"], atol=1e-2, rtol=1e-5)
        )
        self.assertTrue(torch.allclose(model._xyz.grad, g_xyz_full, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(model._feature.grad, g_feat_full, atol=1e-4, rtol=1e-4))
        for gr, p in zip(g_mlpo_full, model.attribute_decoder.mlp_opacity.parameters()):
            self.assertTrue(torch.allclose(p.grad, gr, atol=1e-3, rtol=1e-4))
        for gr, p in zip(g_oct_full, model.attribute_decoder.mlp_oct.parameters()):
            self.assertTrue(torch.allclose(p.grad, gr, atol=1e-3, rtol=1e-4))

        # 3. Chunked + gradient checkpointing (chunk_size=4096, use_checkpoint=True).
        model.optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        out_ckpt = compute_opacity_regularization(
            model,
            cam,
            render_pkg=None,
            config=SmolOpacityRegularizationConfig(
                lambda_opacity=3e-7, chunk_size=4096, use_checkpoint=True
            ),
            octree_code=octree_code,
        )
        out_ckpt["opacity_loss"].backward()
        mem_ckpt = torch.cuda.max_memory_allocated()

        self.assertTrue(
            torch.allclose(out_ckpt["opacity_loss"], out_full["opacity_loss"], atol=1e-2, rtol=1e-5)
        )
        self.assertTrue(torch.allclose(model._xyz.grad, g_xyz_full, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(model._feature.grad, g_feat_full, atol=1e-4, rtol=1e-4))
        for gr, p in zip(g_mlpo_full, model.attribute_decoder.mlp_opacity.parameters()):
            self.assertTrue(torch.allclose(p.grad, gr, atol=1e-3, rtol=1e-4))
        for gr, p in zip(g_oct_full, model.attribute_decoder.mlp_oct.parameters()):
            self.assertTrue(torch.allclose(p.grad, gr, atol=1e-3, rtol=1e-4))
        self.assertLessEqual(mem_ckpt, mem_full)

    def test_f_trainer_detach_shared_mlps_for_opacity_reg(self) -> None:
        from unittest.mock import patch
        from utils.smol_adc import SmolDensificationConfig, SmolPruningConfig
        from utils.smol_scheduler import (
            SmolStageScheduleConfig,
            SmolStageTrainer,
            SmolTrainerConfig,
        )
        import utils.smol_scheduler as smol_sched_mod

        points = np.array(
            [
                [-0.2, -0.2, 0.0],
                [0.2, -0.2, 0.1],
                [-0.1, 0.2, -0.1],
                [0.2, 0.2, 0.0],
                [-1.0, 0.0, -30.0],
                [1.0, 0.5, -32.0],
            ],
            dtype=np.float32,
        )
        cam = _make_camera()
        pipe = _make_pipe()
        sched = SmolStageScheduleConfig(
            warmup_end=1,
            densification_end=2,
            compaction_end=10,
            feature_compression_end=12,
            coordinate_compression_end=14,
            densify_interval=5,
            prune_interval=5,
            lambda_ssim=0.2,
            lambda_opacity=3e-7,
            lambda_q=5e-4,
            lr_decay_max_steps=100,
        )

        torch.manual_seed(123)
        torch.cuda.manual_seed_all(123)
        model = _build_model(points, positional_encoding="octree")
        cfg = SmolTrainerConfig(
            schedule=sched,
            densify=SmolDensificationConfig(min_grad_observations=1),
            prune=SmolPruningConfig(invisible_steps_threshold=10),
            opacity_reg=SmolOpacityRegularizationConfig(
                lambda_opacity=3e-7,
                chunk_size=4,
                use_checkpoint=True,
                mode="full",
                detach_shared_mlps=True,
            ),
            use_prefilter=True,
            require_octree_pe=True,
        )
        trainer = SmolStageTrainer(model, [cam], pipe, cfg)
        # Advance step 0 (WARMUP) and step 1 (DENSIFICATION) without triggering ADC (interval=5).
        trainer.run_single_iteration(collect_compression_metrics=False)
        trainer.run_single_iteration(collect_compression_metrics=False)

        # Snapshot state right before COMPACTION step 2 for standalone reference check.
        ref_xyz_snap = model._xyz.detach().clone()
        ref_feature_snap = model._feature.detach().clone()
        ref_s_snap = model._scaling_controller.detach().clone()
        ref_dec_state = {k: v.detach().clone() for k, v in model.attribute_decoder.state_dict().items()}

        pre_grads = {}
        post_grads = {}
        orig_compute_opa = smol_sched_mod.compute_opacity_regularization
        orig_step = model.optimizer.step

        def _spy_compute_opa(*args, **kwargs):
            # Runs strictly after recon_loss.backward() and before L_o.backward().
            pre_grads["mlp_opacity"] = [
                p.grad.detach().clone() for p in model.mlp_opacity.parameters()
            ]
            pre_grads["mlp_oct"] = [
                p.grad.detach().clone() for p in model.mlp_oct.parameters()
            ]
            pre_grads["feature"] = model._feature.grad.detach().clone()
            for p in model.mlp_opacity.parameters():
                self.assertFalse(p.requires_grad)
            for p in model.mlp_oct.parameters():
                self.assertFalse(p.requires_grad)
            return orig_compute_opa(*args, **kwargs)

        def _wrapped_step(*args, **kwargs):
            # Runs strictly after L_o.backward().
            post_grads["mlp_opacity"] = [
                p.grad.detach().clone() for p in model.mlp_opacity.parameters()
            ]
            post_grads["mlp_oct"] = [
                p.grad.detach().clone() for p in model.mlp_oct.parameters()
            ]
            post_grads["feature"] = model._feature.grad.detach().clone()
            return orig_step(*args, **kwargs)

        model.optimizer.step = _wrapped_step
        with patch.object(smol_sched_mod, "compute_opacity_regularization", side_effect=_spy_compute_opa):
            entry = trainer.run_single_iteration(collect_compression_metrics=True)

        for mod in (model.mlp_opacity, model.mlp_oct):
            for p in mod.parameters():
                self.assertTrue(p.requires_grad)

        self.assertEqual(entry["current_stage"], "COMPACTION")
        self.assertGreater(float(entry["losses"]["weighted_opacity_loss"]), 0.0)

        for g_post, g_pre in zip(post_grads["mlp_opacity"], pre_grads["mlp_opacity"]):
            self.assertEqual(float((g_post - g_pre).abs().max().item()), 0.0)
        for g_post, g_pre in zip(post_grads["mlp_oct"], pre_grads["mlp_oct"]):
            self.assertEqual(float((g_post - g_pre).abs().max().item()), 0.0)

        # Standalone full Eq. (8) opacity loss on identical step-2 pre-step state must equal feature delta.
        ref_model = _build_model(points, positional_encoding="octree")
        with torch.no_grad():
            ref_model._xyz.copy_(ref_xyz_snap)
            ref_model._feature.copy_(ref_feature_snap)
            ref_model._scaling_controller.copy_(ref_s_snap)
        ref_model.attribute_decoder.load_state_dict(ref_dec_state)
        ref_model.update_aabb()
        ref_model.optimizer.zero_grad(set_to_none=True)
        opa_out = compute_opacity_regularization(
            ref_model,
            cam,
            render_pkg=None,
            config=SmolOpacityRegularizationConfig(
                lambda_opacity=3e-7, chunk_size=4, use_checkpoint=True, mode="full"
            ),
        )
        opa_out["weighted_opacity_loss"].backward()
        feat_delta = post_grads["feature"] - pre_grads["feature"]
        self.assertTrue(torch.allclose(feat_delta, ref_model._feature.grad, atol=1e-7, rtol=1e-5))
        self.assertGreater(float(feat_delta.abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
