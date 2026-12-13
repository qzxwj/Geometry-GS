"""Unit tests for explicit static rotation (Stage 1-3 quat & Stage 4-5 Classical RP)."""

from __future__ import annotations

import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import Tuple

import numpy as np
import torch

from gaussian_renderer.smol_renderer import render_smol
from scene.smol_gaussian_model import SmolGaussianModel
from utils.general_utils import build_rotation
from utils.graphics_utils import BasicPointCloud, getProjectionMatrix, getWorld2View2
from utils.smol_adc import (
    SmolDensificationConfig,
    SmolPruningConfig,
    densify_and_prune_gaussians,
    densify_gaussians,
)
from utils.smol_attribute_codec import decode_attributes, encode_attributes
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
)
from utils.smol_entropy_model import SmolEntropyContextConfig, SmolProbabilityMLPConfig
from utils.smol_package_codec import (
    compare_encoder_snapshot_vs_decoded_model,
    decode_smol_package,
    export_smol_package,
    validate_final_encoding_snapshot,
)
from utils.smol_quantization import (
    SmolQuantizationConfig,
    v_rp_to_quaternion,
)


def _make_dummy_camera(cam_pos: Tuple[float, float, float] = (0.0, 0.0, 3.0), device: str = "cuda") -> SimpleNamespace:
    w, h = 64, 64
    fovx = math.radians(60.0)
    fovy = math.radians(60.0)
    R = np.eye(3, dtype=np.float32)
    T = np.array([-cam_pos[0], -cam_pos[1], -cam_pos[2]], dtype=np.float32)
    # Place points around origin and look toward -z (world z -> cam +z: flip or translate)
    # In COLMAP/3DGS, camera looks along +Z in cam coords: p_cam = R^T p_world + T, so T = [0, 0, +3] puts origin at z=+3!
    T = np.array([cam_pos[0], cam_pos[1], cam_pos[2]], dtype=np.float32)
    w2v = torch.tensor(getWorld2View2(R, T), dtype=torch.float32, device=device).transpose(0, 1)
    proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(device)
    full_proj = w2v.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    cam_center = w2v.inverse()[3, :3]
    return SimpleNamespace(
        image_width=w,
        image_height=h,
        FoVx=fovx,
        FoVy=fovy,
        world_view_transform=w2v,
        full_proj_transform=full_proj,
        camera_center=cam_center,
        original_image=torch.rand((3, h, w), dtype=torch.float32, device=device),
    )


def _make_pcd(num_pts: int = 32, seed: int = 0) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.5, 0.5, size=(num_pts, 3)).astype(np.float32)
    cols = rng.uniform(0.0, 1.0, size=(num_pts, 3)).astype(np.float32)
    norms = np.zeros_like(pts)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


class TestSmolExplicitRotation(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for Smol explicit rotation tests.")
        torch.manual_seed(42)

    def _build_model(self, n: int = 32) -> SmolGaussianModel:
        model = SmolGaussianModel(
            feat_dim=8,
            octree_depth=12,
            octree_embedding_dim=8,
            mlp_hidden_dim=32,
            octree_hidden_dim=16,
            mlp_num_layers=3,
            positional_encoding="octree",
            aabb_update_mode="dynamic",
            aabb_oob_policy="clamp",
            use_mlp_scaling=False,
            use_explicit_rotation=True,
            scale_param_mode="unordered_log",
            device="cuda",
        )
        model.create_from_pcd(_make_pcd(n), spatial_lr_scale=1.0)
        model.training_setup()
        return model

    def test_architecture_decoupling_and_view_independence(self) -> None:
        model = self._build_model(32)
        self.assertTrue(model.use_explicit_rotation)
        self.assertIsNone(model.mlp_rotation)
        self.assertIsNone(model.mlp_scaling)
        self.assertEqual(model.active_mlp_names, ("mlp_opacity", "mlp_color", "mlp_oct"))
        self.assertIsNotNone(model._explicit_rotation)
        self.assertEqual(tuple(model._explicit_rotation.shape), (32, 4))
        expected_id = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda").expand(32, 4)
        self.assertTrue(torch.allclose(model._explicit_rotation.detach(), expected_id))

        # Perturb explicit rotation to non-trivial anisotropic orientations
        with torch.no_grad():
            model._explicit_rotation.copy_(torch.randn(32, 4, device="cuda"))
            model._scaling_controller[:, 0] += 0.7
            model._scaling_controller[:, 2] -= 0.7

        pipe = SimpleNamespace(debug=False)
        bg = torch.zeros(3, device="cuda")
        cam1 = _make_dummy_camera((0.0, 0.0, 3.0))
        cam2 = _make_dummy_camera((0.5, -0.3, 3.2))

        pkg1 = render_smol(cam1, model, pipe, bg, use_prefilter=False, retain_grad=True)
        pkg2 = render_smol(cam2, model, pipe, bg, use_prefilter=False, retain_grad=False)

        # Strictly view-independent rotations
        self.assertTrue(torch.allclose(pkg1["rotations"], pkg2["rotations"], atol=1e-6))

        # Strictly decoupled from _feature: changing _feature must NOT change rotations
        rot_before = pkg1["rotations"].detach().clone()
        with torch.no_grad():
            model._feature.add_(2.5)
        pkg3 = render_smol(cam1, model, pipe, bg, use_prefilter=False)
        self.assertTrue(torch.equal(rot_before, pkg3["rotations"].detach()))

        # Backward pass flows finite non-zero gradients to _rotation
        loss = (pkg1["render"] - cam1.original_image).abs().mean()
        loss.backward()
        self.assertIsNotNone(model._explicit_rotation.grad)
        self.assertTrue(torch.isfinite(model._explicit_rotation.grad).all().item())
        self.assertGreater(float(model._explicit_rotation.grad.abs().sum().item()), 0.0)
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        model.validate_dynamic_state(check_optimizer=True)

    def test_adc_densify_prune_commit_and_checkpoint_roundtrip(self) -> None:
        model = self._build_model(24)
        pipe = SimpleNamespace(debug=False)
        bg = torch.zeros(3, device="cuda")
        cam = _make_dummy_camera((0.0, 0.0, 3.0))

        # Give diverse rotations and run 2 optimization steps so Adam state exists
        with torch.no_grad():
            model._explicit_rotation.copy_(torch.randn(24, 4, device="cuda"))
        for it in range(2):
            pkg = render_smol(cam, model, pipe, bg, use_prefilter=True, retain_grad=True)
            loss = (pkg["render"] - cam.original_image).abs().mean()
            loss.backward()
            model.update_gaussian_statistics(pkg, iteration=it, collect_grad=True, collect_opacity=True)
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

        # Densify and verify child inherits parent explicit rotation
        d_out = densify_gaussians(
            model,
            cam,
            config=SmolDensificationConfig(gradient_threshold=0.0, min_grad_observations=1),
        )
        self.assertGreater(d_out["num_added"], 0)
        model.validate_dynamic_state(check_optimizer=True)

        # Combined densify & prune
        pkg = render_smol(cam, model, pipe, bg, use_prefilter=True, retain_grad=True)
        (pkg["render"] - cam.original_image).abs().mean().backward()
        model.update_gaussian_statistics(pkg, iteration=2, collect_grad=True, collect_opacity=True)
        model.optimizer.zero_grad(set_to_none=True)
        dp_out = densify_and_prune_gaussians(
            model,
            cam,
            densify_config=SmolDensificationConfig(gradient_threshold=0.0, min_grad_observations=1),
            prune_config=SmolPruningConfig(opacity_threshold=0.5, min_opacity_observations=1, min_num_gaussians=4),
        )
        self.assertGreaterEqual(dp_out["num_after"], 4)
        model.validate_dynamic_state(check_optimizer=True)

        # Capture & restore roundtrip into fresh default model
        state = model.capture(iteration=5)
        restored = SmolGaussianModel(device="cuda")
        restored_iter = restored.restore(state)
        self.assertEqual(restored_iter, 5)
        self.assertTrue(restored.use_explicit_rotation)
        self.assertIsNone(restored.mlp_rotation)
        self.assertTrue(torch.equal(model._explicit_rotation.detach(), restored._explicit_rotation.detach()))
        restored.validate_dynamic_state(check_optimizer=True)

        with torch.no_grad():
            img1 = render_smol(cam, model, pipe, bg, use_prefilter=False)["render"]
            img2 = render_smol(cam, restored, pipe, bg, use_prefilter=False)["render"]
        self.assertTrue(torch.allclose(img1, img2, atol=1e-6))

        # Commit coordinate quantization (dedup + Morton reorder) preserves _rotation alignment
        c_out = restored.commit_coordinate_quantization(freeze_xyz=True)
        self.assertEqual(restored._explicit_rotation.shape, (c_out["num_unique"], 4))
        restored.validate_dynamic_state(check_optimizer=True)

    def test_rodrigues_conversion_sigma_and_render_invariance(self) -> None:
        pipe = SimpleNamespace(debug=False)
        bg = torch.zeros(3, device="cuda")
        cam = _make_dummy_camera((0.1, -0.2, 2.8))

        for canon_domain in ("o24", "d2"):
            model = self._build_model(48)
            with torch.no_grad():
                model._explicit_rotation.copy_(torch.randn(48, 4, device="cuda"))
                model._scaling_controller.copy_(
                    torch.randn(48, 3, device="cuda") * 0.6 - 2.0
                )
            # Run 1 optimizer step so Adam state exists prior to conversion
            pkg0 = render_smol(cam, model, pipe, bg, use_prefilter=False)
            (pkg0["render"] - cam.original_image).abs().mean().backward()
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                q_before = model.get_rotation
                s_before = model.get_scaling_controller
                R_before = build_rotation(q_before)
                S2_before = torch.diag_embed(s_before * s_before)
                sigma_before = R_before @ S2_before @ R_before.transpose(1, 2)
                img_before = render_smol(cam, model, pipe, bg, use_prefilter=False)["render"].clone()

            conv_info = model.convert_explicit_rotation_to_rodrigues(canon_domain=canon_domain)
            self.assertFalse(conv_info["already_rodrigues"])
            self.assertEqual(model.rotation_param_mode, "rodrigues_rp")
            self.assertEqual(model.attribute_decoder.explicit_rotation_mode, "rodrigues_rp")
            self.assertEqual(tuple(model._explicit_rotation.shape), (48, 3))
            self.assertLessEqual(float(model._explicit_rotation.detach().abs().max().item()), 1.0 + 1e-6)
            model.validate_dynamic_state(check_optimizer=True)

            with torch.no_grad():
                q_after = v_rp_to_quaternion(model._explicit_rotation.detach())
                s_after = model.get_scaling_controller
                if canon_domain == "o24":
                    self.assertTrue(bool((s_after[:, 0] >= s_after[:, 1] - 1e-6).all().item()))
                    self.assertTrue(bool((s_after[:, 1] >= s_after[:, 2] - 1e-6).all().item()))
                R_after = build_rotation(q_after)
                S2_after = torch.diag_embed(s_after * s_after)
                sigma_after = R_after @ S2_after @ R_after.transpose(1, 2)
                sigma_err = float((sigma_before - sigma_after).abs().max().item())
                self.assertLess(sigma_err, 1e-5, f"Sigma mismatch for {canon_domain}: {sigma_err}")

                img_after = render_smol(cam, model, pipe, bg, use_prefilter=False)["render"]
                img_err = float((img_before - img_after).abs().max().item())
                self.assertLess(img_err, 1e-5, f"Render mismatch for {canon_domain}: {img_err}")

            # Capture / restore roundtrip preserves rodrigues_rp mode & exact rendering
            state = model.capture(iteration=20000)
            restored = SmolGaussianModel(device="cuda")
            restored.restore(state)
            self.assertTrue(restored.use_explicit_rotation)
            self.assertEqual(restored.rotation_param_mode, "rodrigues_rp")
            self.assertEqual(tuple(restored._explicit_rotation.shape), (48, 3))
            with torch.no_grad():
                img_rest = render_smol(cam, restored, pipe, bg, use_prefilter=False)["render"]
            self.assertTrue(torch.allclose(img_after, img_rest, atol=1e-6))

    def test_stage4_stage5_rp_entropy_training_and_package_roundtrip(self) -> None:
        model = self._build_model(40)
        with torch.no_grad():
            model._explicit_rotation.copy_(torch.randn(40, 4, device="cuda"))
            model._scaling_controller.copy_(torch.randn(40, 3, device="cuda") * 0.4 - 2.2)

        pipe = SimpleNamespace(debug=False)
        bg = torch.zeros(3, device="cuda")
        cam = _make_dummy_camera((0.0, 0.0, 3.0))

        hooks = SmolCoordinateCompressionHooks(
            SmolCoordinateCompressionConfig(
                quant_config=SmolQuantizationConfig(
                    rate_loss_norm_mode="per_element",
                    rate_loss_ref_channels=11,
                ),
                entropy_context_config=SmolEntropyContextConfig(
                    mlp_config=SmolProbabilityMLPConfig(
                        feat_dim=8,
                        q_base_feature=0.11,
                        q_base_scaling=0.04,
                        rotation_dim=3,
                        q_base_rotation=0.08,
                    ),
                    lr_start_step=20002,
                ),
                feature_nll_start_step=20002,
                rotation_canon_domain="o24",
                octree_depth=12,
                dedup_policy="first",
                freeze_xyz=True,
            )
        )

        # Enter Stage 4: converts quat -> Classical RP & attaches Hash + MLP_h (output_dim=31)
        enter4 = hooks.on_enter_feature_compression(model, global_step=20000)
        self.assertEqual(model.rotation_param_mode, "rodrigues_rp")
        self.assertIsNotNone(enter4["rotation_conversion"])
        self.assertEqual(model.entropy_context.mlp_h.config.rotation_dim, 3)
        self.assertEqual(model.entropy_context.mlp_h.config.output_dim, 31)
        model.validate_dynamic_state(check_optimizer=True)

        # 2 Stage 4 noise-warmup steps (20000, 20001)
        gen = torch.Generator(device="cuda").manual_seed(123)
        for step in (20000, 20001):
            batch = hooks.prepare_feature_compression_step(model, global_step=step, generator=gen)
            self.assertTrue(batch.lower_bound_stats.get("nll_warmup", False))
            self.assertIsNotNone(batch.quantized_rotation)
            self.assertEqual(float(batch.rate_loss.item()), 0.0)
            pkg = render_smol(
                cam,
                model,
                pipe,
                bg,
                use_prefilter=False,
                override_feature=batch.quantized_feature,
                override_scaling_controller=batch.effective_scaling_controller,
                override_rotation=batch.quantized_rotation,
            )
            loss = (pkg["render"] - cam.original_image).abs().mean()
            loss.backward()
            self.assertIsNotNone(model._explicit_rotation.grad)
            self.assertTrue(torch.isfinite(model._explicit_rotation.grad).all().item())
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

        # 2 Stage 4 NLL rate-distortion steps (20002, 20003)
        for step in (20002, 20003):
            batch = hooks.prepare_feature_compression_step(model, global_step=step, generator=gen)
            self.assertFalse(batch.lower_bound_stats.get("nll_warmup", False))
            self.assertIsNotNone(batch.rate_r)
            self.assertGreater(float(batch.rate_r.item()), 0.0)
            # Check exact 11-channel reference denominator: rate_r == bits_r.sum() / (N * 11)
            expected_rate_r = float((-torch.log2(batch.likelihood_r)).sum().item()) / float(
                model.num_gaussians * 11
            )
            self.assertAlmostEqual(float(batch.rate_r.item()), expected_rate_r, places=4)

            pkg = render_smol(
                cam,
                model,
                pipe,
                bg,
                use_prefilter=False,
                override_feature=batch.quantized_feature,
                override_scaling_controller=batch.effective_scaling_controller,
                override_rotation=batch.quantized_rotation,
            )
            loss = (pkg["render"] - cam.original_image).abs().mean() + 5e-4 * batch.rate_loss
            loss.backward()
            self.assertIsNotNone(model._explicit_rotation.grad)
            self.assertTrue(torch.isfinite(model._explicit_rotation.grad).all().item())
            self.assertGreater(float(model._explicit_rotation.grad.abs().sum().item()), 0.0)
            mlp_h_grad = sum(
                float(p.grad.abs().sum().item())
                for p in model.entropy_context.mlp_h.parameters()
                if p.grad is not None
            )
            self.assertGreater(mlp_h_grad, 0.0)
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

        # Enter Stage 5: coordinate quantization + dedup + Morton reorder + xyz freeze
        hooks.on_enter_coordinate_compression(model, global_step=30000)
        self.assertTrue(model.geometry_committed)
        self.assertTrue(model.xyz_frozen)
        self.assertEqual(tuple(model._explicit_rotation.shape), (model.num_gaussians, 3))
        model.validate_dynamic_state(check_optimizer=True)

        # 2 Stage 5 finetune steps
        for step in (30000, 30001):
            batch = hooks.prepare_feature_compression_step(model, global_step=step, generator=gen)
            pkg = render_smol(
                cam,
                model,
                pipe,
                bg,
                use_prefilter=False,
                override_feature=batch.quantized_feature,
                override_scaling_controller=batch.effective_scaling_controller,
                override_rotation=batch.quantized_rotation,
            )
            loss = (pkg["render"] - cam.original_image).abs().mean() + 5e-4 * batch.rate_loss
            loss.backward()
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

        snap = validate_final_encoding_snapshot(model)
        self.assertTrue(snap["use_explicit_rotation"])
        self.assertEqual(snap["rotation_param_mode"], "rodrigues_rp")

        # Full real float16 package export -> decode -> bit-exact & render-exact verification
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "explicit_rot_fp16.zip")
            enc_out = export_smol_package(model=model, zip_path=zip_path, mlp_dtype="float16")
            self.assertIn("rotations.smolac", enc_out["manifest"]["files"])
            self.assertIsNone(enc_out["manifest"]["network_dtype"]["mlp_rotation"])
            self.assertIsNone(enc_out["manifest"]["network_dtype"]["mlp_scaling"])
            self.assertGreater(enc_out["size_breakdown"]["bits_per_splat"]["rotation"], 0.0)

            dec_out = decode_smol_package(zip_path=zip_path, device="cuda")
            dec_model = dec_out["model"]
            self.assertTrue(dec_model.use_explicit_rotation)
            self.assertEqual(dec_model.rotation_param_mode, "rodrigues_rp")
            self.assertEqual(dec_model.active_mlp_names, ("mlp_opacity", "mlp_color", "mlp_oct"))

            cmp_res = compare_encoder_snapshot_vs_decoded_model(
                enc_out=enc_out,
                dec_out=dec_out,
                test_cams=[cam],
                pipe=pipe,
                bg_color=bg,
                use_prefilter=False,
            )
            self.assertTrue(cmp_res["feature_symbols_exact"])
            self.assertTrue(cmp_res["scaling_symbols_exact"])
            self.assertTrue(cmp_res["rotation_symbols_exact"])
            self.assertTrue(cmp_res["rotation_int_cdf_exact"])
            self.assertLess(cmp_res["rendered_image_max_abs_diff"], 1e-6)

            # Direct encode/decode check of rotations.smolac arithmetic stream
            ep = enc_out["entropy_params"]
            r_bytes, _ = encode_attributes(
                symbols=enc_out["rotation_symbols"],
                mean=ep.rotation_mean,
                std=ep.rotation_std,
                step=ep.rotation_step,
            )
            dec_syms, dec_vals, _ = decode_attributes(
                payload=r_bytes,
                mean=ep.rotation_mean,
                std=ep.rotation_std,
                step=ep.rotation_step,
                expected_shape=tuple(enc_out["rotation_symbols"].shape),
            )
            self.assertTrue(torch.equal(dec_syms, enc_out["rotation_symbols"]))
            self.assertTrue(torch.allclose(dec_vals, enc_out["quantized_rotation"], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
