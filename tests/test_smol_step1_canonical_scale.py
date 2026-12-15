"""Unit and CUDA integration tests for Geometry-GS Step 1:
Removing MLP_s, native canonical ordered scale (l1, d12, d23), and dual-step MLP_h (Q_s1, Q_delta).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arguments import ModelParams, PipelineParams
from gaussian_renderer.smol_renderer import decode_abstract_gaussians, render_smol
from scene.cameras import Camera
from scene.smol_attribute_decoder import SmolAttributeDecoder
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.rd_experiment_manager import (
    build_train_command,
    load_rd_protocol,
    resolve_experiment_config,
)
from utils.smol_adc import (
    SmolDensificationConfig,
    decode_parent_render_attributes,
    densify_gaussians,
)
from utils.smol_attribute_codec import (
    deserialize_mlp_h_weights,
    serialize_mlp_h_weights,
)
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
    evaluate_stage5_boundary_abcd,
    export_stage5_bitstreams,
)
from utils.smol_dedup import build_geometry_compression_snapshot
from utils.smol_entropy_model import (
    SmolEntropyContextConfig,
    SmolEntropyContextModel,
    SmolProbabilityMLP,
    SmolProbabilityMLPConfig,
)
from utils.smol_feature_compression import (
    SmolFeatureCompressionConfig,
    SmolFeatureCompressionHooks,
    run_real_attribute_bitrate_snapshot,
)
from utils.smol_package_codec import (
    compare_encoder_snapshot_vs_decoded_model,
    decode_smol_package,
    deserialize_decoder_mlps,
    export_smol_package,
    serialize_decoder_mlps,
)
from utils.smol_quantization import (
    SmolQuantizationConfig,
    activate_quantized_scaling_controller,
    canonical_scale_raw_to_log_scales,
    compute_gaussian_nll_rate_loss,
    log_scales_to_canonical_raw,
    prepare_compression_batch,
    project_canonical_scale_raw,
)
from utils.smol_scheduler import (
    SmolStageScheduleConfig,
    SmolStageTrainer,
    SmolTrainerConfig,
)


def _make_pcd(num_pts: int = 48, seed: int = 19) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-0.7, -0.7, -0.4], [0.7, 0.7, 0.4], size=(num_pts, 3)).astype(np.float32)
    cols = rng.uniform(0.1, 0.9, size=(num_pts, 3)).astype(np.float32)
    norms = np.zeros_like(pts, dtype=np.float32)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


def _make_camera(idx: int = 0, width: int = 48, height: int = 48, device: str = "cuda") -> Camera:
    rng = np.random.default_rng(idx + 303)
    gt_np = rng.uniform(0.05, 0.95, size=(3, height, width)).astype(np.float32)
    fov_rad = math.radians(60.0)
    angle = 0.25 * idx
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    return Camera(
        colmap_id=idx,
        R=rot,
        T=np.array([0.0, 0.0, 3.5], dtype=np.float32),
        FoVx=fov_rad,
        FoVy=fov_rad,
        image=torch.from_numpy(gt_np),
        gt_alpha_mask=None,
        image_name=f"cam_{idx}",
        uid=idx,
        data_device=device,
    )


def _default_pipe():
    parser = argparse.ArgumentParser(add_help=False)
    pp = PipelineParams(parser)
    return pp.extract(parser.parse_args([]))


class TestSmolStep1CanonicalScale(unittest.TestCase):
    def test_canonical_scale_math_roundtrip_and_gradients(self) -> None:
        raw_logs = torch.tensor(
            [
                [-3.0, -1.0, -2.0],
                [0.5, 0.5, 0.5],
                [-4.5, -1.2, -5.0],
            ],
            dtype=torch.float32,
        )
        canon = log_scales_to_canonical_raw(raw_logs)
        self.assertTrue(bool((canon[:, 1:] >= 0.0).all().item()))
        reconstructed_logs = canonical_scale_raw_to_log_scales(canon, clamp_deltas_nonneg=True)
        expected_sorted = torch.sort(raw_logs, dim=-1, descending=True).values
        self.assertTrue(torch.allclose(reconstructed_logs, expected_sorted, atol=1e-6))

        # Noisy negative deltas are clamped to 0 when clamp_deltas_nonneg=True
        noisy = torch.tensor([[-2.0, -0.3, 0.5], [-1.0, 0.4, -0.2]], dtype=torch.float32)
        phys_clamped = activate_quantized_scaling_controller(
            noisy,
            check_finite=True,
            scale_param_mode="canonical_ordered",
            clamp_deltas_nonneg=True,
        )
        self.assertTrue(bool((phys_clamped[:, 0] >= phys_clamped[:, 1]).all().item()))
        self.assertTrue(bool((phys_clamped[:, 1] >= phys_clamped[:, 2]).all().item()))
        self.assertAlmostEqual(float(phys_clamped[0, 0].item()), math.exp(-2.0), places=6)
        self.assertAlmostEqual(float(phys_clamped[0, 1].item()), math.exp(-2.0), places=6)
        self.assertAlmostEqual(float(phys_clamped[0, 2].item()), math.exp(-2.5), places=6)

        # Autograd Jacobian verification on interior positive deltas
        z = torch.tensor([[-1.5, 0.6, 0.8]], dtype=torch.float32, requires_grad=True)
        logs = canonical_scale_raw_to_log_scales(z, clamp_deltas_nonneg=True)
        weights = torch.tensor([[1.0, 2.0, 4.0]], dtype=torch.float32)
        (logs * weights).sum().backward()
        # d/dl1 = 1 + 2 + 4 = 7; d/dd12 = -2 - 4 = -6; d/dd23 = -4
        self.assertTrue(torch.allclose(z.grad, torch.tensor([[7.0, -6.0, -4.0]]), atol=1e-6))

    def test_canonical_scale_projection_indoor_and_outdoor(self) -> None:
        raw = torch.tensor(
            [
                [10.0, -2.0, 9.0],   # l1 > max_log, d12 < 0, d23 > cap
                [-15.0, 3.0, 4.0],   # l1 < min_log -> eff_cap = 0 -> d12 = d23 = 0
                [-10.0, 3.0, 3.0],   # l1 - min_log = 2.0 < cap -> proportional scale to sum=2.0
                [1.0, 4.0, 6.0],     # delta_sum = 10 > cap -> proportional scale to cap
                [0.0, 0.5, 0.5],     # already valid -> unchanged
            ],
            dtype=torch.float32,
        )

        # Outdoor: max_log=5.0, max_log_aspect=8.0 -> cap = min(ln 500, 8.0) = ln 500
        proj_out = project_canonical_scale_raw(raw, min_log=-12.0, max_log=5.0, max_log_aspect=8.0)
        cap_out = math.log(500.0)
        self.assertTrue(bool((proj_out[:, 0] >= -12.0).all().item()))
        self.assertTrue(bool((proj_out[:, 0] <= 5.0).all().item()))
        self.assertTrue(bool((proj_out[:, 1:] >= 0.0).all().item()))
        self.assertTrue(bool(((proj_out[:, 1] + proj_out[:, 2]) <= cap_out + 1e-6).all().item()))
        logs_out = canonical_scale_raw_to_log_scales(proj_out, clamp_deltas_nonneg=True)
        self.assertTrue(bool((logs_out >= -12.0 - 1e-6).all().item()))
        self.assertTrue(bool((logs_out[:, 0] >= logs_out[:, 1]).all().item()))
        self.assertTrue(bool((logs_out[:, 1] >= logs_out[:, 2]).all().item()))
        # Row 2: l1=-10, min_log=-12 => d12=1.0, d23=1.0
        self.assertTrue(torch.allclose(proj_out[2], torch.tensor([-10.0, 1.0, 1.0]), atol=1e-6))
        # Row 3: ratio 4:6 preserved under cap_out
        self.assertAlmostEqual(float(proj_out[3, 1].item()), 0.4 * cap_out, places=5)
        self.assertAlmostEqual(float(proj_out[3, 2].item()), 0.6 * cap_out, places=5)
        # Row 4 unchanged
        self.assertTrue(torch.equal(proj_out[4], raw[4]))

        # Indoor: max_log=3.0, max_log_aspect=6.0 -> cap = min(ln 500, 6.0) = 6.0
        proj_in = project_canonical_scale_raw(raw, min_log=-12.0, max_log=3.0, max_log_aspect=6.0)
        self.assertTrue(bool((proj_in[:, 0] <= 3.0).all().item()))
        self.assertTrue(bool(((proj_in[:, 1] + proj_in[:, 2]) <= 6.0 + 1e-6).all().item()))
        self.assertAlmostEqual(float(proj_in[3, 1].item()), 2.4, places=5)
        self.assertAlmostEqual(float(proj_in[3, 2].item()), 3.6, places=5)

    def test_decoder_without_mlp_scaling_zero_params_and_serialization(self) -> None:
        dec5 = SmolAttributeDecoder(use_mlp_scaling=True)
        dec4 = SmolAttributeDecoder(use_mlp_scaling=False)

        self.assertIsNotNone(dec5.mlp_scaling)
        self.assertIsNone(dec4.mlp_scaling)
        self.assertEqual(len(dec4.active_mlp_names), 4)
        self.assertNotIn("mlp_scaling", dec4.active_mlp_names)

        c5 = dec5.count_parameters()
        c4 = dec4.count_parameters()
        self.assertNotIn("mlp_scaling", c4)
        self.assertEqual(c5["total"] - c4["total"], c5["mlp_scaling"])
        self.assertEqual(dec4.get_config()["use_mlp_scaling"], False)
        self.assertNotIn("use_mlp_scaling", dec5.get_config())

        xyz = torch.randn(10, 3)
        feat = torch.randn(10, 8)
        s_phys = torch.tensor([[0.5, 0.2, 0.05]] * 10, dtype=torch.float32, requires_grad=True)
        cam = torch.tensor([0.0, 0.0, 4.0], dtype=torch.float32)
        out = dec4.decode_attributes(
            xyz=xyz,
            abstract_feature=feat,
            scaling_controller=s_phys,
            camera_center=cam,
            pos_encoding_mode="zero_placeholder",
            scaling_controller_is_log=False,
            return_debug=True,
        )
        self.assertTrue(torch.equal(out["scaling"], s_phys))
        self.assertIsNone(out["debug"]["raw_scaling"])
        out["scaling"].sum().backward()
        self.assertTrue(torch.allclose(s_phys.grad, torch.ones_like(s_phys)))

        # Serialization size reduction & exact roundtrip
        b5_f16 = serialize_decoder_mlps(dec5, mlp_dtype="float16")
        b4_f16 = serialize_decoder_mlps(dec4, mlp_dtype="float16")
        self.assertLess(len(b4_f16), len(b5_f16))

        restored4, meta4 = deserialize_decoder_mlps(b4_f16, device="cpu")
        self.assertFalse(restored4.use_mlp_scaling)
        self.assertIsNone(restored4.mlp_scaling)
        self.assertEqual(meta4["config"]["use_mlp_scaling"], False)
        self.assertEqual(restored4.count_parameters()["total"], c4["total"])

    def test_model_step1_init_optimizer_checkpoint_adc_dedup(self) -> None:
        pcd = _make_pcd(num_pts=32, seed=7)
        model = SmolGaussianModel(
            positional_encoding="octree",
            use_mlp_scaling=False,
            scale_param_mode="canonical_ordered",
            device="cpu",
        )
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        # Initialized as (log(0.5*r0), 0, 0), matching baseline's r0 * sigmoid(0) = 0.5 * r0
        self.assertTrue(torch.equal(model._scaling_controller.detach()[:, 1:], torch.zeros(32, 2)))
        phys0 = model.get_scaling_controller.detach()
        self.assertTrue(torch.allclose(phys0[:, 0], phys0[:, 1], atol=1e-6))
        self.assertTrue(torch.allclose(phys0[:, 1], phys0[:, 2], atol=1e-6))
        base_ref = SmolGaussianModel(positional_encoding="octree", use_mlp_scaling=True, device="cpu")
        base_ref.create_from_pcd(pcd, spatial_lr_scale=1.0)
        self.assertTrue(
            torch.allclose(phys0, 0.5 * base_ref.get_scaling_controller.detach(), rtol=1e-5, atol=1e-6)
        )

        model.training_setup()
        group_names = [g["name"] for g in model.optimizer.param_groups]
        self.assertEqual(len(group_names), 7)
        self.assertNotIn("mlp_scaling", group_names)
        model.verify_optimizer_registration()

        # Assign distinct anisotropic canonical scales (l1=-1, d12=0.5, d23=1.0)
        with torch.no_grad():
            model._scaling_controller[:, 0] = -1.0
            model._scaling_controller[:, 1] = 0.5
            model._scaling_controller[:, 2] = 1.0

        # Dedup snapshot uses canonical activation (not raw exp)
        snap = build_geometry_compression_snapshot(model, depth=16, policy="first")
        expected_phys = torch.tensor(
            [math.exp(-1.0), math.exp(-1.5), math.exp(-2.5)], dtype=torch.float32
        )
        self.assertTrue(
            torch.allclose(
                snap.scaling_controller,
                expected_phys.unsqueeze(0).expand_as(snap.scaling_controller),
                atol=1e-6,
            )
        )
        self.assertEqual(snap.metadata["scale_param_mode"], "canonical_ordered")

        # ADC parent decoding & child inheritance
        cam = _make_camera(idx=0, device="cpu")
        parent_idx = torch.tensor([0, 3, 5], dtype=torch.long)
        pattrs = decode_parent_render_attributes(model, parent_idx, cam)
        self.assertTrue(
            torch.allclose(
                pattrs["predicted_scale"],
                expected_phys.unsqueeze(0).expand(3, 3),
                atol=1e-6,
            )
        )
        model.grad_accum[parent_idx, 0] = 1.0
        model.grad_count[parent_idx, 0] = 1
        dens_res = densify_gaussians(
            model=model,
            viewpoint_camera=cam,
            config=SmolDensificationConfig(gradient_threshold=1e-4),
            generator=torch.Generator(device="cpu").manual_seed(11),
        )
        self.assertEqual(dens_res["num_added"], 3)
        self.assertTrue(
            torch.allclose(
                model._scaling_controller[-3:].detach(),
                torch.tensor([[-1.0, 0.5, 1.0]] * 3),
                atol=1e-6,
            )
        )

        # Capture & restore into default 5-MLP unordered model auto-switches cleanly
        state = model.capture(iteration=42)
        self.assertNotIn("mlp_scaling", state["mlp_state_dicts"])
        fresh_default = SmolGaussianModel(device="cpu")
        self.assertTrue(fresh_default.use_mlp_scaling)
        self.assertEqual(fresh_default.scale_param_mode, "unordered_log")
        restored_iter = fresh_default.restore(state, training_args=None)
        self.assertEqual(restored_iter, 42)
        self.assertFalse(fresh_default.use_mlp_scaling)
        self.assertIsNone(fresh_default.mlp_scaling)
        self.assertEqual(fresh_default.scale_param_mode, "canonical_ordered")
        self.assertEqual(len(fresh_default.optimizer.param_groups), 7)
        self.assertTrue(torch.equal(fresh_default._scaling_controller, model._scaling_controller))

        # MLP checkpoint save/load + mismatch check
        with tempfile.TemporaryDirectory() as tmpdir:
            mlp_path = os.path.join(tmpdir, "mlps.pth")
            model.save_mlp_checkpoints(mlp_path)
            fresh_default.load_mlp_checkpoints(mlp_path)
            mismatch_model = SmolGaussianModel(use_mlp_scaling=True, device="cpu")
            with self.assertRaises(ValueError):
                mismatch_model.load_mlp_checkpoints(mlp_path)

    def test_dual_step_mlp_h_and_stage4_warmup(self) -> None:
        cfg = SmolProbabilityMLPConfig(
            feat_dim=8,
            q_base_feature=0.11,
            q_base_scaling=0.025,
            scale_step_mode="dual",
            q_base_s1=0.025,
            q_base_delta=0.05,
        )
        self.assertEqual(cfg.output_dim, 25)
        self.assertEqual(cfg.num_step_adjustment_dims, 3)
        self.assertEqual(SmolProbabilityMLPConfig.from_dict(cfg.to_dict()), cfg)

        mlp = SmolProbabilityMLP(cfg)
        h_in = torch.randn(16, 96, dtype=torch.float32)
        ep = mlp(h_in, mode="train")
        self.assertEqual(tuple(ep.scaling_step.shape), (16, 3))
        self.assertEqual(tuple(ep.scaling_quant_adjustment.shape), (16, 2))
        self.assertTrue(torch.allclose(ep.feature_step, torch.full((16, 1), 0.11), atol=1e-6))
        self.assertTrue(torch.allclose(ep.scaling_step_s1, torch.full((16, 1), 0.025), atol=1e-6))
        self.assertTrue(torch.allclose(ep.scaling_step_delta, torch.full((16, 1), 0.05), atol=1e-6))
        self.assertTrue(torch.equal(ep.scaling_step[:, 1], ep.scaling_step[:, 2]))

        # Independent gradient flow to both Q_s1 and Q_delta output rows
        feat_vals = torch.randn(16, 8)
        scale_vals = torch.randn(16, 3)
        nll = compute_gaussian_nll_rate_loss(feat_vals, scale_vals, ep)
        nll["rate_loss"].backward()
        out_layer = mlp.net[-1]
        self.assertGreater(float(out_layer.bias.grad[23].abs().item()), 0.0)
        self.assertGreater(float(out_layer.bias.grad[24].abs().item()), 0.0)

        # Serialization roundtrip in float16
        blob = serialize_mlp_h_weights(mlp, mlp_dtype="float16")
        restored, _ = deserialize_mlp_h_weights(blob, device="cpu")
        self.assertEqual(restored.config, cfg)
        self.assertEqual(restored.output_dim, 25)

        # Stage 4 warmup (global_step < feature_nll_start_step) uses dual steps + canonical clamp
        model = SmolGaussianModel(
            positional_encoding="octree",
            use_mlp_scaling=False,
            scale_param_mode="canonical_ordered",
            device="cpu",
        )
        model.create_from_pcd(_make_pcd(num_pts=20, seed=5), spatial_lr_scale=1.0)
        model.training_setup()
        hooks = SmolFeatureCompressionHooks(
            SmolFeatureCompressionConfig(
                entropy_context_config=SmolEntropyContextConfig(mlp_config=cfg),
                feature_nll_start_step=22000,
            )
        )
        hooks.on_enter_feature_compression(model, global_step=20000)
        batch = hooks.prepare_feature_compression_step(
            model,
            global_step=20000,
            generator=torch.Generator(device="cpu").manual_seed(123),
        )
        self.assertEqual(tuple(batch.entropy_params.scaling_step.shape), (20, 3))
        self.assertTrue(torch.allclose(batch.entropy_params.scaling_step[:, 0], torch.full((20,), 0.025)))
        self.assertTrue(torch.allclose(batch.entropy_params.scaling_step[:, 1:], torch.full((20, 2), 0.05)))
        # Even though initial deltas are 0 and uniform noise pushes ~half negative,
        # effective physical scales remain strictly ordered s1 >= s2 >= s3 > 0.
        self.assertTrue(bool((batch.quantized_log_scaling[:, 1:] < 0.0).any().item()))
        eff = batch.effective_scaling_controller
        self.assertTrue(bool((eff[:, 0] >= eff[:, 1]).all().item()))
        self.assertTrue(bool((eff[:, 1] >= eff[:, 2]).all().item()))
        self.assertTrue(bool((eff > 0.0).all().item()))

    def test_cli_and_rd_protocol_step1_wiring(self) -> None:
        parser = argparse.ArgumentParser()
        mp = ModelParams(parser)
        d_default = mp.extract(parser.parse_args([]))
        self.assertTrue(d_default.smol_use_mlp_scaling)
        self.assertEqual(d_default.smol_scale_param_mode, "unordered_log")

        d_step1 = mp.extract(
            parser.parse_args(
                ["--no_smol_use_mlp_scaling", "--smol_scale_param_mode", "canonical_ordered"]
            )
        )
        self.assertFalse(d_step1.smol_use_mlp_scaling)
        self.assertEqual(d_step1.smol_scale_param_mode, "canonical_ordered")

        bundle = load_rd_protocol()
        rcfg_in = resolve_experiment_config(
            bundle=bundle,
            method="geometry_gs_step1",
            dataset_name="mipnerf360",
            scene_name="room",
            rate_point="smol_base",
            seed=0,
        )
        cmd_in = build_train_command(rcfg_in, exp_dir="/tmp/test_step1_room")
        self.assertIn("--no_smol_use_mlp_scaling", cmd_in)
        self.assertIn("--smol_scale_param_mode", cmd_in)
        self.assertEqual(cmd_in[cmd_in.index("--smol_scale_param_mode") + 1], "unordered_log")
        self.assertEqual(cmd_in[cmd_in.index("--smol_scale_step_mode") + 1], "shared")
        self.assertEqual(cmd_in[cmd_in.index("--smol_q_base_scaling") + 1], "0.04")
        self.assertEqual(cmd_in[cmd_in.index("--smol_log_scale_max_aspect") + 1], "6.0")

        rcfg_out = resolve_experiment_config(
            bundle=bundle,
            method="geometry_gs_step1",
            dataset_name="mipnerf360",
            scene_name="bicycle",
            rate_point="smol_base",
            seed=0,
        )
        cmd_out = build_train_command(rcfg_out, exp_dir="/tmp/test_step1_bicycle")
        self.assertEqual(cmd_out[cmd_out.index("--smol_log_scale_max_aspect") + 1], "8.0")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for end-to-end Stage 1-5 & codec test")
    def test_cuda_end_to_end_stage1_to_5_zip_and_nozip_roundtrip(self) -> None:
        torch.manual_seed(17)
        pcd = _make_pcd(num_pts=64, seed=21)
        cams = [_make_camera(idx=i, width=48, height=48, device="cuda") for i in range(4)]
        pipe = _default_pipe()

        model = SmolGaussianModel(
            feat_dim=8,
            octree_depth=16,
            positional_encoding="octree",
            aabb_update_mode="frozen",
            aabb_oob_policy="clamp",
            octree_input_centered=True,
            mlp_oct_activation="leaky_relu",
            mlp_oct_bias_init=0.1,
            use_mlp_scaling=False,
            scale_param_mode="canonical_ordered",
            device="cuda",
        )
        model.create_from_pcd(
            pcd,
            spatial_lr_scale=1.0,
            generator=torch.Generator(device="cuda").manual_seed(42),
        )
        model.training_setup()

        schedule = SmolStageScheduleConfig(
            warmup_end=2,
            densification_end=6,
            compaction_end=8,
            feature_compression_end=12,
            coordinate_compression_end=15,
            densify_interval=2,
            prune_interval=2,
            lambda_opacity=3e-7,
            lambda_q=5e-4,
        )
        hooks = SmolCoordinateCompressionHooks(
            SmolCoordinateCompressionConfig(
                quant_config=SmolQuantizationConfig(rate_loss_norm_mode="per_element"),
                entropy_context_config=SmolEntropyContextConfig(
                    mlp_config=SmolProbabilityMLPConfig(
                        feat_dim=8,
                        q_base_feature=0.11,
                        q_base_scaling=0.025,
                        scale_step_mode="dual",
                        q_base_s1=0.025,
                        q_base_delta=0.05,
                    ),
                    lr_start_step=10,
                ),
                feature_nll_start_step=10,
                octree_depth=16,
                dedup_policy="first",
                freeze_xyz=True,
            )
        )
        trainer_cfg = SmolTrainerConfig(
            schedule=schedule,
            use_prefilter=True,
            seed=7,
            log_scale_min=-12.0,
            log_scale_max=3.0,
            log_scale_max_aspect=6.0,
            grad_clip_norm=2.0,
            skip_nonfinite_grad=True,
        )
        trainer = SmolStageTrainer(model, cams, pipe, config=trainer_cfg, compression_hooks=hooks)

        # Run Stages 1-4 warmup (0 -> 9), save checkpoint, resume cleanly to Stage 5 end (9 -> 15)
        trainer.train_until(9)
        self.assertEqual(trainer.global_step, 9)
        self.assertIsNotNone(model.entropy_context)
        self.assertEqual(model.entropy_context.mlp_h.output_dim, 25)
        self.assertEqual(len(model.optimizer.param_groups), 9)  # 7 base + hash + mlp_h

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt9 = os.path.join(tmpdir, "ckpt9.pth")
            trainer.save_checkpoint(ckpt9)

            resumed_model = SmolGaussianModel(
                positional_encoding="octree",
                use_mlp_scaling=False,
                scale_param_mode="canonical_ordered",
                device="cuda",
            )
            resumed_model.create_from_pcd(pcd, spatial_lr_scale=1.0)
            resumed_model.training_setup()
            resumed_hooks = SmolCoordinateCompressionHooks(
                SmolCoordinateCompressionConfig(
                    entropy_context_config=SmolEntropyContextConfig(
                        mlp_config=SmolProbabilityMLPConfig(
                            feat_dim=8,
                            q_base_feature=0.11,
                            q_base_scaling=0.025,
                            scale_step_mode="dual",
                            q_base_s1=0.025,
                            q_base_delta=0.05,
                        ),
                    ),
                )
            )
            resumed_trainer = SmolStageTrainer(
                resumed_model, cams, pipe, config=trainer_cfg, compression_hooks=resumed_hooks
            )
            self.assertEqual(resumed_trainer.load_checkpoint(ckpt9), 9)
            resumed_trainer.train_until(12)

            # Verify Stage 4 real bitrate snapshot & Stage 5 boundary A/B/C/D evaluation
            snap4 = run_real_attribute_bitrate_snapshot(
                resumed_model, mlp_dtype="float16", verify_decode=True
            )
            self.assertTrue(snap4["decode_verification"]["scaling_symbols_exact_match"])
            self.assertEqual(snap4["decode_verification"]["effective_scaling_max_abs_diff"], 0.0)

            bg = torch.zeros(3, dtype=torch.float32, device="cuda")
            abcd = evaluate_stage5_boundary_abcd(
                model=resumed_model,
                test_cams=cams[:2],
                pipe=pipe,
                bg_color=bg,
                use_prefilter=True,
            )
            self.assertGreater(abcd["D_quant_xyz_dedup_requeried_legal"]["num_gaussians"], 0)

            resumed_trainer.train_until(15)

            # Verify standalone Stage 5 bitstream export + decode verification
            bs_dir = os.path.join(tmpdir, "stage5_bitstreams")
            bs_res = export_stage5_bitstreams(
                resumed_model,
                out_dir=bs_dir,
                mlp_dtype="float16",
                verify_decode=True,
                verify_subprocess=False,
            )
            self.assertTrue(bs_res["decode_verification"]["scaling_symbols_exact_match"])
            self.assertEqual(bs_res["decode_verification"]["effective_scaling_max_abs_diff"], 0.0)

            self.assertTrue(resumed_model.geometry_committed)
            self.assertTrue(resumed_model.xyz_frozen)
            raw_s = resumed_model._scaling_controller.detach()
            self.assertTrue(bool((raw_s[:, 1:] >= 0.0).all().item()))
            self.assertTrue(bool(((raw_s[:, 1] + raw_s[:, 2]) <= 6.0 + 1e-5).all().item()))
            phys_s = resumed_model.get_scaling_controller.detach()
            self.assertTrue(bool((phys_s[:, 0] >= phys_s[:, 1]).all().item()))
            self.assertTrue(bool((phys_s[:, 1] >= phys_s[:, 2]).all().item()))

            # Export .zip in float16, decode standalone, and check bit-exact roundtrip
            zip_path = os.path.join(tmpdir, "step1_float16.zip")
            enc_out = export_smol_package(
                model=resumed_model,
                zip_path=zip_path,
                mlp_dtype="float16",
                return_int_cdf_hashes=True,
            )
            self.assertIsNone(enc_out["manifest"]["network_dtype"]["mlp_scaling"])
            self.assertEqual(enc_out["manifest"]["scale_param_mode"], "canonical_ordered")
            self.assertEqual(enc_out["manifest"]["quantization_config"]["scale_step_mode"], "dual")
            self.assertEqual(
                enc_out["manifest"]["quantization_config"]["scale_activation"],
                "canonical_ordered_exp",
            )
            # Hard-quantized delta symbols are strictly non-negative integers
            self.assertTrue(bool((enc_out["scaling_symbols"][:, 1:] >= 0).all().item()))

            dec_out = decode_smol_package(
                zip_path=zip_path,
                device="cuda",
                verify_integrity=True,
                return_int_cdf_hashes=True,
            )
            dec_model = dec_out["model"]
            self.assertFalse(dec_model.use_mlp_scaling)
            self.assertIsNone(dec_model.mlp_scaling)
            self.assertEqual(dec_model.scale_param_mode, "canonical_ordered")

            cmp_res = compare_encoder_snapshot_vs_decoded_model(
                enc_out=enc_out,
                dec_out=dec_out,
                test_cams=cams[:2],
                pipe=pipe,
                bg_color=bg,
                use_prefilter=True,
            )
            self.assertTrue(cmp_res["feature_symbols_exact"])
            self.assertTrue(cmp_res["scaling_symbols_exact"])
            self.assertTrue(cmp_res["feature_int_cdf_exact"])
            self.assertTrue(cmp_res["scaling_int_cdf_exact"])
            self.assertEqual(cmp_res["quantized_log_scaling"]["max_abs_diff"], 0.0)
            self.assertEqual(cmp_res["effective_scaling_controller"]["max_abs_diff"], 0.0)
            self.assertEqual(cmp_res["predicted_scale_max_abs_diff"], 0.0)
            self.assertEqual(cmp_res["rendered_image_max_abs_diff"], 0.0)

            # Verify decoded rendering scale strictly equals effective_scaling_controller (train=store=decode=render)
            dec_attrs = decode_abstract_gaussians(cams[0], dec_model, validate_inputs=True)
            expected_scales = dec_out["effective_scaling_controller"]
            self.assertTrue(torch.equal(dec_attrs["scales"], expected_scales))

            # Verify eval_smol_nozip helpers load Step 1 ckpt & inspect 4 active MLPs cleanly
            from scripts.eval_smol_nozip import _inspect_mlp_activations, _load_model_from_stage_ckpt

            ckpt15 = os.path.join(tmpdir, "stage_ckpt_step15.pth")
            resumed_trainer.save_checkpoint(ckpt15)
            loaded_model, _ = _load_model_from_stage_ckpt(ckpt15, device="cuda")
            self.assertFalse(loaded_model.use_mlp_scaling)
            self.assertEqual(loaded_model.scale_param_mode, "canonical_ordered")
            mlp_diag = _inspect_mlp_activations(loaded_model)
            self.assertNotIn("mlp_scaling", mlp_diag)
            for req_mlp in ("mlp_oct", "mlp_opacity", "mlp_color", "mlp_rotation"):
                self.assertIn(req_mlp, mlp_diag)

    def test_octahedral_sigma_invariance_and_canonical_targets(self) -> None:
        from utils.smol_adc import quaternion_to_rotation_matrix
        from utils.smol_canonicalization import (
            PERM_ORDER,
            build_octahedral_perm_quaternions,
            compute_canonical_scale_and_rotation_targets,
            quat_mul,
        )

        torch.manual_seed(123)
        perm_quats, code_to_id = build_octahedral_perm_quaternions()
        self.assertEqual(tuple(perm_quats.shape), (6, 4, 4))
        self.assertEqual(tuple(code_to_id.shape), (27,))

        n_pts = 512
        q_rand = torch.nn.functional.normalize(torch.randn(n_pts, 4), dim=-1)
        log_s = torch.randn(n_pts, 3) * 1.4
        s_phys = torch.exp(log_s)
        rot_orig = quaternion_to_rotation_matrix(q_rand)
        sigma_orig = rot_orig @ torch.diag_embed(s_phys ** 2) @ rot_orig.transpose(-1, -2)

        s_sorted, perm_idx = torch.sort(log_s, dim=-1, descending=True)
        pcode = perm_idx[:, 0] * 9 + perm_idx[:, 1] * 3 + perm_idx[:, 2]
        pid = code_to_id[pcode]
        for v_idx in range(4):
            q_new = quat_mul(q_rand, perm_quats[pid, v_idx])
            rot_new = quaternion_to_rotation_matrix(q_new)
            sigma_new = rot_new @ torch.diag_embed(torch.exp(s_sorted) ** 2) @ rot_new.transpose(-1, -2)
            rel_err = (
                (sigma_new - sigma_orig).abs()
                / (sigma_orig.abs().amax(dim=(-1, -2), keepdim=True) + 1e-8)
            ).max().item()
            self.assertLess(rel_err, 1e-5)

        # Verify both rotation canonicalization modes preserve Sigma and canonical_qw_max enforces qw >= 0.5
        for rot_mode in ("canonical_qw_max", "min_angle"):
            out = compute_canonical_scale_and_rotation_targets(
                raw_log_scales=log_s,
                ref_quaternions=q_rand,
                rotation_mode=rot_mode,
            )
            canon_raw = out["canonical_scales"]
            self.assertTrue(bool((canon_raw[:, 1:] >= 0.0).all().item()))
            canon_phys = activate_quantized_scaling_controller(
                canon_raw, scale_param_mode="canonical_ordered"
            )
            self.assertTrue(bool((canon_phys[:, 0] >= canon_phys[:, 1]).all().item()))
            self.assertTrue(bool((canon_phys[:, 1] >= canon_phys[:, 2]).all().item()))
            q_comp_out = quat_mul(q_rand, out["q_comp"])
            rot_comp = quaternion_to_rotation_matrix(q_comp_out)
            sigma_comp = rot_comp @ torch.diag_embed(canon_phys ** 2) @ rot_comp.transpose(-1, -2)
            rel_err = (
                (sigma_comp - sigma_orig).abs()
                / (sigma_orig.abs().amax(dim=(-1, -2), keepdim=True) + 1e-8)
            ).max().item()
            self.assertLess(rel_err, 1e-5)
            if rot_mode == "canonical_qw_max":
                self.assertAlmostEqual(out["pct_ref_qw_max"], 100.0, places=3)
                self.assertTrue(bool((q_comp_out[:, 0] >= 0.5 - 1e-4).all().item()))
        self.assertEqual(len(PERM_ORDER), 6)

    def test_canonicalize_model_distillation_and_idempotence(self) -> None:
        from utils.smol_canonicalization import canonicalize_model_scales_and_rotations

        torch.manual_seed(9)
        model = SmolGaussianModel(
            positional_encoding="octree",
            use_mlp_scaling=False,
            scale_param_mode="unordered_log",
            device="cpu",
        )
        model.create_from_pcd(_make_pcd(num_pts=32, seed=11), spatial_lr_scale=1.0)
        model.training_setup()
        # Give anisotropic unordered scales and artificially inflate mlp_rotation output norm
        with torch.no_grad():
            model._scaling_controller.data.copy_(torch.randn(32, 3) * 1.2 - 3.0)
            rot_lins = [m for m in model.attribute_decoder.mlp_rotation.modules() if isinstance(m, torch.nn.Linear)]
            rot_lins[-1].weight.data.mul_(100.0)
        # Seed dummy Adam state to verify stale momentum clearing
        for g in model.optimizer.param_groups:
            for p in g["params"]:
                model.optimizer.state[p] = {"step": torch.tensor(5.0), "exp_avg": torch.ones_like(p)}

        cams = [_make_camera(idx=i, width=32, height=32, device="cpu") for i in range(3)]
        res = canonicalize_model_scales_and_rotations(
            model=model,
            train_cameras=cams,
            distill_steps=30,
            batch_size=32,
            rotation_mode="canonical_qw_max",
            min_log=-12.0,
            max_log=3.0,
            max_log_aspect=6.0,
            seed=0,
        )
        self.assertTrue(res["applied"])
        self.assertEqual(model.scale_param_mode, "canonical_ordered")
        self.assertGreater(res["old_rot_out_norm"], 10.0)
        self.assertGreater(res["cleared_optimizer_states"], 0)
        self.assertTrue(bool((model._scaling_controller.data[:, 1:] >= 0.0).all().item()))
        # Stale Adam state for scaling_controller & feature was cleared; xyz stayed untouched
        self.assertNotIn(model._scaling_controller, model.optimizer.state)
        self.assertNotIn(model._feature, model.optimizer.state)
        self.assertIn(model._xyz, model.optimizer.state)

        # Idempotent second call must be a no-op
        res2 = canonicalize_model_scales_and_rotations(model=model, train_cameras=cams, distill_steps=10)
        self.assertFalse(res2["applied"])
        self.assertEqual(res2["reason"], "already_canonical")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for deferred canonicalization trainer test")
    def test_cuda_deferred_canonicalize_at_step_end_to_end(self) -> None:
        torch.manual_seed(31)
        pcd = _make_pcd(num_pts=48, seed=33)
        cams = [_make_camera(idx=i, width=48, height=48, device="cuda") for i in range(4)]
        pipe = _default_pipe()

        model = SmolGaussianModel(
            feat_dim=8,
            octree_depth=16,
            positional_encoding="octree",
            aabb_update_mode="frozen",
            aabb_oob_policy="clamp",
            octree_input_centered=True,
            mlp_oct_activation="leaky_relu",
            mlp_oct_bias_init=0.1,
            use_mlp_scaling=False,
            scale_param_mode="unordered_log",
            device="cuda",
        )
        model.create_from_pcd(
            pcd,
            spatial_lr_scale=1.0,
            generator=torch.Generator(device="cuda").manual_seed(42),
        )
        model.training_setup()

        schedule = SmolStageScheduleConfig(
            warmup_end=2,
            densification_end=5,
            compaction_end=8,
            feature_compression_end=11,
            coordinate_compression_end=13,
            densify_interval=2,
            prune_interval=2,
            lambda_opacity=3e-7,
            lambda_q=5e-4,
        )
        hooks = SmolCoordinateCompressionHooks(
            SmolCoordinateCompressionConfig(
                quant_config=SmolQuantizationConfig(rate_loss_norm_mode="per_element"),
                entropy_context_config=SmolEntropyContextConfig(
                    mlp_config=SmolProbabilityMLPConfig(
                        feat_dim=8,
                        q_base_feature=0.11,
                        q_base_scaling=0.025,
                        scale_step_mode="dual",
                        q_base_s1=0.025,
                        q_base_delta=0.06,
                    ),
                    lr_start_step=9,
                ),
                feature_nll_start_step=9,
                octree_depth=16,
                dedup_policy="first",
                freeze_xyz=True,
            )
        )
        trainer_cfg = SmolTrainerConfig(
            schedule=schedule,
            use_prefilter=True,
            seed=7,
            log_scale_min=-12.0,
            log_scale_max=3.0,
            log_scale_max_aspect=6.0,
            grad_clip_norm=2.0,
            skip_nonfinite_grad=True,
            canonicalize_at_step=7,
            canonicalize_distill_steps=20,
            canonicalize_rotation_mode="canonical_qw_max",
        )
        trainer = SmolStageTrainer(model, cams, pipe, config=trainer_cfg, compression_hooks=hooks)

        logs_pre = trainer.train_until(6)
        self.assertEqual(model.scale_param_mode, "unordered_log")
        self.assertIsNone(logs_pre[-1]["canonicalization_event"])

        logs_switch = trainer.train_until(8)
        self.assertEqual(model.scale_param_mode, "canonical_ordered")
        self.assertIsNotNone(logs_switch[0]["canonicalization_event"])
        self.assertTrue(logs_switch[0]["canonicalization_event"]["applied"])
        self.assertIsNone(logs_switch[1]["canonicalization_event"])

        # Complete Stage 4-5 & verify canonical .zip roundtrip
        trainer.train_until(13)
        self.assertEqual(model.scale_param_mode, "canonical_ordered")
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "deferred_step1.zip")
            enc_out = export_smol_package(model=model, zip_path=zip_path, mlp_dtype="float16")
            self.assertEqual(enc_out["manifest"]["scale_param_mode"], "canonical_ordered")
            self.assertTrue(bool((enc_out["scaling_symbols"][:, 1:] >= 0).all().item()))
            dec_out = decode_smol_package(zip_path=zip_path, device="cuda", verify_integrity=True)
            self.assertEqual(dec_out["model"].scale_param_mode, "canonical_ordered")


if __name__ == "__main__":
    unittest.main()
