"""Bit-exact codec, gradient, and package roundtrip tests for hash-free Global 1-GMM entropy mode."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import torch

from scene.dataset_readers import BasicPointCloud
from scene.smol_gaussian_model import SmolGaussianModel
from utils.smol_attribute_codec import (
    _build_entropy_context_from_serialized,
    decode_attributes,
    decode_model_attributes_bundle,
    deserialize_mlp_h_weights,
    encode_attributes,
    encode_model_attributes_bundle,
    serialize_mlp_h_weights,
)
from utils.smol_entropy_model import (
    SmolEntropyContextConfig,
    SmolEntropyContextModel,
    SmolGlobalEntropyParams,
    SmolProbabilityMLPConfig,
)
from utils.smol_package_codec import decode_smol_package, export_smol_package
from utils.smol_quantization import compute_gaussian_nll_rate_loss, hard_quantization


class TestGlobalGMMEntropyModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(42)

    def _make_cfg(self, gmm_components: int = 1, rotation_dim: int = 3) -> SmolEntropyContextConfig:
        return SmolEntropyContextConfig(
            mlp_config=SmolProbabilityMLPConfig(
                feat_dim=8,
                rotation_dim=rotation_dim,
                q_base_feature=0.11,
                q_base_scaling=0.04,
                q_base_rotation=0.08,
                gmm_components=gmm_components,
            ),
        )

    def test_param_count_init_and_backward(self) -> None:
        cfg = self._make_cfg(gmm_components=1, rotation_dim=3)
        ctx = SmolEntropyContextModel(config=cfg, device=self.device)
        self.assertEqual(ctx.context_mode, "global_gmm")
        self.assertFalse(ctx.uses_hash_grid)
        self.assertIsNone(ctx.hash_grid)
        self.assertIsInstance(ctx.mlp_h, SmolGlobalEntropyParams)
        self.assertFalse(ctx.has_hash_bound)

        # 14 channels * 2 (mean, std_raw) + 3 global steps = 31 floats
        summary = ctx.parameter_summary()
        self.assertEqual(summary["hash_grid"]["total_params"], 0)
        self.assertEqual(summary["mlp_h"]["total_params"], 31)
        self.assertEqual(summary["total_params"], 31)

        groups, lr_cfgs = ctx.build_optimizer_param_groups_and_lr_configs()
        self.assertEqual([g["name"] for g in groups], ["mlp_h"])
        self.assertEqual(list(lr_cfgs.keys()), ["mlp_h"])

        xyz = torch.randn((256, 3), device=self.device)
        ep = ctx.predict_entropy_parameters(xyz, mode="train")
        self.assertEqual(tuple(ep.feature_mean.shape), (256, 8))
        self.assertEqual(tuple(ep.scaling_mean.shape), (256, 3))
        self.assertEqual(tuple(ep.rotation_mean.shape), (256, 3))
        self.assertAlmostEqual(float(ep.feature_step[0, 0].item()), 0.11, places=6)
        self.assertAlmostEqual(float(ep.scaling_step[0, 0].item()), 0.04, places=6)
        self.assertAlmostEqual(float(ep.rotation_step[0, 0].item()), 0.08, places=6)

        feat = torch.randn((256, 8), device=self.device) * 0.5
        log_s = torch.randn((256, 3), device=self.device) * 0.5 - 3.0
        rot = torch.randn((256, 3), device=self.device) * 0.3
        nll = compute_gaussian_nll_rate_loss(
            feature_values=feat,
            scaling_values=log_s,
            entropy_params=ep,
            rotation_values=rot,
        )
        nll["rate_loss"].backward()
        grad = ctx.mlp_h.raw_logits.grad
        self.assertIsNotNone(grad)
        self.assertTrue(bool(torch.isfinite(grad).all().item()))
        self.assertGreater(float(grad.abs().sum().item()), 0.0)

    def test_serialization_and_state_roundtrip(self) -> None:
        cfg = self._make_cfg(gmm_components=1, rotation_dim=3)
        ctx = SmolEntropyContextModel(config=cfg, device=self.device)
        with torch.no_grad():
            ctx.mlp_h.raw_logits.copy_(torch.linspace(-0.7, 0.7, 31, device=self.device))

        # Compact SMOLGE01 binary size check: 45-byte header + 31*2 = 107B (fp16) / 45 + 31*4 = 169B (fp32)
        blob_f16 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float16")
        blob_f32 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float32")
        self.assertEqual(len(blob_f16), 45 + 31 * 2)
        self.assertEqual(len(blob_f32), 45 + 31 * 4)

        restored_f16, meta_f16 = deserialize_mlp_h_weights(blob_f16, device=self.device)
        self.assertIsInstance(restored_f16, SmolGlobalEntropyParams)
        self.assertEqual(meta_f16["context_mode"], "global_gmm")
        self.assertEqual(meta_f16["mlp_dtype"], "float16")

        ser_ctx, _ = _build_entropy_context_from_serialized(
            hash_bytes=b"",
            mlp_h_bytes=blob_f16,
            context_config=cfg,
            device=self.device,
        )
        self.assertFalse(ser_ctx.uses_hash_grid)
        self.assertIsNone(ser_ctx.hash_grid)

        # Checkpoint capture_state / restore_state roundtrip
        state = ctx.capture_state()
        self.assertIsNone(state["hash_bound"])
        self.assertIsNone(state["hash_grid_state_dict"])
        ctx2 = SmolEntropyContextModel(config=SmolEntropyContextConfig.from_dict(state["config"]), device=self.device)
        ctx2.restore_state(state)
        self.assertTrue(torch.equal(ctx.mlp_h.raw_logits, ctx2.mlp_h.raw_logits))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA arithmetic codec requires CUDA")
    def test_cuda_arithmetic_and_package_bitexact_roundtrip(self) -> None:
        cfg = self._make_cfg(gmm_components=1, rotation_dim=3)
        ctx = SmolEntropyContextModel(config=cfg, device=self.device)
        with torch.no_grad():
            ctx.mlp_h.raw_logits.copy_(torch.randn(31, device=self.device) * 0.25)

        n_pts = 512
        xyz = torch.rand((n_pts, 3), device=self.device) * 2.0 - 1.0
        feat = torch.randn((n_pts, 8), device=self.device) * 0.4
        log_s = torch.randn((n_pts, 3), device=self.device) * 0.6 - 3.5

        # 1. Attribute bundle roundtrip (hash_bytes == b"")
        bundle = encode_model_attributes_bundle(
            canonical_xyz=xyz,
            canonical_feature=feat,
            canonical_log_scaling=log_s,
            entropy_context=ctx,
            mlp_dtype="float16",
            return_int_cdf_hashes=True,
        )
        self.assertEqual(len(bundle["hash_bytes"]), 0)
        self.assertEqual(len(bundle["mlp_h_bytes"]), 107)

        dec = decode_model_attributes_bundle(
            canonical_xyz=xyz,
            hash_bytes=bundle["hash_bytes"],
            mlp_h_bytes=bundle["mlp_h_bytes"],
            feature_bytes=bundle["feature_bytes"],
            scaling_bytes=bundle["scaling_bytes"],
            codec_meta=bundle["codec_meta"],
            device=self.device,
            return_int_cdf_hashes=True,
        )
        self.assertTrue(torch.equal(bundle["feature_symbols"], dec["feature_symbols"]))
        self.assertTrue(torch.equal(bundle["scaling_symbols"], dec["scaling_symbols"]))
        self.assertTrue(torch.equal(bundle["quantized_feature"], dec["quantized_feature"]))
        self.assertTrue(torch.equal(bundle["quantized_log_scaling"], dec["quantized_log_scaling"]))

        # 2. Full SmolGaussianModel Stage 5 package export + decode roundtrip (with explicit rotation)
        model = SmolGaussianModel(
            feat_dim=8,
            use_mlp_scaling=False,
            use_explicit_rotation=True,
            rotation_param_mode="rodrigues_rp",
            scale_param_mode="unordered_log",
            device=self.device,
        )
        pcd = BasicPointCloud(
            points=xyz.detach().cpu().numpy().astype(np.float32),
            colors=np.random.RandomState(42).rand(n_pts, 3).astype(np.float32),
            normals=np.zeros((n_pts, 3), dtype=np.float32),
        )
        model.create_from_pcd(pcd=pcd, spatial_lr_scale=1.0)
        with torch.no_grad():
            model._feature.copy_(feat)
            model._scaling_controller.copy_(log_s)
            model._explicit_rotation.copy_(torch.randn((n_pts, 3), device=self.device).clamp(-0.9, 0.9))
        model.training_setup(
            type(
                "Opt",
                (),
                {
                    "position_lr_init": 1.6e-4,
                    "position_lr_final": 1.6e-6,
                    "position_lr_delay_mult": 0.01,
                    "position_lr_max_steps": 30000,
                    "feature_lr": 0.0025,
                    "scaling_lr": 0.005,
                    "rotation_lr": 0.001,
                },
            )()
        )
        model.attach_entropy_context(config=cfg, init_hash_bound=False, register_in_optimizer=True)
        with torch.no_grad():
            model.entropy_context.mlp_h.raw_logits.copy_(ctx.mlp_h.raw_logits)
        model.commit_coordinate_quantization(depth=16, policy="first", freeze_xyz=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "global_1gmm_test.zip")
            enc_res = export_smol_package(model=model, zip_path=zip_path, mlp_dtype="float16")
            self.assertEqual(enc_res["manifest"]["files"]["hash.smolhash"]["size_bytes"], 0)
            self.assertEqual(enc_res["manifest"]["files"]["mlp_h.pt"]["size_bytes"], 107)

            dec_res = decode_smol_package(zip_path=zip_path, device=self.device)
            self.assertTrue(torch.equal(enc_res["feature_symbols"], dec_res["feature_symbols"]))
            self.assertTrue(torch.equal(enc_res["scaling_symbols"], dec_res["scaling_symbols"]))
            self.assertTrue(torch.equal(enc_res["rotation_symbols"], dec_res["rotation_symbols"]))
            self.assertTrue(torch.equal(enc_res["quantized_feature"], dec_res["quantized_feature"]))
            self.assertTrue(torch.equal(enc_res["quantized_log_scaling"], dec_res["quantized_log_scaling"]))
            self.assertTrue(torch.equal(enc_res["quantized_rotation"], dec_res["quantized_rotation"]))


if __name__ == "__main__":
    unittest.main()
