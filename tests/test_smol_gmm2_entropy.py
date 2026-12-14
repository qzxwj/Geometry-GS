"""Unit tests for 2-Component GMM entropy model and CUDA mixture CDF arithmetic codec."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import torch

from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_attribute_codec import (
    build_gaussian_cdf_block,
    decode_attributes,
    encode_attributes,
)
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
)
from utils.smol_entropy_model import (
    SmolEntropyContextConfig,
    SmolProbabilityMLP,
    SmolProbabilityMLPConfig,
)
from utils.smol_package_codec import (
    decode_smol_package,
    export_smol_package,
)
from utils.smol_quantization import (
    SmolQuantizationConfig,
    compute_gaussian_likelihood,
    prepare_compression_batch,
)


def _make_pcd(num_pts: int = 64, seed: int = 11) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.5, 0.5, size=(num_pts, 3)).astype(np.float32)
    cols = rng.uniform(0.0, 1.0, size=(num_pts, 3)).astype(np.float32)
    norms = np.zeros_like(pts)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


class TestSmolGMM2Entropy(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for Smol 2-GMM entropy/codec tests.")
        torch.manual_seed(42)

    def test_gmm2_config_param_count_and_symmetry_breaking_init(self) -> None:
        device = torch.device("cuda")
        cfg1 = SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, gmm_components=1)
        cfg2 = SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, gmm_components=2)

        # K=1 dict remains unchanged (no gmm_components key); K=2 roundtrips cleanly.
        self.assertNotIn("gmm_components", cfg1.to_dict())
        self.assertEqual(cfg2.to_dict()["gmm_components"], 2)
        self.assertEqual(SmolProbabilityMLPConfig.from_dict(cfg1.to_dict()), cfg1)
        self.assertEqual(SmolProbabilityMLPConfig.from_dict(cfg2.to_dict()), cfg2)

        self.assertEqual(cfg1.output_dim, 31)
        self.assertEqual(cfg2.output_dim, 73)  # 5*(8+3+3) + 3

        mlp1 = SmolProbabilityMLP(cfg1).to(device)
        mlp2 = SmolProbabilityMLP(cfg2).to(device)
        p1 = mlp1.parameter_summary()["total_params"]
        p2 = mlp2.parameter_summary()["total_params"]
        # Exact extra params: (73 - 31) * (128 + 1) = 42 * 129 = 5418
        self.assertEqual(p2 - p1, 42 * 129)

        h = torch.zeros((16, 96), device=device, dtype=torch.float32)
        ep = mlp2(h, mode="eval")
        self.assertEqual(ep.gmm_components, 2)
        self.assertIsNotNone(ep.feature_mean2)
        self.assertIsNotNone(ep.scaling_mean2)
        self.assertIsNotNone(ep.rotation_mean2)
        assert ep.feature_std2 is not None and ep.feature_weight1 is not None
        assert ep.scaling_std2 is not None and ep.scaling_weight1 is not None
        assert ep.rotation_std2 is not None and ep.rotation_weight1 is not None
        # Step zero-init preserved
        self.assertLess(float((ep.feature_step - cfg2.q_base_feature).abs().max().item()), 1e-6)
        self.assertLess(float((ep.scaling_step - cfg2.q_base_scaling).abs().max().item()), 1e-6)
        assert ep.rotation_step is not None
        self.assertLess(float((ep.rotation_step - cfg2.q_base_rotation).abs().max().item()), 1e-6)
        # Symmetry breaking: tail std2 > core std1 and w1 > 0.5 at zero input
        self.assertGreater(float(ep.feature_std2.mean().item()), float(ep.feature_std.mean().item()) + 0.3)
        self.assertGreater(float(ep.feature_weight1.mean().item()), 0.65)
        self.assertGreater(float(ep.scaling_std2.mean().item()), float(ep.scaling_std.mean().item()) + 0.3)
        self.assertGreater(float(ep.rotation_std2.mean().item()), float(ep.rotation_std.mean().item()) + 0.3)

    def test_gmm2_likelihood_matches_cuda_cdf_and_degenerate_limits(self) -> None:
        device = torch.device("cuda")
        N, D = 32, 4
        m1 = torch.randn((N, D), device=device) * 0.5
        s1 = torch.rand((N, D), device=device) * 0.6 + 0.15
        m2 = torch.randn((N, D), device=device) * 1.2
        s2 = torch.rand((N, D), device=device) * 1.5 + 0.4
        w1 = torch.rand((N, D), device=device) * 0.8 + 0.1
        step = torch.rand((N, 1), device=device) * 0.15 + 0.08

        # Degenerate limit 1: w1 == 1 -> exact match to 1-Gaussian (m1, s1)
        vals = torch.randn((N, D), device=device)
        p_1g, _ = compute_gaussian_likelihood(vals, m1, s1, step, check_inputs=True)
        p_w1, _ = compute_gaussian_likelihood(
            vals, m1, s1, step, mean2=m2, std2=s2, weight1=torch.ones_like(w1), check_inputs=True
        )
        self.assertLess(float((p_1g - p_w1).abs().max().item()), 1e-6)

        # Degenerate limit 2: w1 == 0 -> exact match to 1-Gaussian (m2, s2)
        p_2g, _ = compute_gaussian_likelihood(vals, m2, s2, step, check_inputs=True)
        p_w0, _ = compute_gaussian_likelihood(
            vals, m1, s1, step, mean2=m2, std2=s2, weight1=torch.zeros_like(w1), check_inputs=True
        )
        self.assertLess(float((p_2g - p_w0).abs().max().item()), 1e-6)

        # Degenerate limit 3: identical components -> exact match to 1-Gaussian for any w1
        p_same, _ = compute_gaussian_likelihood(
            vals, m1, s1, step, mean2=m1, std2=s1, weight1=w1, check_inputs=True
        )
        self.assertLess(float((p_1g - p_same).abs().max().item()), 1e-6)

        # Exact bin-probability parity with CUDA build_gaussian_cdf_block for interior symbols
        k_min, k_max = -20, 20
        syms = torch.randint(-10, 11, (N, D), device=device, dtype=torch.int32)
        q_vals = syms.float() * step
        _, p_raw = compute_gaussian_likelihood(
            q_vals, m1, s1, step, mean2=m2, std2=s2, weight1=w1, check_inputs=True
        )
        step_full = step.expand(N, D).contiguous()
        cdf = build_gaussian_cdf_block(
            mean_1d=m1.reshape(-1),
            std_1d=s1.reshape(-1),
            step_1d=step_full.reshape(-1),
            k_min=k_min,
            k_max=k_max,
            mean2_1d=m2.reshape(-1),
            std2_1d=s2.reshape(-1),
            weight1_1d=w1.reshape(-1),
        )
        rel = (syms.reshape(-1) - k_min).long()
        idx = torch.arange(N * D, device=device)
        cdf_mass = cdf[idx, rel + 1] - cdf[idx, rel]
        max_diff = float((cdf_mass - p_raw.reshape(-1)).abs().max().item())
        self.assertLess(max_diff, 1e-5)

        # Direct encode/decode attribute roundtrip under 2-GMM
        payload, enc_stats = encode_attributes(
            symbols=syms,
            mean=m1,
            std=s1,
            step=step,
            mean2=m2,
            std2=s2,
            weight1=w1,
            return_int_cdf_hashes=True,
        )
        dec_syms, dec_vals, dec_stats = decode_attributes(
            payload=payload,
            mean=m1,
            std=s1,
            step=step,
            expected_shape=(N, D),
            mean2=m2,
            std2=s2,
            weight1=w1,
            return_int_cdf_hashes=True,
        )
        self.assertEqual(enc_stats.int_cdf_hashes, dec_stats.int_cdf_hashes)
        self.assertTrue(torch.equal(syms, dec_syms))
        self.assertTrue(torch.equal(q_vals, dec_vals))

    def test_gmm2_gradients_and_train_backward(self) -> None:
        model = SmolGaussianModel(
            feat_dim=8,
            octree_depth=12,
            octree_embedding_dim=8,
            mlp_hidden_dim=32,
            octree_hidden_dim=16,
            mlp_num_layers=3,
            positional_encoding="octree",
            use_mlp_scaling=False,
            use_explicit_rotation=True,
            device="cuda",
        )
        model.create_from_pcd(_make_pcd(48), spatial_lr_scale=1.0)
        hooks = SmolCoordinateCompressionHooks(
            SmolCoordinateCompressionConfig(
                quant_config=SmolQuantizationConfig(rate_loss_norm_mode="per_element", rate_loss_ref_channels=11),
                entropy_context_config=SmolEntropyContextConfig(
                    mlp_config=SmolProbabilityMLPConfig(
                        feat_dim=8,
                        rotation_dim=3,
                        q_base_rotation=0.08,
                        gmm_components=2,
                    ),
                ),
                octree_depth=12,
            )
        )
        hooks.on_enter_feature_compression(model, global_step=20_000)
        model.zero_grad(set_to_none=True)
        batch = prepare_compression_batch(model=model, mode="train", compute_stats=True)
        self.assertTrue(bool(torch.isfinite(batch.rate_loss).item()))
        batch.rate_loss.backward()

        assert model.entropy_context is not None
        out_layer = model.entropy_context.mlp_h.net[-1]
        assert isinstance(out_layer, torch.nn.Linear) and out_layer.weight.grad is not None
        self.assertTrue(bool(torch.isfinite(out_layer.weight.grad).all().item()))
        specs = model.entropy_context.mlp_h.config.slice_specs
        for key in (
            "feature_mean", "feature_std_raw", "feature_mean2", "feature_std2_raw", "feature_weight1_raw",
            "scaling_mean", "scaling_mean2", "scaling_weight1_raw",
            "rotation_mean", "rotation_mean2", "rotation_weight1_raw",
        ):
            a, b = specs[key]
            g_norm = float(out_layer.weight.grad[a:b].abs().sum().item())
            self.assertGreater(g_norm, 0.0, f"Zero gradient for GMM2 head slice {key}")

    def test_gmm2_package_float16_roundtrip_pure_and_with_feat_geom_ctx(self) -> None:
        for use_ctx, ctx_mode in (
            (False, "film"),
            (True, "film"),
            (True, "res_mlp"),
            (True, "split_film"),
        ):
            with self.subTest(use_ctx=use_ctx, ctx_mode=ctx_mode):
                model = SmolGaussianModel(
                    feat_dim=8,
                    octree_depth=12,
                    octree_embedding_dim=8,
                    mlp_hidden_dim=32,
                    octree_hidden_dim=16,
                    mlp_num_layers=3,
                    positional_encoding="octree",
                    use_mlp_scaling=False,
                    use_explicit_rotation=True,
                    device="cuda",
                )
                model.create_from_pcd(_make_pcd(64), spatial_lr_scale=1.0)
                hooks = SmolCoordinateCompressionHooks(
                    SmolCoordinateCompressionConfig(
                        quant_config=SmolQuantizationConfig(rate_loss_norm_mode="per_splat"),
                        entropy_context_config=SmolEntropyContextConfig(
                            mlp_config=SmolProbabilityMLPConfig(
                                feat_dim=8,
                                rotation_dim=3,
                                q_base_rotation=0.08,
                                feat_geom_ctx=use_ctx,
                                feat_geom_ctx_mode=ctx_mode,
                                feat_geom_ctx_hidden=16,
                                gmm_components=2,
                            ),
                        ),
                        octree_depth=12,
                    )
                )
                hooks.on_enter_feature_compression(model, global_step=20_000)
                hooks.on_enter_coordinate_compression(model, global_step=30_000)
                assert model.entropy_context is not None
                with torch.no_grad():
                    if model.entropy_context.mlp_h.geom_mod is not None:
                        model.entropy_context.mlp_h.geom_mod[-1].weight.normal_(0.0, 0.1)
                    if model.entropy_context.mlp_h.geom_res is not None:
                        model.entropy_context.mlp_h.geom_res[-1].weight.normal_(0.0, 0.1)

                with tempfile.TemporaryDirectory() as tmpdir:
                    zip_path = os.path.join(tmpdir, f"gmm2_{use_ctx}_{ctx_mode}.zip")
                    enc = export_smol_package(
                        model=model,
                        zip_path=zip_path,
                        mlp_dtype="float16",
                        context_batch_size=19,
                        return_int_cdf_hashes=True,
                    )
                    dec = decode_smol_package(
                        zip_path=zip_path,
                        device="cuda",
                        verify_integrity=True,
                        return_int_cdf_hashes=True,
                    )
                    self.assertEqual(
                        enc["manifest"]["probability_model_config"]["mlp_h"]["gmm_components"], 2
                    )
                    self.assertEqual(
                        enc["feature_stats"].int_cdf_hashes,
                        dec["feature_decode_stats"].int_cdf_hashes,
                    )
                    self.assertEqual(
                        enc["scaling_stats"].int_cdf_hashes,
                        dec["scaling_decode_stats"].int_cdf_hashes,
                    )
                    self.assertEqual(
                        enc["rotation_stats"].int_cdf_hashes,
                        dec["rotation_decode_stats"].int_cdf_hashes,
                    )
                    self.assertTrue(torch.equal(enc["feature_symbols"], dec["feature_symbols"]))
                    self.assertTrue(torch.equal(enc["scaling_symbols"], dec["scaling_symbols"]))
                    self.assertTrue(torch.equal(enc["rotation_symbols"], dec["rotation_symbols"]))
                    self.assertTrue(torch.equal(enc["quantized_feature"], dec["quantized_feature"]))
                    self.assertTrue(torch.equal(enc["quantized_log_scaling"], dec["quantized_log_scaling"]))
                    self.assertTrue(torch.equal(enc["quantized_rotation"], dec["quantized_rotation"]))


if __name__ == "__main__":
    unittest.main()
