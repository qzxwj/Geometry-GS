"""Bit-exact codec, determinism, O24 recanonicalization, and gradient tests for local_pos_geom context."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import torch

from scene.dataset_readers import BasicPointCloud
from scene.smol_gaussian_model import SmolGaussianModel
from utils.smol_adc import quaternion_to_rotation_matrix
from utils.smol_attribute_codec import (
    _build_entropy_context_from_serialized,
    deserialize_mlp_h_weights,
    encode_model_attributes_bundle,
    decode_model_attributes_bundle,
    serialize_mlp_h_weights,
)
from utils.smol_entropy_model import (
    SmolEntropyContextConfig,
    SmolEntropyContextModel,
    SmolLocalPosGeomEntropyParams,
    SmolProbabilityMLPConfig,
)
from utils.smol_geom_context import (
    DEFAULT_GEOM_CHUNK_SIZE,
    build_position_geometry_cache,
)
from utils.smol_package_codec import decode_smol_package, export_smol_package
from utils.smol_quantization import compute_gaussian_nll_rate_loss, v_rp_to_quaternion


class TestLocalGeomPositionContext(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(123)

    def _make_cfg(self, pos_hidden_dim: int = 16, rotation_dim: int = 3) -> SmolEntropyContextConfig:
        return SmolEntropyContextConfig(
            mlp_config=SmolProbabilityMLPConfig(
                feat_dim=8,
                rotation_dim=rotation_dim,
                q_base_feature=0.11,
                q_base_scaling=0.04,
                q_base_rotation=0.08,
                gmm_components=1,
            ),
            context_mode="local_pos_geom",
            pos_hidden_dim=pos_hidden_dim,
            knn_k=8,
            morton_window=32,
            topology_refresh_interval=500,
        )

    def test_deterministic_8nn_features_and_coincident_guard(self) -> None:
        # Clustered 2D smooth surface patch in [-0.5, 0.5]^2 inside [-1, 1]^3 so L6..L16 cells have ~4 pts/cell
        n_pts = 4096
        u = torch.rand((n_pts, 2), device=self.device) - 0.5
        z = 0.05 * torch.sin(4.0 * u[:, 0:1]) + 1e-4 * torch.randn((n_pts, 1), device=self.device)
        xyz = torch.cat([u, z], dim=-1)
        xyz[-2] = torch.tensor([-1.0, -1.0, -1.0], device=self.device)
        xyz[-1] = torch.tensor([1.0, 1.0, 1.0], device=self.device)
        # Inject exact coincident points (simulating pre-dedup Stage 4 collisions)
        xyz[10] = xyz[0]
        xyz[11] = xyz[0]

        c1 = build_position_geometry_cache(xyz, depth=16, k=8, window_each=32)
        c2 = build_position_geometry_cache(xyz, depth=16, k=8, window_each=32)

        self.assertTrue(torch.equal(c1.knn_idx, c2.knn_idx))
        self.assertTrue(torch.equal(c1.pos_feats, c2.pos_feats))
        self.assertTrue(torch.equal(c1.bar_ell_d, c2.bar_ell_d))
        self.assertTrue(torch.equal(c1.l0_mask, c2.l0_mask))

        # No self-neighbors
        self_ids = torch.arange(n_pts, device=self.device).unsqueeze(1)
        self.assertFalse(bool((c1.knn_idx == self_ids).any().item()))

        # All 13 point-level local geometric descriptors strictly finite and bounded in [-1, 1]
        self.assertEqual(tuple(c1.pos_feats.shape), (n_pts, 13))
        self.assertTrue(bool(torch.isfinite(c1.pos_feats).all().item()))
        self.assertLessEqual(float(c1.pos_feats.abs().max().item()), 1.0 + 1e-6)
        # tr(C_i) = c_xx + c_yy + c_zz == 1 for all points with >=1 non-coincident neighbor
        tr_c = c1.pos_feats[:, 0] + c1.pos_feats[:, 1] + c1.pos_feats[:, 2]
        self.assertTrue(bool(torch.allclose(tr_c, torch.ones_like(tr_c), atol=1e-5)))
        # Spectral invariants [6:8] and spacing spread [12] strictly in [0, 1]
        self.assertGreaterEqual(float(c1.pos_feats[:, 6:8].min().item()), -1e-6)
        self.assertLessEqual(float(c1.pos_feats[:, 6:8].max().item()), 1.0 + 1e-6)
        self.assertGreaterEqual(float(c1.pos_feats[:, 12].min().item()), -1e-6)
        # 2D smooth surface patch interior should have tiny 27*det(C_i) (planar) and tr(C_i^2) ~ 0.5
        self.assertLess(float(c1.pos_feats[: n_pts - 2, 7].median().item()), 0.05)
        self.assertGreater(float(c1.pos_feats[: n_pts - 2, 6].median().item()), 0.45)
        self.assertLess(float(c1.pos_feats[: n_pts - 2, 6].median().item()), 0.70)
        # 1D line check: tr(C_i^2) ~ 1.0 and 27*det(C_i) ~ 0.0
        t_line = torch.linspace(-1.0, 1.0, 128, device=self.device).unsqueeze(-1)
        line_dir = torch.tensor([[1.0, 2.0, -1.5]], device=self.device)
        line_xyz = t_line * line_dir
        c_line = build_position_geometry_cache(line_xyz, depth=16, k=8, window_each=32)
        self.assertGreater(float(c_line.pos_feats[16:-16, 6].median().item()), 0.99)
        self.assertLess(float(c_line.pos_feats[16:-16, 7].median().item()), 1e-4)
        self.assertTrue(bool(torch.isfinite(c1.bar_ell_d).all().item()))
        self.assertGreater(c1.l0_ratio, 0.05)
        self.assertLess(c1.l0_ratio, 0.5)

    def test_param_count_zero_init_and_backward(self) -> None:
        cfg = self._make_cfg(pos_hidden_dim=16, rotation_dim=3)
        ctx = SmolEntropyContextModel(config=cfg, device=self.device)
        self.assertEqual(ctx.context_mode, "local_pos_geom")
        self.assertFalse(ctx.uses_hash_grid)
        self.assertIsInstance(ctx.mlp_h, SmolLocalPosGeomEntropyParams)

        # 17 (global feature: 8*2+1) + 1008 (pos_encoder: 13*32+32 + 32*16+16 + 32) + 1006 (mlp_0: 16*32+32 + 32*14+14) = 2031
        summary = ctx.parameter_summary()
        self.assertEqual(summary["total_params"], 2031)
        self.assertEqual(summary["mlp_h"]["float16_bytes"], 2031 * 2)

        xyz = torch.randn((256, 3), device=self.device) * 2.0
        ep = ctx.predict_entropy_parameters(xyz, mode="train")
        self.assertEqual(tuple(ep.scaling_mean.shape), (256, 3))
        self.assertEqual(tuple(ep.rotation_mean.shape), (256, 3))
        # Zero-init output layer => scaling_mean starts exactly at bar_ell_d, rotation_mean at 0, steps at q_base
        self.assertTrue(
            torch.allclose(ep.scaling_mean, ctx.geom_cache.bar_ell_d.expand(-1, 3), atol=1e-6)
        )
        self.assertTrue(torch.allclose(ep.rotation_mean, torch.zeros_like(ep.rotation_mean), atol=1e-6))
        self.assertTrue(torch.allclose(ep.feature_step, torch.full_like(ep.feature_step, 0.11), atol=1e-6))
        self.assertTrue(torch.allclose(ep.scaling_step, torch.full_like(ep.scaling_step, 0.04), atol=1e-6))
        self.assertTrue(torch.allclose(ep.rotation_step, torch.full_like(ep.rotation_step, 0.08), atol=1e-6))

        feat = torch.randn((256, 8), device=self.device) * 0.5
        log_s = torch.randn((256, 3), device=self.device) * 0.6 - 3.5
        rot = torch.randn((256, 3), device=self.device) * 0.3
        nll = compute_gaussian_nll_rate_loss(
            feature_values=feat,
            scaling_values=log_s,
            entropy_params=ep,
            rotation_values=rot,
        )
        nll["rate_loss"].backward()
        for name, p in ctx.mlp_h.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad for {name}")
        # fc2 starts at zero so its grad is non-zero immediately
        self.assertGreater(float(ctx.mlp_h.mlp_0.fc2.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(ctx.mlp_h.mlp_0.fc2.bias.grad.abs().sum().item()), 0.0)

    def test_smolge02_serialization_and_chunked_bitexactness(self) -> None:
        cfg = self._make_cfg(pos_hidden_dim=16, rotation_dim=3)
        ctx = SmolEntropyContextModel(config=cfg, device=self.device)
        with torch.no_grad():
            for p in ctx.mlp_h.parameters():
                p.normal_(mean=0.0, std=0.15)

        blob_f16 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float16")
        blob_f32 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float32")
        # 52-byte SMOLGE02 header + 2031 params * 2B = 4114B (4.02 KB)
        self.assertEqual(len(blob_f16), 52 + 2031 * 2)
        self.assertEqual(len(blob_f32), 52 + 2031 * 4)

        restored_f16, meta_f16 = deserialize_mlp_h_weights(blob_f16, device=self.device)
        self.assertIsInstance(restored_f16, SmolLocalPosGeomEntropyParams)
        self.assertEqual(meta_f16["context_mode"], "local_pos_geom")
        self.assertEqual(meta_f16["pos_hidden_dim"], 16)
        self.assertEqual(meta_f16["mlp_dtype"], "float16")

        ser_ctx, _ = _build_entropy_context_from_serialized(
            hash_bytes=b"",
            mlp_h_bytes=blob_f16,
            context_config=cfg,
            device=self.device,
        )
        # Multi-chunk (> 16384) bit-exact check between encode and decode modes
        n_pts = DEFAULT_GEOM_CHUNK_SIZE + 513
        xyz = torch.rand((n_pts, 3), device=self.device) * 4.0 - 2.0
        ep_enc = ser_ctx.predict_entropy_parameters(xyz, mode="encode", chunk_size=DEFAULT_GEOM_CHUNK_SIZE)
        ep_dec = ser_ctx.predict_entropy_parameters(xyz, mode="decode", chunk_size=DEFAULT_GEOM_CHUNK_SIZE)
        self.assertTrue(torch.equal(ep_enc.scaling_mean, ep_dec.scaling_mean))
        self.assertTrue(torch.equal(ep_enc.scaling_std, ep_dec.scaling_std))
        self.assertTrue(torch.equal(ep_enc.scaling_step, ep_dec.scaling_step))
        self.assertTrue(torch.equal(ep_enc.rotation_mean, ep_dec.rotation_mean))
        self.assertTrue(torch.equal(ep_enc.rotation_std, ep_dec.rotation_std))
        self.assertTrue(torch.equal(ep_enc.rotation_step, ep_dec.rotation_step))

        # Checkpoint capture_state / restore_state roundtrip
        state = ctx.capture_state()
        ctx2 = SmolEntropyContextModel(config=SmolEntropyContextConfig.from_dict(state["config"]), device=self.device)
        ctx2.restore_state(state)
        for (k1, v1), (k2, v2) in zip(ctx.mlp_h.state_dict().items(), ctx2.mlp_h.state_dict().items()):
            self.assertEqual(k1, k2)
            self.assertTrue(torch.equal(v1, v2))

    def test_o24_recanonicalization_preserves_covariance(self) -> None:
        n_pts = 256
        xyz = torch.randn((n_pts, 3), device=self.device)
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
            colors=np.random.RandomState(0).rand(n_pts, 3).astype(np.float32),
            normals=np.zeros((n_pts, 3), dtype=np.float32),
        )
        model.create_from_pcd(pcd=pcd, spatial_lr_scale=1.0)
        with torch.no_grad():
            # Deliberately unordered scales and out-of-bounds v_rp
            model._scaling_controller.copy_(torch.randn((n_pts, 3), device=self.device) * 1.2 - 3.0)
            model._explicit_rotation.copy_(torch.randn((n_pts, 3), device=self.device) * 1.5)

        def _cov(log_s: torch.Tensor, v_rp: torch.Tensor) -> torch.Tensor:
            q = v_rp_to_quaternion(v_rp)
            rot = quaternion_to_rotation_matrix(q)
            s = torch.exp(log_s)
            rs = rot * s.unsqueeze(1)
            return torch.bmm(rs, rs.transpose(1, 2))

        cov_before = _cov(model._scaling_controller.detach(), model._explicit_rotation.detach())
        info = model.recanonicalize_rodrigues_o24(canon_domain="o24")
        self.assertTrue(info["applied"])
        cov_after = _cov(model._scaling_controller.detach(), model._explicit_rotation.detach())

        s_after = model._scaling_controller.detach()
        r_after = model._explicit_rotation.detach()
        self.assertTrue(bool(((s_after[:, 0] >= s_after[:, 1]) & (s_after[:, 1] >= s_after[:, 2])).all().item()))
        self.assertLessEqual(float(r_after.abs().max().item()), 1.0 + 1e-6)
        rel_err = (cov_before - cov_after).abs().max().item() / max(1e-8, cov_before.abs().max().item())
        self.assertLess(rel_err, 1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA arithmetic codec requires CUDA")
    def test_cuda_package_and_bundle_bitexact_roundtrip(self) -> None:
        cfg = self._make_cfg(pos_hidden_dim=16, rotation_dim=3)
        n_pts = 512
        xyz = torch.rand((n_pts, 3), device=self.device) * 3.0 - 1.5
        feat = torch.randn((n_pts, 8), device=self.device) * 0.4
        log_s = torch.randn((n_pts, 3), device=self.device) * 0.6 - 3.5

        ctx = SmolEntropyContextModel(config=cfg, device=self.device)
        with torch.no_grad():
            for p in ctx.mlp_h.parameters():
                p.normal_(mean=0.0, std=0.12)

        bundle = encode_model_attributes_bundle(
            canonical_xyz=xyz,
            canonical_feature=feat,
            canonical_log_scaling=log_s,
            entropy_context=ctx,
            mlp_dtype="float16",
            return_int_cdf_hashes=True,
        )
        self.assertEqual(len(bundle["hash_bytes"]), 0)
        self.assertEqual(len(bundle["mlp_h_bytes"]), 52 + 2031 * 2)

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

        # Full SmolGaussianModel Stage 5 zip export + decode roundtrip (with explicit rotation)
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
            model.entropy_context.mlp_h.load_state_dict(ctx.mlp_h.state_dict())
        model.commit_coordinate_quantization(depth=16, policy="first", freeze_xyz=True)
        model.recanonicalize_rodrigues_o24(canon_domain="o24")

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "local_pos_geom_test.zip")
            enc_res = export_smol_package(model=model, zip_path=zip_path, mlp_dtype="float16")
            self.assertEqual(enc_res["manifest"]["files"]["hash.smolhash"]["size_bytes"], 0)
            self.assertEqual(enc_res["manifest"]["files"]["mlp_h.pt"]["size_bytes"], 52 + 2031 * 2)
            self.assertEqual(
                enc_res["manifest"]["probability_model_config"]["context_mode"],
                "local_pos_geom",
            )

            dec_res = decode_smol_package(zip_path=zip_path, device=self.device)
            self.assertTrue(torch.equal(enc_res["feature_symbols"], dec_res["feature_symbols"]))
            self.assertTrue(torch.equal(enc_res["scaling_symbols"], dec_res["scaling_symbols"]))
            self.assertTrue(torch.equal(enc_res["rotation_symbols"], dec_res["rotation_symbols"]))
            self.assertTrue(torch.equal(enc_res["quantized_feature"], dec_res["quantized_feature"]))
            self.assertTrue(torch.equal(enc_res["quantized_log_scaling"], dec_res["quantized_log_scaling"]))
            self.assertTrue(torch.equal(enc_res["quantized_rotation"], dec_res["quantized_rotation"]))


if __name__ == "__main__":
    unittest.main()
