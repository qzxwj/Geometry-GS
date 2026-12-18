"""Unit tests for Phase 2 3-level hierarchical Q-K-V explicit geometric context (hier_qkv_geom)."""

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
    decode_hier_geom_streams,
    deserialize_mlp_h_weights,
    encode_hier_geom_streams,
    serialize_mlp_h_weights,
)
from utils.smol_entropy_model import (
    SmolEntropyContextConfig,
    SmolEntropyContextModel,
    SmolHierQKVGeomEntropyParams,
    SmolProbabilityMLPConfig,
)
from utils.smol_geom_context import (
    DEFAULT_GEOM_CHUNK_SIZE,
    build_hier_position_geometry_cache,
    compute_decoded_ellipsoid_features,
    compute_pca_local_frames,
    global_v_rp_to_local_d2_v_rp,
    local_v_rp_to_global_d2_v_rp,
)
from utils.smol_package_codec import decode_smol_package, export_smol_package
from utils.smol_quantization import (
    compute_gaussian_nll_rate_loss,
    prepare_compression_batch,
    regularize_rotation_to_v_rp,
)


class TestHierQKVGeomContext(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(2026)

    def _make_cfg(
        self,
        pos_hidden_dim: int = 16,
        cross_k: int = 8,
        cross_attn_mode: str = "qkv",
        rotation_dim: int = 3,
    ) -> SmolEntropyContextConfig:
        return SmolEntropyContextConfig(
            mlp_config=SmolProbabilityMLPConfig(
                feat_dim=8,
                rotation_dim=rotation_dim,
                q_base_feature=0.11,
                q_base_scaling=0.04,
                q_base_rotation=0.08,
                gmm_components=1,
            ),
            context_mode="hier_qkv_geom",
            pos_hidden_dim=pos_hidden_dim,
            knn_k=8,
            morton_window=32,
            topology_refresh_interval=500,
            cross_k=cross_k,
            cross_attn_mode=cross_attn_mode,
        )

    def _make_surface_cloud(self, n_pts: int = 4096) -> torch.Tensor:
        u = torch.rand((n_pts, 2), device=self.device) - 0.5
        z = 0.05 * torch.sin(4.0 * u[:, 0:1]) + 1e-4 * torch.randn((n_pts, 1), device=self.device)
        xyz = torch.cat([u, z], dim=-1)
        xyz[-2] = torch.tensor([-1.0, -1.0, -1.0], device=self.device)
        xyz[-1] = torch.tensor([1.0, 1.0, 1.0], device=self.device)
        xyz[10] = xyz[0]
        return xyz

    def test_3level_partition_and_cross_knn_determinism(self) -> None:
        xyz = self._make_surface_cloud(4096)
        c1 = build_hier_position_geometry_cache(xyz, depth=16, k=8, cross_k=12, window_each=32)
        c2 = build_hier_position_geometry_cache(xyz, depth=16, k=8, cross_k=12, window_each=32)

        self.assertTrue(torch.equal(c1.l0_mask, c2.l0_mask))
        self.assertTrue(torch.equal(c1.l1_mask, c2.l1_mask))
        self.assertTrue(torch.equal(c1.l2_mask, c2.l2_mask))
        self.assertTrue(torch.equal(c1.l1_to_l0.nbr_ref_local_idx, c2.l1_to_l0.nbr_ref_local_idx))
        self.assertTrue(torch.equal(c1.l2_to_l01.nbr_ref_local_idx, c2.l2_to_l01.nbr_ref_local_idx))
        self.assertTrue(torch.equal(c1.l2_to_l01.g2_target_align, c2.l2_to_l01.g2_target_align))

        # Strictly mutually exclusive & complete cover
        cover = c1.l0_mask.to(torch.int32) + c1.l1_mask.to(torch.int32) + c1.l2_mask.to(torch.int32)
        self.assertTrue(bool((cover == 1).all().item()))
        self.assertEqual(
            int(c1.l0_idx.numel() + c1.l1_idx.numel() + c1.l2_idx.numel()),
            int(xyz.shape[0]),
        )
        self.assertGreater(c1.l0_ratio, 0.02)
        self.assertLess(c1.l0_ratio, 0.25)
        self.assertGreater(c1.l1_ratio, 0.05)
        self.assertGreater(c1.l2_ratio, 0.30)

        # Cross-layer indices valid & static pairwise features strictly finite and bounded
        self.assertEqual(tuple(c1.l1_to_l0.nbr_ref_local_idx.shape), (int(c1.l1_idx.numel()), 12))
        self.assertEqual(tuple(c1.l2_to_l01.nbr_ref_local_idx.shape), (int(c1.l2_idx.numel()), 12))
        self.assertLess(int(c1.l1_to_l0.nbr_ref_local_idx.max().item()), int(c1.l0_idx.numel()))
        self.assertLess(int(c1.l2_to_l01.nbr_ref_local_idx.max().item()), int(c1.l01_idx.numel()))
        for edge in (c1.l1_to_l0, c1.l2_to_l01):
            self.assertTrue(bool(torch.isfinite(edge.log_one_plus_d_ratio).all().item()))
            self.assertGreaterEqual(float(edge.log_one_plus_d_ratio.min().item()), 0.0)
            self.assertLessEqual(float(edge.g1_rel_dist.abs().max().item()), 1.0 + 1e-6)
            self.assertGreaterEqual(float(edge.g2_target_align.min().item()), -1e-6)
            self.assertLessEqual(float(edge.g2_target_align.max().item()), 1.0 + 1e-6)
            self.assertLessEqual(float(edge.g5_boundary_align.abs().max().item()), 1.0 + 1e-6)

    def test_decoded_ellipsoid_features_o24_invariance(self) -> None:
        n = 128
        log_s = torch.randn((n, 3), device=self.device) * 1.2 - 3.5
        q = torch.randn((n, 4), device=self.device)
        q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-8)
        bar_ell_d = torch.full((n, 1), -3.0, device=self.device)

        # Original arbitrary ordering
        v_raw, s_raw = regularize_rotation_to_v_rp(q, log_s, canon_domain="d2")
        # O24 canonicalized (sorted scales + octant-reduced rotation)
        v_o24, s_o24 = regularize_rotation_to_v_rp(q, log_s, canon_domain="o24")

        f1, e1, sm1 = compute_decoded_ellipsoid_features(s_raw, v_raw, bar_ell_d)
        f2, e2, sm2 = compute_decoded_ellipsoid_features(s_o24, v_o24, bar_ell_d)

        self.assertLess(float((f1 - f2).abs().max().item()), 1e-5)
        self.assertLess(float((e1 - e2).abs().max().item()), 1e-5)
        self.assertLess(float((sm1 - sm2).abs().max().item()), 1e-5)
        # trace(E_tilde) == 1
        tr_e = e2[:, 0] + e2[:, 1] + e2[:, 2]
        self.assertTrue(bool(torch.allclose(tr_e, torch.ones_like(tr_e), atol=1e-5)))

    def test_param_count_zero_init_and_causal_backward(self) -> None:
        cfg = self._make_cfg(pos_hidden_dim=16, cross_k=8, cross_attn_mode="qkv", rotation_dim=3)
        ctx = SmolEntropyContextModel(config=cfg, device=self.device)
        self.assertEqual(ctx.context_mode, "hier_qkv_geom")
        self.assertTrue(ctx.is_hierarchical_causal)
        self.assertTrue(ctx.uses_geom_cache)
        self.assertFalse(ctx.uses_hash_grid)
        self.assertIsInstance(ctx.mlp_h, SmolHierQKVGeomEntropyParams)

        # Shared + L0: 17 + 1008 + 880 + 1006 = 2911
        # Each QKV cross block: 272 + 272 + 384 + 32 + 1 + 272 + 112 + 272 + 32 + 1006 = 2655
        # Total (Option 3A): 2911 + 2 * 2655 = 8221 params -> 52 + 8221*2 = 16494 B (16.11 KB)
        summary = ctx.parameter_summary()
        self.assertEqual(summary["total_params"], 8221)
        self.assertEqual(summary["mlp_h"]["float16_bytes"], 8221 * 2)

        xyz = self._make_surface_cloud(1024)
        raw_f = torch.randn((1024, 8), device=self.device, requires_grad=True)
        raw_s = (torch.randn((1024, 3), device=self.device) * 0.6 - 3.5).detach().requires_grad_(True)
        raw_r = (torch.randn((1024, 3), device=self.device) * 0.3).detach().requires_grad_(True)

        ep, q_s, _, q_r, _, _, _, _ = ctx.predict_hier_causal(
            xyz=xyz,
            raw_scaling=raw_s,
            raw_rotation=raw_r,
            mode="train",
            return_stats=True,
        )
        self.assertEqual(tuple(ep.scaling_mean.shape), (1024, 3))
        self.assertEqual(tuple(ep.rotation_mean.shape), (1024, 3))
        # Zero-init output heads => steps start at q_base, rotation_mean at 0
        self.assertTrue(torch.allclose(ep.rotation_mean, torch.zeros_like(ep.rotation_mean), atol=1e-6))
        self.assertTrue(torch.allclose(ep.feature_step, torch.full_like(ep.feature_step, 0.11), atol=1e-6))
        self.assertTrue(torch.allclose(ep.scaling_step, torch.full_like(ep.scaling_step, 0.04), atol=1e-6))
        self.assertTrue(torch.allclose(ep.rotation_step, torch.full_like(ep.rotation_step, 0.08), atol=1e-6))
        # Initial tau == 1.0
        self.assertAlmostEqual(float(ep.norm_stats["l1_tau"]), 1.0, places=5)
        self.assertAlmostEqual(float(ep.norm_stats["l2_tau"]), 1.0, places=5)

        nll = compute_gaussian_nll_rate_loss(
            feature_values=raw_f,
            scaling_values=q_s,
            entropy_params=ep,
            rotation_values=q_r,
        )
        nll["rate_loss"].backward()

        # Verify finite gradients everywhere & immediate non-zero grads on zero-init fc2 heads
        for name, p in ctx.mlp_h.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad for {name}")
        self.assertGreater(float(ctx.mlp_h.mlp_0.fc2.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(ctx.mlp_h.cross_blocks[0].mlp_head.fc2.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(ctx.mlp_h.cross_blocks[1].mlp_head.fc2.weight.grad.abs().sum().item()), 0.0)
        # Verify gradients flow cleanly to raw_s & raw_r (including lower layers via V & Scale Reference)
        self.assertIsNotNone(raw_s.grad)
        self.assertIsNotNone(raw_r.grad)
        self.assertTrue(bool(torch.isfinite(raw_s.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(raw_r.grad).all().item()))

    def test_smolge03_serialization_and_multichunk_causal_bitexactness(self) -> None:
        for attn_mode in ("qkv", "fixed_dist"):
            cfg = self._make_cfg(pos_hidden_dim=16, cross_k=8, cross_attn_mode=attn_mode, rotation_dim=3)
            ctx = SmolEntropyContextModel(config=cfg, device=self.device)
            with torch.no_grad():
                for p in ctx.mlp_h.parameters():
                    p.normal_(mean=0.0, std=0.12)

            expected_params = ctx.parameter_summary()["total_params"]
            blob_f16 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float16")
            blob_f32 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float32")
            self.assertEqual(len(blob_f16), 54 + expected_params * 2)
            self.assertEqual(len(blob_f32), 54 + expected_params * 4)

            restored, meta = deserialize_mlp_h_weights(blob_f16, device=self.device)
            self.assertIsInstance(restored, SmolHierQKVGeomEntropyParams)
            self.assertEqual(meta["context_mode"], "hier_qkv_geom")
            self.assertEqual(meta["cross_k"], 8)
            self.assertEqual(meta["cross_attn_mode"], attn_mode)
            self.assertEqual(meta["mlp_dtype"], "float16")

            # Checkpoint capture_state / restore_state roundtrip
            state = ctx.capture_state()
            ctx2 = SmolEntropyContextModel(
                config=SmolEntropyContextConfig.from_dict(state["config"]),
                device=self.device,
            )
            ctx2.restore_state(state)
            for (k1, v1), (k2, v2) in zip(ctx.mlp_h.state_dict().items(), ctx2.mlp_h.state_dict().items()):
                self.assertEqual(k1, k2)
                self.assertTrue(torch.equal(v1, v2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA arithmetic codec requires CUDA")
    def test_cuda_causal_streams_and_package_bitexact_roundtrip(self) -> None:
        for attn_mode, cross_k in (("qkv", 8), ("fixed_dist", 12)):
            cfg = self._make_cfg(pos_hidden_dim=16, cross_k=cross_k, cross_attn_mode=attn_mode, rotation_dim=3)
            n_pts = 1024
            xyz = self._make_surface_cloud(n_pts)
            feat = torch.randn((n_pts, 8), device=self.device) * 0.4
            log_s = torch.randn((n_pts, 3), device=self.device) * 0.6 - 3.5
            rot = torch.randn((n_pts, 3), device=self.device).clamp(-0.9, 0.9)

            ctx = SmolEntropyContextModel(config=cfg, device=self.device)
            with torch.no_grad():
                for p in ctx.mlp_h.parameters():
                    p.normal_(mean=0.0, std=0.10)

            mlp_h_bytes = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float16")
            ser_ctx, _ = _build_entropy_context_from_serialized(
                hash_bytes=b"",
                mlp_h_bytes=mlp_h_bytes,
                context_config=cfg,
                device=self.device,
            )

            # Test small chunk_size=256 to exercise multi-chunk causal path thoroughly
            enc = encode_hier_geom_streams(
                ser_ctx=ser_ctx,
                canonical_xyz=xyz,
                raw_log_scaling=log_s,
                raw_rotation=rot,
                context_batch_size=256,
                return_int_cdf_hashes=True,
            )
            dec = decode_hier_geom_streams(
                ser_ctx=ser_ctx,
                canonical_xyz=xyz,
                scaling_bytes=enc["scaling_bytes"],
                rotation_bytes=enc["rotation_bytes"],
                context_batch_size=256,
                return_int_cdf_hashes=True,
            )
            self.assertTrue(torch.equal(enc["scaling_symbols"], dec["scaling_symbols"]))
            self.assertTrue(torch.equal(enc["quantized_log_scaling"], dec["quantized_log_scaling"]))
            self.assertTrue(torch.equal(enc["rotation_symbols"], dec["rotation_symbols"]))
            self.assertTrue(torch.equal(enc["quantized_rotation"], dec["quantized_rotation"]))
            self.assertEqual(enc["scaling_stats"].int_cdf_hashes, dec["scaling_decode_stats"].int_cdf_hashes)
            self.assertEqual(enc["rotation_stats"].int_cdf_hashes, dec["rotation_decode_stats"].int_cdf_hashes)
            self.assertTrue(torch.equal(enc["entropy_params"].scaling_mean, dec["entropy_params"].scaling_mean))
            self.assertTrue(torch.equal(enc["entropy_params"].rotation_mean, dec["entropy_params"].rotation_mean))

            # Full Stage 5 SmolGaussianModel prepare_compression_batch + zip export + decode roundtrip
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
                colors=np.random.RandomState(7).rand(n_pts, 3).astype(np.float32),
                normals=np.zeros((n_pts, 3), dtype=np.float32),
            )
            model.create_from_pcd(pcd=pcd, spatial_lr_scale=1.0)
            with torch.no_grad():
                model._feature.copy_(feat)
                model._scaling_controller.copy_(log_s)
                model._explicit_rotation.copy_(rot)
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

            # Verify prepare_compression_batch in train & eval_hard modes
            tr_batch = prepare_compression_batch(model=model, mode="train", compute_stats=True)
            self.assertTrue(bool(torch.isfinite(tr_batch.rate_loss).all().item()))
            tr_batch.rate_loss.backward()
            model.optimizer.zero_grad(set_to_none=True)

            model.commit_coordinate_quantization(depth=16, policy="first", freeze_xyz=True)
            model.recanonicalize_rodrigues_o24(canon_domain="o24")
            model.entropy_context.refresh_geometry_cache(
                xyz=model.get_xyz.detach(),
                aabb=model.aabb,
                morton_codes=model._committed_morton_codes,
                depth=16,
                freeze=True,
                step=30000,
            )

            ev_batch = prepare_compression_batch(model=model, mode="eval_hard", compute_stats=True)
            self.assertTrue(bool(torch.isfinite(ev_batch.rate_loss).all().item()))

            with tempfile.TemporaryDirectory() as tmpdir:
                zip_path = os.path.join(tmpdir, f"hier_qkv_{attn_mode}_k{cross_k}.zip")
                enc_res = export_smol_package(
                    model=model,
                    zip_path=zip_path,
                    mlp_dtype="float16",
                    context_batch_size=256,
                )
                self.assertEqual(enc_res["manifest"]["files"]["hash.smolhash"]["size_bytes"], 0)
                self.assertEqual(
                    enc_res["manifest"]["files"]["mlp_h.pt"]["size_bytes"],
                    54 + ctx.parameter_summary()["total_params"] * 2,
                )
                self.assertEqual(
                    enc_res["manifest"]["probability_model_config"]["context_mode"],
                    "hier_qkv_geom",
                )
                self.assertEqual(
                    enc_res["manifest"]["probability_model_config"]["cross_k"],
                    cross_k,
                )
                self.assertEqual(
                    enc_res["manifest"]["probability_model_config"]["cross_attn_mode"],
                    attn_mode,
                )

                dec_res = decode_smol_package(zip_path=zip_path, device=self.device)
                self.assertTrue(torch.equal(enc_res["feature_symbols"], dec_res["feature_symbols"]))
                self.assertTrue(torch.equal(enc_res["scaling_symbols"], dec_res["scaling_symbols"]))
                self.assertTrue(torch.equal(enc_res["rotation_symbols"], dec_res["rotation_symbols"]))
                self.assertTrue(
                    torch.equal(enc_res["quantized_log_scaling"], dec_res["quantized_log_scaling"])
                )
                self.assertTrue(
                    torch.equal(enc_res["quantized_rotation"], dec_res["quantized_rotation"])
                )

    def test_stage5_frozen_geom_cache_reused_without_redundant_rebuilds(self) -> None:
        from scene.gaussian_model import BasicPointCloud
        from scene.smol_gaussian_model import SmolGaussianModel
        from utils.smol_coordinate_compression import (
            SmolCoordinateCompressionConfig,
            SmolCoordinateCompressionHooks,
        )

        for ctx_mode in ("local_pos_geom", "hier_qkv_geom"):
            torch.manual_seed(101)
            n_pts = 160
            xyz = torch.randn(n_pts, 3, device=self.device) * 1.5
            model = SmolGaussianModel(
                feat_dim=8,
                octree_depth=16,
                use_mlp_scaling=False,
                use_explicit_rotation=True,
                rotation_param_mode="rodrigues_rp",
                scale_param_mode="unordered_log",
                device=self.device,
            )
            pcd = BasicPointCloud(
                points=xyz.detach().cpu().numpy().astype(np.float32),
                colors=np.random.RandomState(11).rand(n_pts, 3).astype(np.float32),
                normals=np.zeros((n_pts, 3), dtype=np.float32),
            )
            model.create_from_pcd(pcd=pcd, spatial_lr_scale=1.0)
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

            cfg = SmolEntropyContextConfig(
                mlp_config=SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, gmm_components=1),
                context_mode=ctx_mode,
                pos_hidden_dim=16,
                cross_k=8,
                cross_attn_mode="qkv",
            )
            hooks = SmolCoordinateCompressionHooks(
                SmolCoordinateCompressionConfig(entropy_context_config=cfg)
            )
            hooks.on_enter_feature_compression(model, global_step=20000)

            ec = model.entropy_context
            assert ec is not None
            orig_refresh = ec.refresh_geometry_cache
            refresh_calls = []

            def _counting_refresh(*args, **kwargs):
                refresh_calls.append((args, kwargs))
                return orig_refresh(*args, **kwargs)

            ec.refresh_geometry_cache = _counting_refresh  # type: ignore[method-assign]

            # Stage 4 step builds unfrozen cache once
            hooks.prepare_feature_compression_step(model, global_step=22000, compute_stats=False)
            self.assertEqual(len(refresh_calls), 1)
            self.assertIsNotNone(ec.geom_cache)
            self.assertFalse(ec.geom_cache.is_frozen)

            # Entering Stage 5 commits geometry and builds frozen cache once
            info0 = hooks.on_enter_coordinate_compression(model, global_step=30000)
            self.assertTrue(info0["newly_committed"])
            self.assertEqual(len(refresh_calls), 2)
            frozen_cache = ec.geom_cache
            self.assertIsNotNone(frozen_cache)
            self.assertTrue(frozen_cache.is_frozen)
            self.assertIn("frozen_l0_ratio", info0)

            # Subsequent Stage 5 steps call on_enter_coordinate_compression + prepare step repeatedly:
            # must reuse the frozen cache with ZERO redundant rebuilds.
            for step in range(30001, 30006):
                info_i = hooks.on_enter_coordinate_compression(model, global_step=step)
                self.assertFalse(info_i["newly_committed"])
                self.assertAlmostEqual(info_i["frozen_l0_ratio"], info0["frozen_l0_ratio"], places=6)
                hooks.prepare_coordinate_compression_step(model, global_step=step, compute_stats=False)
                self.assertIs(ec.geom_cache, frozen_cache)
            self.assertEqual(len(refresh_calls), 2)

            # Simulating Stage 5 checkpoint resume (cache cleared): rebuilds frozen cache exactly once.
            ec.clear_geometry_cache()
            info_resume = hooks.on_enter_coordinate_compression(model, global_step=32000)
            self.assertFalse(info_resume["newly_committed"])
            self.assertEqual(len(refresh_calls), 3)
            resumed_cache = ec.geom_cache
            self.assertIsNotNone(resumed_cache)
            self.assertTrue(resumed_cache.is_frozen)
            hooks.on_enter_coordinate_compression(model, global_step=32001)
            hooks.prepare_coordinate_compression_step(model, global_step=32001, compute_stats=False)
            self.assertIs(ec.geom_cache, resumed_cache)
            self.assertEqual(len(refresh_calls), 3)

    def test_phase3_hier_feature_param_count_zero_init_and_g1_g2_grads(self) -> None:
        torch.manual_seed(2026)
        xyz = self._make_surface_cloud(768)

        for detach_ref in (False, True):
            cfg = SmolEntropyContextConfig(
                mlp_config=SmolProbabilityMLPConfig(
                    feat_dim=8,
                    rotation_dim=3,
                    q_base_feature=0.11,
                    q_base_scaling=0.04,
                    q_base_rotation=0.08,
                    gmm_components=1,
                ),
                context_mode="hier_qkv_geom",
                pos_hidden_dim=16,
                cross_k=8,
                cross_attn_mode="qkv",
                hier_feature_context=True,
                hier_detach_ref_feat=detach_ref,
            )
            ctx = SmolEntropyContextModel(config=cfg, device=self.device)
            summary = ctx.parameter_summary()
            # 8221 (Phase 2) + 2 * (256+16+1 + 64 + 1024+32 + 544+17) = 8221 + 3908 = 12129
            self.assertEqual(summary["total_params"], 12129)
            self.assertTrue(ctx.has_hierarchical_feature)

            raw_f = (torch.randn((768, 8), device=self.device) * 0.8).detach().requires_grad_(True)
            raw_s = (torch.randn((768, 3), device=self.device) * 0.6 - 3.5).detach().requires_grad_(True)
            raw_r = (torch.randn((768, 3), device=self.device) * 0.3).detach().requires_grad_(True)

            ep, q_s, _, q_r, _, q_f, _, _ = ctx.predict_hier_causal(
                xyz=xyz,
                raw_scaling=raw_s,
                raw_rotation=raw_r,
                raw_feature=raw_f,
                mode="train",
                return_stats=True,
            )
            assert q_f is not None
            self.assertEqual(tuple(ep.feature_mean.shape), (768, 8))
            self.assertEqual(tuple(ep.feature_std.shape), (768, 8))
            self.assertEqual(tuple(ep.feature_step.shape), (768, 1))
            # Zero-init output heads => initial step == 0.11, initial feat_tau == 1.0
            self.assertTrue(torch.allclose(ep.feature_step, torch.full_like(ep.feature_step, 0.11), atol=1e-6))
            self.assertAlmostEqual(float(ep.norm_stats["l1_feat_tau"]), 1.0, places=5)
            self.assertAlmostEqual(float(ep.norm_stats["l2_feat_tau"]), 1.0, places=5)
            # L0 uses L0-A global 1-GMM (zero-initialized mean == 0)
            hcache = ctx.geom_cache
            assert hcache is not None
            self.assertTrue(
                torch.allclose(
                    ep.feature_mean[hcache.l0_idx],
                    torch.zeros_like(ep.feature_mean[hcache.l0_idx]),
                    atol=1e-6,
                )
            )
            # L1/L2 anchored at non-zero f_ref
            self.assertGreater(float(ep.feature_mean[hcache.l1_idx].abs().mean().item()), 0.05)
            self.assertGreater(float(ep.feature_mean[hcache.l2_idx].abs().mean().item()), 0.05)

            # Check G1 vs G2 gradient flow strictly from L1+L2 feature NLL to L0 raw_f
            nll = compute_gaussian_nll_rate_loss(
                feature_values=q_f,
                scaling_values=q_s,
                entropy_params=ep,
                rotation_values=q_r,
            )
            l12_mask = hcache.l1_mask | hcache.l2_mask
            l12_feat_loss = nll["bits_f"][l12_mask].mean()
            l12_feat_loss.backward()

            assert raw_f.grad is not None
            l0_grad_norm = float(raw_f.grad[hcache.l0_idx].abs().sum().item())
            if not detach_ref:
                # Option G1: gradient flows back from L1/L2 f_ref into L0 raw_f
                self.assertGreater(l0_grad_norm, 0.0)
            else:
                # Option G2: strictly blocked from L1/L2 to L0 raw_f
                self.assertEqual(l0_grad_norm, 0.0)

            # In BOTH G1 and G2, w_q_f and raw_tau_f must receive finite non-zero gradients
            for lvl_i in (0, 1):
                blk = ctx.mlp_h.cross_blocks[lvl_i]
                assert blk.w_q_f is not None and blk.raw_tau_f is not None and blk.feat_fc2 is not None
                self.assertIsNotNone(blk.w_q_f.weight.grad)
                self.assertIsNotNone(blk.raw_tau_f.grad)
                self.assertIsNotNone(blk.feat_fc2.weight.grad)
                self.assertGreater(float(blk.w_q_f.weight.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(blk.raw_tau_f.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(blk.feat_fc2.weight.grad.abs().sum().item()), 0.0)
            for name, p in ctx.mlp_h.named_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad for {name}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA arithmetic codec requires CUDA")
    def test_phase3_smolge04_and_cuda_package_bitexact_roundtrip(self) -> None:
        from scene.gaussian_model import BasicPointCloud
        from scene.smol_gaussian_model import SmolGaussianModel
        from utils.smol_package_codec import decode_smol_package, export_smol_package

        for attn_mode, detach_ref in (("qkv", False), ("qkv", True), ("fixed_dist", False)):
            cfg = SmolEntropyContextConfig(
                mlp_config=SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, gmm_components=1),
                context_mode="hier_qkv_geom",
                pos_hidden_dim=16,
                cross_k=8,
                cross_attn_mode=attn_mode,
                hier_feature_context=True,
                hier_detach_ref_feat=detach_ref,
            )
            n_pts = 1024
            xyz = self._make_surface_cloud(n_pts)
            feat = torch.randn((n_pts, 8), device=self.device) * 0.5
            log_s = torch.randn((n_pts, 3), device=self.device) * 0.6 - 3.5
            rot = torch.randn((n_pts, 3), device=self.device).clamp(-0.9, 0.9)

            ctx = SmolEntropyContextModel(config=cfg, device=self.device)
            with torch.no_grad():
                for p in ctx.mlp_h.parameters():
                    p.normal_(mean=0.0, std=0.10)

            expected_params = ctx.parameter_summary()["total_params"]
            blob_f16 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float16")
            blob_f32 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float32")
            self.assertTrue(blob_f16.startswith(b"SMOLGE04"))
            self.assertEqual(len(blob_f16), 55 + expected_params * 2)
            self.assertEqual(len(blob_f32), 55 + expected_params * 4)

            restored, meta = deserialize_mlp_h_weights(blob_f16, device=self.device)
            self.assertIsInstance(restored, SmolHierQKVGeomEntropyParams)
            self.assertTrue(meta["hier_feature_context"])
            self.assertEqual(bool(meta["hier_detach_ref_feat"]), detach_ref)
            self.assertEqual(meta["cross_attn_mode"], attn_mode)

            # Checkpoint state roundtrip
            state = ctx.capture_state()
            ctx2 = SmolEntropyContextModel(
                config=SmolEntropyContextConfig.from_dict(state["config"]),
                device=self.device,
            )
            ctx2.restore_state(state)
            for (k1, v1), (k2, v2) in zip(ctx.mlp_h.state_dict().items(), ctx2.mlp_h.state_dict().items()):
                self.assertEqual(k1, k2)
                self.assertTrue(torch.equal(v1, v2))

            # Full SmolGaussianModel + export_smol_package / decode_smol_package roundtrip (multi-chunk)
            model = SmolGaussianModel(
                feat_dim=8,
                octree_depth=16,
                use_mlp_scaling=False,
                use_explicit_rotation=True,
                rotation_param_mode="rodrigues_rp",
                scale_param_mode="unordered_log",
                device=self.device,
            )
            pcd = BasicPointCloud(
                points=xyz.detach().cpu().numpy().astype(np.float32),
                colors=np.random.RandomState(13).rand(n_pts, 3).astype(np.float32),
                normals=np.zeros((n_pts, 3), dtype=np.float32),
            )
            model.create_from_pcd(pcd=pcd, spatial_lr_scale=1.0)
            with torch.no_grad():
                model._feature.copy_(feat)
                model._scaling_controller.copy_(log_s)
                model._explicit_rotation.copy_(rot)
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

            tr_batch = prepare_compression_batch(model=model, mode="train", compute_stats=True)
            self.assertTrue(bool(torch.isfinite(tr_batch.rate_loss).all().item()))
            tr_batch.rate_loss.backward()
            model.optimizer.zero_grad(set_to_none=True)

            model.commit_coordinate_quantization(depth=16, policy="first", freeze_xyz=True)
            model.recanonicalize_rodrigues_o24(canon_domain="o24")
            model.entropy_context.refresh_geometry_cache(
                xyz=model.get_xyz.detach(),
                aabb=model.aabb,
                morton_codes=model._committed_morton_codes,
                depth=16,
                freeze=True,
                step=30000,
            )

            with tempfile.TemporaryDirectory() as tmpdir:
                zip_path = os.path.join(tmpdir, f"hier_p3_{attn_mode}_det{int(detach_ref)}.zip")
                enc_res = export_smol_package(
                    model=model,
                    zip_path=zip_path,
                    mlp_dtype="float16",
                    context_batch_size=256,
                )
                self.assertEqual(
                    enc_res["manifest"]["files"]["mlp_h.pt"]["size_bytes"],
                    55 + expected_params * 2,
                )
                self.assertTrue(enc_res["manifest"]["probability_model_config"]["hier_feature_context"])
                self.assertEqual(
                    bool(enc_res["manifest"]["probability_model_config"]["hier_detach_ref_feat"]),
                    detach_ref,
                )

                dec_res = decode_smol_package(zip_path=zip_path, device=self.device)
                self.assertTrue(torch.equal(enc_res["feature_symbols"], dec_res["feature_symbols"]))
                self.assertTrue(torch.equal(enc_res["quantized_feature"], dec_res["quantized_feature"]))
                self.assertTrue(torch.equal(enc_res["scaling_symbols"], dec_res["scaling_symbols"]))
                self.assertTrue(torch.equal(enc_res["quantized_log_scaling"], dec_res["quantized_log_scaling"]))
                self.assertTrue(torch.equal(enc_res["rotation_symbols"], dec_res["rotation_symbols"]))
                self.assertTrue(torch.equal(enc_res["quantized_rotation"], dec_res["quantized_rotation"]))

    def test_phase4_local_rot_math_param_count_zero_init_and_grads(self) -> None:
        torch.manual_seed(2026)
        # 1. Exact local <-> global D2 RP roundtrip & chunk-split determinism
        n_test = 512
        xyz = self._make_surface_cloud(n_test)
        hcache = build_hier_position_geometry_cache(xyz, depth=16, k=8, cross_k=8, window_each=32)
        c6 = hcache.pos_feats[:, 0:6]
        q_loc_full, r_loc_full, coh_n_full, coh_t_full = compute_pca_local_frames(c6)
        q_loc_a, _, cn_a, ct_a = compute_pca_local_frames(c6[:200])
        q_loc_b, _, cn_b, ct_b = compute_pca_local_frames(c6[200:])
        self.assertTrue(torch.equal(q_loc_full, torch.cat([q_loc_a, q_loc_b], dim=0)))
        self.assertTrue(torch.equal(coh_n_full, torch.cat([cn_a, cn_b], dim=0)))
        self.assertTrue(torch.equal(coh_t_full, torch.cat([ct_a, ct_b], dim=0)))
        # Orthonormality & det=+1
        eye3 = torch.eye(3, device=self.device, dtype=torch.float32).unsqueeze(0).expand(n_test, 3, 3)
        self.assertLess(float((torch.bmm(r_loc_full.transpose(1, 2), r_loc_full) - eye3).abs().max().item()), 1e-5)
        self.assertLess(float((torch.linalg.det(r_loc_full) - 1.0).abs().max().item()), 1e-5)

        q_rand = torch.randn((n_test, 4), device=self.device)
        q_rand = q_rand / torch.linalg.norm(q_rand, dim=-1, keepdim=True).clamp_min(1e-8)
        log_s_rand = torch.randn((n_test, 3), device=self.device) * 0.6 - 3.5
        v_glob, _ = regularize_rotation_to_v_rp(q_rand, log_s_rand, canon_domain="d2")
        dv_loc = global_v_rp_to_local_d2_v_rp(v_glob, q_loc_full)
        self.assertLessEqual(float(dv_loc.abs().max().item()), 1.0 + 1e-5)
        v_rec = local_v_rp_to_global_d2_v_rp(dv_loc, q_loc_full)
        # Reconstructed global D2 RP must yield the exact same physical covariance ellipse (R diag(s^2) R^T)
        f_orig, e_orig, _ = compute_decoded_ellipsoid_features(log_s_rand, v_glob, torch.zeros((n_test, 1), device=self.device))
        f_rec, e_rec, _ = compute_decoded_ellipsoid_features(log_s_rand, v_rec, torch.zeros((n_test, 1), device=self.device))
        self.assertLess(float((e_orig - e_rec).abs().max().item()), 1e-5)
        self.assertLess(float((f_orig - f_rec).abs().max().item()), 1e-5)

        # 2. Exact param count, zero-init, and gradient flow through both coded_rotation (NLL) & q_rotation (render)
        for hier_feat, expected_params in ((False, 9835), (True, 13743)):
            cfg = SmolEntropyContextConfig(
                mlp_config=SmolProbabilityMLPConfig(
                    feat_dim=8,
                    rotation_dim=3,
                    q_base_feature=0.11,
                    q_base_scaling=0.04,
                    q_base_rotation=0.08,
                    gmm_components=1,
                ),
                context_mode="hier_qkv_geom",
                pos_hidden_dim=16,
                cross_k=8,
                cross_attn_mode="qkv",
                hier_feature_context=hier_feat,
                hier_local_rot_frame=True,
            )
            ctx = SmolEntropyContextModel(config=cfg, device=self.device)
            self.assertTrue(ctx.has_hierarchical_local_rot)
            self.assertEqual(ctx.parameter_summary()["total_params"], expected_params)

            raw_f = (torch.randn((n_test, 8), device=self.device) * 0.5).detach().requires_grad_(True)
            raw_s = (torch.randn((n_test, 3), device=self.device) * 0.6 - 3.5).detach().requires_grad_(True)
            raw_r = v_glob.detach().clone().requires_grad_(True)

            ep, q_s, _, q_r, _, q_f, _, coded_r = ctx.predict_hier_causal(
                xyz=xyz,
                raw_scaling=raw_s,
                raw_rotation=raw_r,
                raw_feature=(raw_f if hier_feat else None),
                mode="train",
                return_stats=True,
            )
            assert q_r is not None and coded_r is not None
            assert ep.rotation_mean is not None and ep.rotation_step is not None
            self.assertEqual(tuple(ep.rotation_step.shape), (n_test, 3))
            self.assertTrue(torch.allclose(ep.rotation_mean, torch.zeros_like(ep.rotation_mean), atol=1e-6))
            self.assertTrue(torch.allclose(ep.rotation_step, torch.full_like(ep.rotation_step, 0.08), atol=1e-6))
            self.assertIn("l0_coh_n_mean", ep.norm_stats)
            self.assertIn("l1_coh_n_mean", ep.norm_stats)
            self.assertIn("l2_coh_n_mean", ep.norm_stats)

            nll = compute_gaussian_nll_rate_loss(
                feature_values=(q_f if q_f is not None else raw_f),
                scaling_values=q_s,
                entropy_params=ep,
                rotation_values=coded_r,
            )
            # Combine rate loss (via coded_r) and proxy rendering loss (via global q_r)
            loss = nll["rate_loss"] + 0.1 * (q_r ** 2).mean()
            loss.backward()

            for name, p in ctx.mlp_h.named_parameters():
                self.assertIsNotNone(p.grad, f"Missing grad for {name}")
                self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad for {name}")
            assert ctx.mlp_h.rot_head_l0 is not None
            self.assertGreater(float(ctx.mlp_h.rot_head_l0.fc2.weight.grad.abs().sum().item()), 0.0)
            for lvl_i in (0, 1):
                rh = ctx.mlp_h.cross_blocks[lvl_i].rot_head
                assert rh is not None
                self.assertGreater(float(rh.fc2.weight.grad.abs().sum().item()), 0.0)
            self.assertIsNotNone(raw_r.grad)
            self.assertTrue(bool(torch.isfinite(raw_r.grad).all().item()))
            self.assertGreater(float(raw_r.grad.abs().sum().item()), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA arithmetic codec requires CUDA")
    def test_phase4_smolge05_and_cuda_package_bitexact_roundtrip(self) -> None:
        from scene.gaussian_model import BasicPointCloud
        from scene.smol_gaussian_model import SmolGaussianModel
        from utils.smol_package_codec import decode_smol_package, export_smol_package

        for hier_feat, attn_mode in ((True, "qkv"), (False, "qkv"), (True, "fixed_dist")):
            cfg = SmolEntropyContextConfig(
                mlp_config=SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, gmm_components=1),
                context_mode="hier_qkv_geom",
                pos_hidden_dim=16,
                cross_k=8,
                cross_attn_mode=attn_mode,
                hier_feature_context=hier_feat,
                hier_local_rot_frame=True,
            )
            n_pts = 1024
            xyz = self._make_surface_cloud(n_pts)
            feat = torch.randn((n_pts, 8), device=self.device) * 0.5
            log_s = torch.randn((n_pts, 3), device=self.device) * 0.6 - 3.5
            q_rand = torch.randn((n_pts, 4), device=self.device)
            q_rand = q_rand / torch.linalg.norm(q_rand, dim=-1, keepdim=True).clamp_min(1e-8)
            rot, log_s = regularize_rotation_to_v_rp(q_rand, log_s, canon_domain="o24")

            ctx = SmolEntropyContextModel(config=cfg, device=self.device)
            with torch.no_grad():
                for p in ctx.mlp_h.parameters():
                    p.normal_(mean=0.0, std=0.10)

            expected_params = ctx.parameter_summary()["total_params"]
            blob_f16 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float16")
            blob_f32 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float32")
            self.assertTrue(blob_f16.startswith(b"SMOLGE05"))
            self.assertEqual(len(blob_f16), 55 + expected_params * 2)
            self.assertEqual(len(blob_f32), 55 + expected_params * 4)

            restored, meta = deserialize_mlp_h_weights(blob_f16, device=self.device)
            self.assertIsInstance(restored, SmolHierQKVGeomEntropyParams)
            self.assertTrue(meta["hier_local_rot_frame"])
            self.assertEqual(bool(meta["hier_feature_context"]), hier_feat)
            self.assertEqual(meta["cross_attn_mode"], attn_mode)

            # Checkpoint state roundtrip
            state = ctx.capture_state()
            ctx2 = SmolEntropyContextModel(
                config=SmolEntropyContextConfig.from_dict(state["config"]),
                device=self.device,
            )
            ctx2.restore_state(state)
            for (k1, v1), (k2, v2) in zip(ctx.mlp_h.state_dict().items(), ctx2.mlp_h.state_dict().items()):
                self.assertEqual(k1, k2)
                self.assertTrue(torch.equal(v1, v2))

            # Direct multi-chunk encode/decode stream check (chunk_size=256)
            ser_ctx, _ = _build_entropy_context_from_serialized(
                hash_bytes=b"",
                mlp_h_bytes=blob_f16,
                context_config=cfg,
                device=self.device,
            )
            enc_s = encode_hier_geom_streams(
                ser_ctx=ser_ctx,
                canonical_xyz=xyz,
                raw_log_scaling=log_s,
                raw_rotation=rot,
                raw_feature=(feat if hier_feat else None),
                context_batch_size=256,
                return_int_cdf_hashes=True,
            )
            dec_s = decode_hier_geom_streams(
                ser_ctx=ser_ctx,
                canonical_xyz=xyz,
                scaling_bytes=enc_s["scaling_bytes"],
                rotation_bytes=enc_s["rotation_bytes"],
                feature_bytes=(enc_s["feature_bytes"] if hier_feat else None),
                context_batch_size=256,
                return_int_cdf_hashes=True,
            )
            self.assertTrue(torch.equal(enc_s["rotation_symbols"], dec_s["rotation_symbols"]))
            self.assertTrue(torch.equal(enc_s["coded_rotation"], dec_s["coded_rotation"]))
            self.assertTrue(torch.equal(enc_s["quantized_rotation"], dec_s["quantized_rotation"]))
            self.assertEqual(enc_s["rotation_stats"].int_cdf_hashes, dec_s["rotation_decode_stats"].int_cdf_hashes)
            self.assertTrue(torch.equal(enc_s["entropy_params"].rotation_step, dec_s["entropy_params"].rotation_step))
            self.assertEqual(tuple(enc_s["entropy_params"].rotation_step.shape), (n_pts, 3))

            # Full SmolGaussianModel + prepare_compression_batch + export_smol_package / decode_smol_package
            model = SmolGaussianModel(
                feat_dim=8,
                octree_depth=16,
                use_mlp_scaling=False,
                use_explicit_rotation=True,
                rotation_param_mode="rodrigues_rp",
                scale_param_mode="unordered_log",
                device=self.device,
            )
            pcd = BasicPointCloud(
                points=xyz.detach().cpu().numpy().astype(np.float32),
                colors=np.random.RandomState(17).rand(n_pts, 3).astype(np.float32),
                normals=np.zeros((n_pts, 3), dtype=np.float32),
            )
            model.create_from_pcd(pcd=pcd, spatial_lr_scale=1.0)
            with torch.no_grad():
                model._feature.copy_(feat)
                model._scaling_controller.copy_(log_s)
                model._explicit_rotation.copy_(rot)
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

            tr_batch = prepare_compression_batch(model=model, mode="train", compute_stats=True)
            self.assertTrue(bool(torch.isfinite(tr_batch.rate_loss).all().item()))
            self.assertIsNotNone(tr_batch.coded_rotation)
            tr_batch.rate_loss.backward()
            model.optimizer.zero_grad(set_to_none=True)

            model.commit_coordinate_quantization(depth=16, policy="first", freeze_xyz=True)
            model.recanonicalize_rodrigues_o24(canon_domain="o24")
            model.entropy_context.refresh_geometry_cache(
                xyz=model.get_xyz.detach(),
                aabb=model.aabb,
                morton_codes=model._committed_morton_codes,
                depth=16,
                freeze=True,
                step=30000,
            )

            ev_batch = prepare_compression_batch(model=model, mode="eval_hard", compute_stats=True)
            self.assertTrue(bool(torch.isfinite(ev_batch.rate_loss).all().item()))

            with tempfile.TemporaryDirectory() as tmpdir:
                zip_path = os.path.join(tmpdir, f"hier_p4_f{int(hier_feat)}_{attn_mode}.zip")
                enc_res = export_smol_package(
                    model=model,
                    zip_path=zip_path,
                    mlp_dtype="float16",
                    context_batch_size=256,
                )
                self.assertEqual(
                    enc_res["manifest"]["files"]["mlp_h.pt"]["size_bytes"],
                    55 + expected_params * 2,
                )
                self.assertTrue(enc_res["manifest"]["probability_model_config"]["hier_local_rot_frame"])

                dec_res = decode_smol_package(zip_path=zip_path, device=self.device)
                self.assertTrue(torch.equal(enc_res["feature_symbols"], dec_res["feature_symbols"]))
                self.assertTrue(torch.equal(enc_res["quantized_feature"], dec_res["quantized_feature"]))
                self.assertTrue(torch.equal(enc_res["scaling_symbols"], dec_res["scaling_symbols"]))
                self.assertTrue(torch.equal(enc_res["quantized_log_scaling"], dec_res["quantized_log_scaling"]))
                self.assertTrue(torch.equal(enc_res["rotation_symbols"], dec_res["rotation_symbols"]))
                self.assertTrue(torch.equal(enc_res["quantized_rotation"], dec_res["quantized_rotation"]))


if __name__ == "__main__":
    unittest.main()
