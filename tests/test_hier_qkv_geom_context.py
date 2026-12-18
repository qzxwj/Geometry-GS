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
    DEFAULT_MAHA_EPS,
    build_hier_position_geometry_cache,
    compute_pca_local_frames,
    global_v_rp_to_local_d2_v_rp,
    local_v_rp_to_global_d2_v_rp,
    precompute_ref_ellipsoid_metric,
    v_rp_to_rotation_matrix,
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
        cross_attn_mode: str = "maha_kernel",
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
        self.assertTrue(torch.equal(c1.l2_to_l01.d_qry_maha, c2.l2_to_l01.d_qry_maha))
        self.assertTrue(torch.equal(c1.l2_to_l01.log_one_plus_d_ratio, c2.l2_to_l01.log_one_plus_d_ratio))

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

        # Cross-layer indices valid & static pairwise Mahalanobis/proximity metrics strictly finite & >= 0
        self.assertEqual(tuple(c1.l1_to_l0.nbr_ref_local_idx.shape), (int(c1.l1_idx.numel()), 12))
        self.assertEqual(tuple(c1.l2_to_l01.nbr_ref_local_idx.shape), (int(c1.l2_idx.numel()), 12))
        self.assertLess(int(c1.l1_to_l0.nbr_ref_local_idx.max().item()), int(c1.l0_idx.numel()))
        self.assertLess(int(c1.l2_to_l01.nbr_ref_local_idx.max().item()), int(c1.l01_idx.numel()))
        for edge in (c1.l1_to_l0, c1.l2_to_l01):
            self.assertTrue(bool(torch.isfinite(edge.log_one_plus_d_ratio).all().item()))
            self.assertGreaterEqual(float(edge.log_one_plus_d_ratio.min().item()), 0.0)
            self.assertTrue(bool(torch.isfinite(edge.d_qry_maha).all().item()))
            self.assertGreaterEqual(float(edge.d_qry_maha.min().item()), 0.0)

    def test_ref_ellipsoid_metric_o24_invariance(self) -> None:
        n = 128
        log_s = torch.randn((n, 3), device=self.device) * 1.2 - 3.5
        q = torch.randn((n, 4), device=self.device)
        q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-8)
        diff_x = torch.randn((n, 4, 3), device=self.device) * 0.2
        bar_d2 = torch.full((n, 1, 1), 0.04, device=self.device)

        v_raw, s_raw = regularize_rotation_to_v_rp(q, log_s, canon_domain="d2")
        v_o24, s_o24 = regularize_rotation_to_v_rp(q, log_s, canon_domain="o24")

        rot1, sc1, mls1, emin1, emax1 = precompute_ref_ellipsoid_metric(s_raw, v_raw)
        rot2, sc2, mls2, emin2, emax2 = precompute_ref_ellipsoid_metric(s_o24, v_o24)

        p1 = (diff_x.unsqueeze(-1) * rot1.unsqueeze(1)).sum(dim=2)
        p2 = (diff_x.unsqueeze(-1) * rot2.unsqueeze(1)).sum(dim=2)
        dref1 = 0.5 * torch.log1p(((p1 * p1) / (sc1.unsqueeze(1) + DEFAULT_MAHA_EPS * bar_d2)).sum(dim=-1))
        dref2 = 0.5 * torch.log1p(((p2 * p2) / (sc2.unsqueeze(1) + DEFAULT_MAHA_EPS * bar_d2)).sum(dim=-1))

        self.assertLess(float((dref1 - dref2).abs().max().item()), 1e-5)
        self.assertLess(float((mls1 - mls2).abs().max().item()), 1e-5)
        # Principal axes invariant up to sign flip
        self.assertLess(float((1.0 - (emin1 * emin2).sum(dim=-1).abs()).abs().max().item()), 1e-5)
        self.assertLess(float((1.0 - (emax1 * emax2).sum(dim=-1).abs()).abs().max().item()), 1e-5)

    def test_param_count_zero_init_and_causal_backward(self) -> None:
        cfg = self._make_cfg(pos_hidden_dim=16, cross_k=8, cross_attn_mode="maha_kernel", rotation_dim=3)
        ctx = SmolEntropyContextModel(config=cfg, device=self.device)
        self.assertEqual(ctx.context_mode, "hier_qkv_geom")
        self.assertTrue(ctx.is_hierarchical_causal)
        self.assertTrue(ctx.uses_geom_cache)
        self.assertFalse(ctx.uses_hash_grid)
        self.assertIsInstance(ctx.mlp_h, SmolHierQKVGeomEntropyParams)

        # Shared + L0: 17 + 1008 + 1006 = 2031
        # Each GMKC block (geom-only, rot=3): w_tau_g(68) + s_head(48+800+462=1310) = 1378
        # Total: 2031 + 2 * 1378 = 4787 params -> 55 + 4787*2 = 9629 B
        summary = ctx.parameter_summary()
        self.assertEqual(summary["total_params"], 4787)
        self.assertEqual(summary["mlp_h"]["float16_bytes"], 4787 * 2)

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
        # Initial 4-term temperatures == 0.7
        for lvl in ("l1", "l2"):
            for term in ("ref", "qry", "iso", "vol"):
                self.assertAlmostEqual(float(ep.norm_stats[f"{lvl}_tau_g_{term}"]), 0.7, places=5)

        nll = compute_gaussian_nll_rate_loss(
            feature_values=raw_f,
            scaling_values=q_s,
            entropy_params=ep,
            rotation_values=q_r,
        )
        nll["rate_loss"].backward()

        # Verify finite gradients everywhere & immediate non-zero grads on zero-init heads & w_tau_g
        for name, p in ctx.mlp_h.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad for {name}")
        self.assertGreater(float(ctx.mlp_h.mlp_0.fc2.weight.grad.abs().sum().item()), 0.0)
        for lvl_i in (0, 1):
            blk = ctx.mlp_h.cross_blocks[lvl_i]
            self.assertGreater(float(blk.s_fc2.weight.grad.abs().sum().item()), 0.0)
            assert blk.w_tau_g is not None
            self.assertGreater(float(blk.w_tau_g.weight.grad.abs().sum().item()), 0.0)
            self.assertGreater(float(blk.w_tau_g.bias.grad.abs().sum().item()), 0.0)
        # Verify gradients flow cleanly to raw_s & raw_r (including lower layers via Scale Reference)
        self.assertIsNotNone(raw_s.grad)
        self.assertIsNotNone(raw_r.grad)
        self.assertTrue(bool(torch.isfinite(raw_s.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(raw_r.grad).all().item()))

    def test_smolge06_serialization_and_multichunk_causal_bitexactness(self) -> None:
        for attn_mode in ("maha_kernel", "fixed_dist"):
            cfg = self._make_cfg(pos_hidden_dim=16, cross_k=8, cross_attn_mode=attn_mode, rotation_dim=3)
            ctx = SmolEntropyContextModel(config=cfg, device=self.device)
            with torch.no_grad():
                for p in ctx.mlp_h.parameters():
                    p.normal_(mean=0.0, std=0.12)

            expected_params = ctx.parameter_summary()["total_params"]
            blob_f16 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float16")
            blob_f32 = serialize_mlp_h_weights(ctx.mlp_h, mlp_dtype="float32")
            self.assertTrue(blob_f16.startswith(b"SMOLGE06"))
            self.assertEqual(len(blob_f16), 55 + expected_params * 2)
            self.assertEqual(len(blob_f32), 55 + expected_params * 4)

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
        for attn_mode, cross_k in (("maha_kernel", 8), ("fixed_dist", 12)):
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
                    55 + ctx.parameter_summary()["total_params"] * 2,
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
                cross_attn_mode="maha_kernel",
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
                cross_attn_mode="maha_kernel",
                hier_feature_context=True,
                hier_detach_ref_feat=detach_ref,
            )
            ctx = SmolEntropyContextModel(config=cfg, device=self.device)
            summary = ctx.parameter_summary()
            # 4787 (geom-only) + 2 * (w_tau_f(68) + feat_head(64+1056+561=1681)) = 4787 + 3498 = 8285
            self.assertEqual(summary["total_params"], 8285)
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
            # Zero-init output heads => initial step == 0.11, initial tau_f == 0.7
            self.assertTrue(torch.allclose(ep.feature_step, torch.full_like(ep.feature_step, 0.11), atol=1e-6))
            for lvl in ("l1", "l2"):
                for term in ("ref", "qry", "iso", "vol"):
                    self.assertAlmostEqual(float(ep.norm_stats[f"{lvl}_tau_f_{term}"]), 0.7, places=5)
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

            # In BOTH G1 and G2, w_tau_f and feat_fc2 must receive finite non-zero gradients
            for lvl_i in (0, 1):
                blk = ctx.mlp_h.cross_blocks[lvl_i]
                assert blk.w_tau_f is not None and blk.feat_fc2 is not None
                self.assertIsNotNone(blk.w_tau_f.weight.grad)
                self.assertIsNotNone(blk.w_tau_f.bias.grad)
                self.assertIsNotNone(blk.feat_fc2.weight.grad)
                self.assertGreater(float(blk.w_tau_f.weight.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(blk.w_tau_f.bias.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(blk.feat_fc2.weight.grad.abs().sum().item()), 0.0)
            for name, p in ctx.mlp_h.named_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad for {name}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA arithmetic codec requires CUDA")
    def test_phase3_smolge06_and_cuda_package_bitexact_roundtrip(self) -> None:
        from scene.gaussian_model import BasicPointCloud
        from scene.smol_gaussian_model import SmolGaussianModel
        from utils.smol_package_codec import decode_smol_package, export_smol_package

        for attn_mode, detach_ref in (("maha_kernel", False), ("maha_kernel", True), ("fixed_dist", False)):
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
            self.assertTrue(blob_f16.startswith(b"SMOLGE06"))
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

    def test_gmkc_predict_level_cross_chunk_determinism(self) -> None:
        torch.manual_seed(2026)
        cfg = SmolEntropyContextConfig(
            mlp_config=SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, gmm_components=1),
            context_mode="hier_qkv_geom",
            pos_hidden_dim=16,
            cross_k=8,
            cross_attn_mode="maha_kernel",
            hier_feature_context=True,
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
        ctx.eval()
        mod = ctx.mlp_h
        assert isinstance(mod, SmolHierQKVGeomEntropyParams)
        hcache = build_hier_position_geometry_cache(xyz, depth=16, k=8, cross_k=8, window_each=32)

        with torch.no_grad():
            h_pos = mod.encode_all_positions(hcache, chunk_size=256, mode="eval")
            ref_s = log_s[hcache.l01_idx]
            ref_r = rot[hcache.l01_idx]
            ref_f = feat[hcache.l01_idx]
            # Repeated identical chunked calls must be 100% bit-exact
            out_a = mod.predict_level_cross(
                level_idx=1,
                geom_cache=hcache,
                h_pos=h_pos,
                ref_log_s=ref_s,
                ref_v_rp=ref_r,
                ref_feat=ref_f,
                chunk_size=128,
                mode="eval",
                return_attn_stats=True,
            )
            out_b = mod.predict_level_cross(
                level_idx=1,
                geom_cache=hcache,
                h_pos=h_pos,
                ref_log_s=ref_s,
                ref_v_rp=ref_r,
                ref_feat=ref_f,
                chunk_size=128,
                mode="eval",
                return_attn_stats=True,
            )
            for idx_t in (0, 1, 2, 3, 8, 9, 10, 11):
                self.assertTrue(torch.equal(out_a[idx_t], out_b[idx_t]))
            assert out_a[12] is not None and out_b[12] is not None
            for idx_l in range(4):
                self.assertTrue(torch.equal(out_a[12][idx_l], out_b[12][idx_l]))
            # Single-call vs 128-chunk must match to machine precision (exact for pure-elementwise ops)
            out_full = mod.predict_level_cross(
                level_idx=1,
                geom_cache=hcache,
                h_pos=h_pos,
                ref_log_s=ref_s,
                ref_v_rp=ref_r,
                ref_feat=ref_f,
                chunk_size=100000,
                mode="eval",
                return_attn_stats=True,
            )
            for idx_t in (0, 1, 2, 3, 8, 9, 10, 11):
                self.assertTrue(torch.allclose(out_a[idx_t], out_full[idx_t], atol=1e-6, rtol=0.0))
            assert out_full[12] is not None
            for idx_l in range(4):
                self.assertTrue(torch.allclose(out_a[12][idx_l], out_full[12][idx_l], atol=1e-6, rtol=0.0))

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
        r_orig = v_rp_to_rotation_matrix(v_glob)
        r_rec = v_rp_to_rotation_matrix(v_rec)
        s2 = torch.exp(2.0 * log_s_rand).unsqueeze(1)
        sig_orig = torch.bmm(r_orig * s2, r_orig.transpose(1, 2))
        sig_rec = torch.bmm(r_rec * s2, r_rec.transpose(1, 2))
        self.assertLess(float((sig_orig - sig_rec).abs().max().item()), 1e-5)

        # 2. Exact param count, zero-init, and gradient flow through both coded_rotation (NLL) & q_rotation (render)
        # local_rot=True, feat=False: 17+1008+775+769 + 2*(68+1079+769) = 2569 + 3832 = 6401
        # local_rot=True, feat=True:  2569 + 2*(68+68+1079+1681+769) = 2569 + 7330 = 9899
        for hier_feat, expected_params in ((False, 6401), (True, 9899)):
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
                cross_attn_mode="maha_kernel",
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
    def test_phase4_smolge06_and_cuda_package_bitexact_roundtrip(self) -> None:
        from scene.gaussian_model import BasicPointCloud
        from scene.smol_gaussian_model import SmolGaussianModel
        from utils.smol_package_codec import decode_smol_package, export_smol_package

        for hier_feat, attn_mode in ((True, "maha_kernel"), (False, "maha_kernel"), (True, "fixed_dist")):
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
            self.assertTrue(blob_f16.startswith(b"SMOLGE06"))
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

    def test_gmkc_predict_level_cross_chunk_determinism(self) -> None:
        torch.manual_seed(2026)
        cfg = SmolEntropyContextConfig(
            mlp_config=SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, gmm_components=1),
            context_mode="hier_qkv_geom",
            pos_hidden_dim=16,
            cross_k=8,
            cross_attn_mode="maha_kernel",
            hier_feature_context=True,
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
        ctx.eval()
        mod = ctx.mlp_h
        assert isinstance(mod, SmolHierQKVGeomEntropyParams)
        hcache = build_hier_position_geometry_cache(xyz, depth=16, k=8, cross_k=8, window_each=32)

        with torch.no_grad():
            h_pos = mod.encode_all_positions(hcache, chunk_size=256, mode="eval")
            ref_s = log_s[hcache.l01_idx]
            ref_r = rot[hcache.l01_idx]
            ref_f = feat[hcache.l01_idx]
            # Repeated identical chunked calls must be 100% bit-exact
            out_a = mod.predict_level_cross(
                level_idx=1,
                geom_cache=hcache,
                h_pos=h_pos,
                ref_log_s=ref_s,
                ref_v_rp=ref_r,
                ref_feat=ref_f,
                chunk_size=128,
                mode="eval",
                return_attn_stats=True,
            )
            out_b = mod.predict_level_cross(
                level_idx=1,
                geom_cache=hcache,
                h_pos=h_pos,
                ref_log_s=ref_s,
                ref_v_rp=ref_r,
                ref_feat=ref_f,
                chunk_size=128,
                mode="eval",
                return_attn_stats=True,
            )
            for idx_t in (0, 1, 2, 3, 8, 9, 10, 11):
                self.assertTrue(torch.equal(out_a[idx_t], out_b[idx_t]))
            assert out_a[12] is not None and out_b[12] is not None
            for idx_l in range(4):
                self.assertTrue(torch.equal(out_a[12][idx_l], out_b[12][idx_l]))
            # Single-call vs 128-chunk must match to machine precision (exact for pure-elementwise ops)
            out_full = mod.predict_level_cross(
                level_idx=1,
                geom_cache=hcache,
                h_pos=h_pos,
                ref_log_s=ref_s,
                ref_v_rp=ref_r,
                ref_feat=ref_f,
                chunk_size=100000,
                mode="eval",
                return_attn_stats=True,
            )
            for idx_t in (0, 1, 2, 3, 8, 9, 10, 11):
                self.assertTrue(torch.allclose(out_a[idx_t], out_full[idx_t], atol=1e-6, rtol=0.0))
            assert out_full[12] is not None
            for idx_l in range(4):
                self.assertTrue(torch.allclose(out_a[12][idx_l], out_full[12][idx_l], atol=1e-6, rtol=0.0))

    def test_gmkc_training_acceleration_helpers_exact_equivalence(self) -> None:
        from utils.smol_geom_context import (
            _d2_local_quant_global_impl,
            _precompute_ref_ellipsoid_metric_impl,
            _scale_aniso_impl,
            bijective_permute,
            compute_scale_anisotropy_features,
        )

        torch.manual_seed(2026)
        n = 512
        # 1. BijectivePermute exact forward & backward equivalence
        perm = torch.randperm(n, device=self.device)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(n, dtype=torch.int64, device=self.device)
        x1 = torch.randn((n, 7), device=self.device, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        w = torch.randn((n, 7), device=self.device)
        y1 = x1[inv_perm]
        (y1 * w).sum().backward()
        y2 = bijective_permute(x2, inv_perm, perm)
        (y2 * w).sum().backward()
        self.assertTrue(torch.equal(y1, y2))
        self.assertTrue(torch.equal(x1.grad, x2.grad))

        # 2. Branchless RefMetric & ScaleAniso equivalence (including ties)
        ls = torch.randn((n, 3), device=self.device) - 3.0
        ls[0] = torch.tensor([-2.0, -2.0, -2.0], device=self.device)
        ls[1] = torch.tensor([-1.0, -2.0, -2.0], device=self.device)
        ls[2] = torch.tensor([-2.0, -2.0, -1.0], device=self.device)
        vr = torch.randn((n, 3), device=self.device).clamp(-0.9, 0.9)
        r1, s1, m1, en1, ex1 = precompute_ref_ellipsoid_metric(ls, vr)
        r2, s2, m2, en2, ex2 = _precompute_ref_ellipsoid_metric_impl(ls, vr)
        for a, b in ((r1, r2), (s1, s2), (m1, m2), (en1, en2), (ex1, ex2)):
            self.assertLess(float((a - b).abs().max().item()), 1e-5)
        self.assertLess(
            float((compute_scale_anisotropy_features(ls) - _scale_aniso_impl(ls)).abs().max().item()),
            1e-5,
        )

        # 3. Branchless D2 local-quant-global forward & gradient equivalence
        q_loc = torch.randn((n, 4), device=self.device)
        q_loc = q_loc / torch.linalg.norm(q_loc, dim=-1, keepdim=True).clamp_min(1e-8)
        u_noise = torch.rand((n, 3), device=self.device) - 0.5
        rr1 = vr.detach().clone().requires_grad_(True)
        rs1 = torch.full((n, 3), 0.04, device=self.device, requires_grad=True)
        dr1 = global_v_rp_to_local_d2_v_rp(rr1, q_loc) + u_noise * rs1
        qr1 = local_v_rp_to_global_d2_v_rp(dr1, q_loc)
        (dr1.mean() + qr1.mean()).backward()

        rr2 = vr.detach().clone().requires_grad_(True)
        rs2 = torch.full((n, 3), 0.04, device=self.device, requires_grad=True)
        dr2, qr2 = _d2_local_quant_global_impl(rr2, q_loc, rs2, u_noise)
        (dr2.mean() + qr2.mean()).backward()

        self.assertLess(float((dr1 - dr2).abs().max().item()), 1e-5)
        self.assertLess(float((qr1 - qr2).abs().max().item()), 1e-5)
        self.assertLess(float((rr1.grad - rr2.grad).abs().max().item()), 1e-6)
        self.assertLess(float((rs1.grad - rs2.grad).abs().max().item()), 1e-6)

    def test_strided_context_update_option_r1_cadence_unbiased_and_invalidation(self) -> None:
        from scene.smol_gaussian_model import SmolGaussianModel
        from utils.smol_coordinate_compression import (
            SmolCoordinateCompressionConfig,
            SmolCoordinateCompressionHooks,
        )

        torch.manual_seed(2026)
        # 1. Config serialization: K=1 omits SCU fields; K=4 roundtrips cleanly
        base_ec = SmolEntropyContextConfig(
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
            cross_attn_mode="maha_kernel",
            hier_feature_context=True,
            hier_local_rot_frame=True,
        )
        cfg_k1 = SmolCoordinateCompressionConfig(entropy_context_config=base_ec)
        d_k1 = cfg_k1.to_dict()
        self.assertNotIn("entropy_update_interval", d_k1)
        self.assertNotIn("entropy_dense_warmup_steps", d_k1)
        self.assertNotIn("entropy_stride_scale_lambda", d_k1)

        cfg_k4 = SmolCoordinateCompressionConfig(
            entropy_context_config=base_ec,
            feature_nll_start_step=22000,
            entropy_update_interval=4,
            entropy_stride_scale_lambda=True,
            entropy_dense_warmup_steps=8,
            entropy_stage5_start_step=30000,
            entropy_target_steps=35000,
            octree_depth=16,
            dedup_policy="first",
            freeze_xyz=True,
        )
        cfg_rt = SmolCoordinateCompressionConfig.from_dict(cfg_k4.to_dict())
        self.assertEqual(cfg_rt.entropy_update_interval, 4)
        self.assertTrue(cfg_rt.entropy_stride_scale_lambda)
        self.assertEqual(cfg_rt.entropy_dense_warmup_steps, 8)
        self.assertEqual(cfg_rt.entropy_stage5_start_step, 30000)
        self.assertEqual(cfg_rt.entropy_target_steps, 35000)

        # 2. Build small SmolGaussianModel with explicit rotation & GMKC
        n_pts = 256
        xyz = self._make_surface_cloud(n_pts)
        model = SmolGaussianModel(
            feat_dim=8,
            octree_depth=16,
            use_explicit_rotation=True,
            use_mlp_scaling=False,
            device=self.device,
        )
        pcd = BasicPointCloud(
            points=xyz.detach().cpu().numpy().astype(np.float32),
            colors=np.random.RandomState(7).rand(n_pts, 3).astype(np.float32),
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
        hooks = SmolCoordinateCompressionHooks(cfg_k4)
        hooks.on_enter_feature_compression(model, global_step=20000)
        assert model.entropy_context is not None
        with torch.no_grad():
            for p in model.entropy_context.mlp_h.parameters():
                p.normal_(mean=0.0, std=0.05)

        lambda_q = 5e-4

        def _run_step(step: int, stage5: bool = False):
            model.optimizer.zero_grad(set_to_none=True)
            if stage5:
                hooks.on_enter_coordinate_compression(model, global_step=step)
                batch = hooks.prepare_coordinate_compression_step(
                    model, global_step=step, compute_stats=True
                )
                rinfo = hooks.compute_coordinate_rate_loss(
                    model, {}, global_step=step, lambda_q=lambda_q, compression_batch=batch
                )
            else:
                hooks.on_enter_feature_compression(model, global_step=step)
                batch = hooks.prepare_feature_compression_step(
                    model, global_step=step, compute_stats=True
                )
                rinfo = hooks.compute_feature_rate_loss(
                    model, {}, global_step=step, lambda_q=lambda_q, compression_batch=batch
                )
            proxy_recon = (
                batch.quantized_feature.square().mean()
                + batch.effective_scaling_controller.square().mean()
                + batch.quantized_rotation.square().mean()
            )
            loss = proxy_recon + rinfo["weighted_rate_loss"]
            loss.backward()
            return batch, rinfo

        # Warmup step before feature_nll_start_step
        b_warm, r_warm = _run_step(21999)
        self.assertTrue(bool(b_warm.lower_bound_stats.get("nll_warmup", False)))
        self.assertEqual(float(r_warm["weighted_rate_loss"].item()), 0.0)

        # Stage 4 dense warmup (22000..22007): all active with scale=1.0
        for st in (22000, 22003, 22007):
            b, r = _run_step(st)
            self.assertFalse(bool(b.lower_bound_stats.get("strided_cached_step", False)))
            self.assertAlmostEqual(float(b.lower_bound_stats["rate_weight_scale"]), 1.0, places=6)
            self.assertAlmostEqual(
                float(r["weighted_rate_loss"].item()),
                lambda_q * float(b.rate_loss.item()),
                places=7,
            )
            assert hooks._strided_cache is not None
            self.assertEqual(tuple(hooks._strided_cache["q_loc"].shape), (n_pts, 4))

        # Strided block (22008..22015): active on 22008, 22012 (scale=4), cached on others (scale=0)
        weight_sum = 0.0
        for st in range(22008, 22016):
            b, r = _run_step(st)
            is_cached = bool(b.lower_bound_stats.get("strided_cached_step", False))
            scale = float(b.lower_bound_stats["rate_weight_scale"])
            weight_sum += scale
            if (st - 22000) % 4 == 0:
                self.assertFalse(is_cached)
                self.assertAlmostEqual(scale, 4.0, places=6)
                self.assertAlmostEqual(
                    float(r["weighted_rate_loss"].item()),
                    4.0 * lambda_q * float(b.rate_loss.item()),
                    places=7,
                )
                mlp_has_grad = any(
                    p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
                    for p in model.entropy_context.mlp_h.parameters()
                )
                self.assertTrue(mlp_has_grad)
            else:
                self.assertTrue(is_cached)
                self.assertAlmostEqual(scale, 0.0, places=6)
                self.assertEqual(float(b.rate_loss.item()), 0.0)
                self.assertEqual(float(r["weighted_rate_loss"].item()), 0.0)
                self.assertIn("last_active_rate_loss", b.lower_bound_stats)
                # All mlp_h params MUST have grad is None on cached steps (Adam skips them cleanly)
                for pname, p in model.entropy_context.mlp_h.named_parameters():
                    self.assertIsNone(p.grad, f"Cached step should not populate grad on {pname}")
                # Option R1: raw_f, raw_s, raw_r MUST all receive finite non-zero gradients
                for attr_name, tensor in (
                    ("feature", model.get_feature),
                    ("scaling", model.get_scaling_controller_raw),
                    ("rotation", model.get_rotation_raw),
                ):
                    assert tensor is not None and tensor.grad is not None
                    self.assertTrue(bool(torch.isfinite(tensor.grad).all().item()), attr_name)
                    self.assertGreater(float(tensor.grad.abs().sum().item()), 0.0, attr_name)
        self.assertAlmostEqual(weight_sum, 8.0, places=6)

        # Stage 5 entry: commit invalidates cache and activates dense half-window (4 steps: 30000..30003)
        hooks.on_enter_coordinate_compression(model, global_step=30000)
        self.assertIsNone(hooks._strided_cache)
        self.assertEqual(hooks._stage5_enter_step, 30000)
        for st in (30000, 30001, 30003):
            b, _ = _run_step(st, stage5=True)
            self.assertFalse(bool(b.lower_bound_stats["strided_cached_step"]))
            self.assertAlmostEqual(float(b.lower_bound_stats["rate_weight_scale"]), 1.0, places=6)
        b_s5_act, _ = _run_step(30004, stage5=True)
        self.assertFalse(bool(b_s5_act.lower_bound_stats["strided_cached_step"]))
        self.assertAlmostEqual(float(b_s5_act.lower_bound_stats["rate_weight_scale"]), 4.0, places=6)
        b_s5_c, _ = _run_step(30005, stage5=True)
        self.assertTrue(bool(b_s5_c.lower_bound_stats["strided_cached_step"]))

        # Final polish dense window (34996..34999)
        b_pol, _ = _run_step(34997, stage5=True)
        self.assertFalse(bool(b_pol.lower_bound_stats["strided_cached_step"]))
        self.assertAlmostEqual(float(b_pol.lower_bound_stats["rate_weight_scale"]), 1.0, places=6)

        # Exact unbiased q_step recon-gradient check: scale=4.0 vs 1.0 gives 1x raw grad and 4x q_step grad
        g1 = torch.Generator(device=self.device).manual_seed(999)
        g4 = torch.Generator(device=self.device).manual_seed(999)
        model.optimizer.zero_grad(set_to_none=True)
        b1 = hooks.prepare_coordinate_compression_step(model, global_step=30000, generator=g1, compute_stats=False)
        (
            b1.quantized_feature.square().mean()
            + b1.effective_scaling_controller.square().mean()
            + b1.quantized_rotation.square().mean()
        ).backward()
        raw_grads_1 = (
            model.get_feature.grad.detach().clone(),
            model.get_scaling_controller_raw.grad.detach().clone(),
            model.get_rotation_raw.grad.detach().clone(),
        )
        step_grads_1 = (
            model.entropy_context.mlp_h.feature_raw_logits.grad[-1].detach().clone(),
            model.entropy_context.mlp_h.mlp_0.fc2.bias.grad[6].detach().clone(),
            model.entropy_context.mlp_h.rot_head_l0.fc2.bias.grad[6:9].detach().clone(),
        )
        model.optimizer.zero_grad(set_to_none=True)
        b4 = hooks.prepare_coordinate_compression_step(model, global_step=30100, generator=g4, compute_stats=False)
        self.assertTrue(torch.allclose(b1.quantized_feature, b4.quantized_feature, atol=1e-6))
        self.assertTrue(torch.allclose(b1.effective_scaling_controller, b4.effective_scaling_controller, atol=1e-6))
        self.assertTrue(torch.allclose(b1.quantized_rotation, b4.quantized_rotation, atol=1e-6))
        (
            b4.quantized_feature.square().mean()
            + b4.effective_scaling_controller.square().mean()
            + b4.quantized_rotation.square().mean()
        ).backward()
        raw_grads_4 = (
            model.get_feature.grad.detach().clone(),
            model.get_scaling_controller_raw.grad.detach().clone(),
            model.get_rotation_raw.grad.detach().clone(),
        )
        step_grads_4 = (
            model.entropy_context.mlp_h.feature_raw_logits.grad[-1].detach().clone(),
            model.entropy_context.mlp_h.mlp_0.fc2.bias.grad[6].detach().clone(),
            model.entropy_context.mlp_h.rot_head_l0.fc2.bias.grad[6:9].detach().clone(),
        )
        # L2 features (no children), all scales, and all rotations receive exact 1.0x recon grad;
        # all q_step heads receive exact 4.0x recon grad (matching 4.0x rate_loss on active steps).
        l2_idx = model.entropy_context.geom_cache.l2_idx
        self.assertTrue(torch.allclose(raw_grads_4[0][l2_idx], raw_grads_1[0][l2_idx], atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(raw_grads_4[1], raw_grads_1[1], atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(raw_grads_4[2], raw_grads_1[2], atol=1e-6, rtol=1e-5))
        for sg1, sg4 in zip(step_grads_1, step_grads_4):
            self.assertGreater(float(sg1.abs().max().item()), 1e-8)
            self.assertTrue(torch.allclose(sg4, 4.0 * sg1, atol=1e-6, rtol=1e-5))

        # Resume mid-stride after load_state_dict: cache invalidated -> forces safe active step (scale=1.0)
        st_dict = hooks.state_dict()
        hooks.load_state_dict(st_dict)
        self.assertIsNone(hooks._strided_cache)
        b_res, _ = _run_step(30005, stage5=True)
        self.assertFalse(bool(b_res.lower_bound_stats["strided_cached_step"]))
        self.assertAlmostEqual(float(b_res.lower_bound_stats["rate_weight_scale"]), 1.0, places=6)

        # Ablation switches: Option R2 ('global_iso') skips q_loc cache and entropy_step_recon_scale=False keeps 1x step grad
        cfg_r2 = SmolCoordinateCompressionConfig(
            entropy_context_config=base_ec,
            feature_nll_start_step=22000,
            entropy_update_interval=4,
            entropy_stride_scale_lambda=True,
            entropy_step_recon_scale=False,
            entropy_scu_cached_rot_mode="global_iso",
            entropy_dense_warmup_steps=8,
            entropy_stage5_start_step=30000,
            entropy_target_steps=35000,
        )
        cfg_r2_rt = SmolCoordinateCompressionConfig.from_dict(cfg_r2.to_dict())
        self.assertFalse(cfg_r2_rt.entropy_step_recon_scale)
        self.assertEqual(cfg_r2_rt.entropy_scu_cached_rot_mode, "global_iso")
        hooks_r2 = SmolCoordinateCompressionHooks(cfg_r2_rt)
        hooks_r2._stage5_enter_step = 30000
        model.optimizer.zero_grad(set_to_none=True)
        b_r2_act = hooks_r2.prepare_coordinate_compression_step(model, global_step=30100, compute_stats=False)
        assert hooks_r2._strided_cache is not None
        self.assertIsNone(hooks_r2._strided_cache["q_loc"])
        b_r2_cac = hooks_r2.prepare_coordinate_compression_step(model, global_step=30101, compute_stats=False)
        self.assertTrue(bool(b_r2_cac.lower_bound_stats["strided_cached_step"]))
        self.assertEqual(tuple(b_r2_cac.quantized_rotation.shape), (model.num_gaussians, 3))
        (
            b_r2_cac.quantized_feature.square().mean()
            + b_r2_cac.effective_scaling_controller.square().mean()
            + b_r2_cac.quantized_rotation.square().mean()
        ).backward()
        self.assertGreater(float(model.get_rotation_raw.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
