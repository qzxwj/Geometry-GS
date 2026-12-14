"""Unit tests for Link 3-self: per-Gaussian explicit self-geometry conditioned feature entropy."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import torch

from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_canonicalization import build_octahedral_perm_quaternions, quat_mul
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
)
from utils.smol_entropy_model import (
    SmolEntropyContextConfig,
    SmolProbabilityMLP,
    SmolProbabilityMLPConfig,
    compute_self_geometry_context,
)
from utils.smol_package_codec import (
    decode_smol_package,
    export_smol_package,
)
from utils.smol_quantization import (
    SmolQuantizationConfig,
    prepare_compression_batch,
    v_rp_to_quaternion,
)


def _make_pcd(num_pts: int = 48, seed: int = 7) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.5, 0.5, size=(num_pts, 3)).astype(np.float32)
    cols = rng.uniform(0.0, 1.0, size=(num_pts, 3)).astype(np.float32)
    norms = np.zeros_like(pts)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


def _build_ctx_model(
    *,
    num_pts: int,
    ctx_mode: str,
    ctx_hidden: int,
    enter_coord_stage: bool = False,
) -> SmolGaussianModel:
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
    model.create_from_pcd(_make_pcd(num_pts), spatial_lr_scale=1.0)
    hooks = SmolCoordinateCompressionHooks(
        SmolCoordinateCompressionConfig(
            quant_config=SmolQuantizationConfig(rate_loss_norm_mode="per_splat"),
            entropy_context_config=SmolEntropyContextConfig(
                mlp_config=SmolProbabilityMLPConfig(
                    feat_dim=8,
                    rotation_dim=3,
                    q_base_rotation=0.08,
                    feat_geom_ctx=True,
                    feat_geom_ctx_mode=ctx_mode,
                    feat_geom_ctx_hidden=ctx_hidden,
                ),
            ),
            octree_depth=12,
        )
    )
    hooks.on_enter_feature_compression(model, global_step=20_000)
    if enter_coord_stage:
        hooks.on_enter_coordinate_compression(model, global_step=30_000)
    return model


class TestSmolFeatGeomCtx(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for Smol feat_geom_ctx tests.")
        torch.manual_seed(123)

    def _assert_fp16_package_roundtrip(
        self,
        *,
        ctx_mode: str,
        ctx_hidden: int,
    ) -> None:
        model = _build_ctx_model(
            num_pts=64,
            ctx_mode=ctx_mode,
            ctx_hidden=ctx_hidden,
            enter_coord_stage=True,
        )
        assert model.entropy_context is not None
        mlp = model.entropy_context.mlp_h
        head = mlp.geom_res if ctx_mode == "res_mlp" else mlp.geom_mod
        assert head is not None
        # Give the conditioning head active non-zero weights so Pass 2 materially alters feature CDFs & steps.
        with torch.no_grad():
            head[-1].weight.normal_(0.0, 0.15)
            head[-1].bias.normal_(0.0, 0.05)

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, f"test_feat_geom_ctx_{ctx_mode}_fp16.zip")
            enc = export_smol_package(
                model=model,
                zip_path=zip_path,
                mlp_dtype="float16",
                context_batch_size=19,  # intentionally non-power-of-2 chunking to test boundary determinism
                return_int_cdf_hashes=True,
            )
            dec = decode_smol_package(
                zip_path=zip_path,
                device="cuda",
                verify_integrity=True,
                return_int_cdf_hashes=True,
            )

            mlp_manifest = enc["manifest"]["probability_model_config"]["mlp_h"]
            self.assertTrue(bool(mlp_manifest["feat_geom_ctx"]))
            self.assertEqual(mlp_manifest["feat_geom_ctx_mode"], ctx_mode)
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

    def test_self_geometry_context_o24_and_d2_exact_invariance(self) -> None:
        device = torch.device("cuda")
        N = 64
        log_s = torch.randn((N, 3), device=device, dtype=torch.float32) * 1.5 - 3.5
        v_rp = torch.rand((N, 3), device=device, dtype=torch.float32) * 1.8 - 0.9
        q_unit = v_rp_to_quaternion(v_rp)

        g_ref = compute_self_geometry_context(log_s, v_rp)
        self.assertEqual(tuple(g_ref.shape), (N, 9))
        self.assertTrue(bool(torch.isfinite(g_ref).all().item()))
        # Upper-tri tilde_Sigma must be bounded in [-1, 1] and trace == 1
        sig6 = g_ref[:, 3:9]
        self.assertLessEqual(float(sig6.abs().max().item()), 1.0 + 1e-5)
        tr = sig6[:, 0] + sig6[:, 3] + sig6[:, 5]
        self.assertLess(float((tr - 1.0).abs().max().item()), 1e-5)

        # Verify invariance across all 24 O24 axis permutations & D2 sign flips
        perm_quats, code_to_id = build_octahedral_perm_quaternions(device=device, dtype=torch.float32)
        perms = [
            (0, 1, 2), (0, 2, 1), (1, 0, 2),
            (1, 2, 0), (2, 0, 1), (2, 1, 0),
        ]
        for perm in perms:
            code = perm[0] * 9 + perm[1] * 3 + perm[2]
            pid = int(code_to_id[code].item())
            ls_p = log_s[:, list(perm)]
            for b in range(4):
                q_comp = perm_quats[pid, b].unsqueeze(0).expand(N, 4)
                q_new = quat_mul(q_unit, q_comp)
                # Ensure w not too close to 0 before dividing into v_rp
                mask = q_new[:, 0].abs() > 0.1
                if not bool(mask.any().item()):
                    continue
                v_new = q_new[mask, 1:4] / q_new[mask, 0:1]
                g_new = compute_self_geometry_context(ls_p[mask], v_new)
                max_diff = float((g_new - g_ref[mask]).abs().max().item())
                self.assertLess(max_diff, 1e-5, f"O24 invariance failed for perm={perm}, branch={b}")

        # Verify circular-disk in-plane spin invariance (s0 == s1 > s2)
        ls_circ = torch.tensor([[-2.0, -2.0, -5.0]], device=device).expand(16, 3)
        q0 = v_rp_to_quaternion(v_rp[:16])
        theta = torch.linspace(0.1, 1.2, 16, device=device)
        q_spin = torch.stack(
            [torch.cos(theta / 2), torch.zeros_like(theta), torch.zeros_like(theta), torch.sin(theta / 2)],
            dim=-1,
        )
        q_rot = quat_mul(q0, q_spin)
        mask = q_rot[:, 0].abs() > 0.1
        g0 = compute_self_geometry_context(ls_circ[mask], v_rp[:16][mask])
        g1 = compute_self_geometry_context(ls_circ[mask], q_rot[mask, 1:4] / q_rot[mask, 0:1])
        self.assertLess(float((g1 - g0).abs().max().item()), 1e-5)

    def test_zero_init_exact_equivalence_and_param_count(self) -> None:
        device = torch.device("cuda")
        cfg_base = SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, feat_geom_ctx=False)
        cfg_ctx = SmolProbabilityMLPConfig(
            feat_dim=8, rotation_dim=3, feat_geom_ctx=True, feat_geom_ctx_hidden=32
        )
        mlp_base = SmolProbabilityMLP(cfg_base).to(device)
        mlp_ctx = SmolProbabilityMLP(cfg_ctx).to(device)
        mlp_ctx.net.load_state_dict(mlp_base.net.state_dict())

        p_base = mlp_base.parameter_summary()["total_params"]
        p_ctx = mlp_ctx.parameter_summary()["total_params"]
        # Exact extra params: Linear(9, 32) = 320 + Linear(32, 256) = 8448 -> 8768
        self.assertEqual(p_ctx - p_base, 9 * 32 + 32 + 32 * 256 + 256)

        h = torch.randn((32, 96), device=device, dtype=torch.float32)
        g = torch.randn((32, 9), device=device, dtype=torch.float32)
        ep_base = mlp_base(h, mode="eval")
        ep_ctx_p1 = mlp_ctx(h, mode="eval", return_pre_h2=True)
        self.assertIsNotNone(ep_ctx_p1.pre_h2)
        fm, fs, rq, fst = mlp_ctx.forward_feature_from_pre_h2(ep_ctx_p1.pre_h2, g)
        self.assertLess(float((fm - ep_base.feature_mean).abs().max().item()), 1e-6)
        self.assertLess(float((fs - ep_base.feature_std).abs().max().item()), 1e-6)
        self.assertLess(float((rq - ep_base.feature_quant_adjustment).abs().max().item()), 1e-6)
        self.assertLess(float((fst - ep_base.feature_step).abs().max().item()), 1e-6)

    def test_train_detach_gradient_isolation_and_film_grad_flow(self) -> None:
        model = _build_ctx_model(num_pts=48, ctx_mode="film", ctx_hidden=32)

        # Perturb geom_mod last layer slightly so gamma/beta gradients flow immediately
        assert model.entropy_context is not None
        assert model.entropy_context.mlp_h.geom_mod is not None
        with torch.no_grad():
            model.entropy_context.mlp_h.geom_mod[-1].weight.normal_(0.0, 0.05)

        model.zero_grad(set_to_none=True)
        batch = prepare_compression_batch(model=model, mode="train", compute_stats=True)
        # Backprop ONLY feature rate_f: must NOT leak any gradient into explicit scale or rotation!
        batch.rate_f.backward()

        self.assertIsNone(model._scaling_controller.grad)
        self.assertIsNone(model._explicit_rotation.grad)
        self.assertIsNotNone(model._feature.grad)
        self.assertGreater(float(model._feature.grad.abs().sum().item()), 0.0)

        geom_mod_grad_sum = sum(
            float(p.grad.abs().sum().item())
            for p in model.entropy_context.mlp_h.geom_mod.parameters()
            if p.grad is not None
        )
        self.assertGreater(geom_mod_grad_sum, 0.0)

    def test_package_float16_bitexact_roundtrip_and_cdf_hashes(self) -> None:
        self._assert_fp16_package_roundtrip(ctx_mode="film", ctx_hidden=32)

    def test_res_mlp_zero_init_param_count_and_config_roundtrip(self) -> None:
        device = torch.device("cuda")
        cfg_base = SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, feat_geom_ctx=False)
        cfg_res = SmolProbabilityMLPConfig(
            feat_dim=8,
            rotation_dim=3,
            feat_geom_ctx=True,
            feat_geom_ctx_mode="res_mlp",
            feat_geom_ctx_hidden=32,
        )
        # Backward compat: legacy dict without feat_geom_ctx_mode defaults to 'film'
        legacy_dict = cfg_res.to_dict()
        legacy_dict.pop("feat_geom_ctx_mode")
        self.assertEqual(SmolProbabilityMLPConfig.from_dict(legacy_dict).feat_geom_ctx_mode, "film")
        # Roundtrip equality for both active and disabled configs
        self.assertEqual(SmolProbabilityMLPConfig.from_dict(cfg_res.to_dict()), cfg_res)
        cfg_off = SmolProbabilityMLPConfig(
            feat_dim=8, rotation_dim=3, feat_geom_ctx=False, feat_geom_ctx_mode="res_mlp"
        )
        self.assertEqual(SmolProbabilityMLPConfig.from_dict(cfg_off.to_dict()), cfg_off)

        mlp_base = SmolProbabilityMLP(cfg_base).to(device)
        mlp_res = SmolProbabilityMLP(cfg_res).to(device)
        mlp_res.net.load_state_dict(mlp_base.net.state_dict())
        self.assertIsNone(mlp_res.geom_mod)
        self.assertIsNotNone(mlp_res.geom_res)

        p_base = mlp_base.parameter_summary()["total_params"]
        p_res = mlp_res.parameter_summary()["total_params"]
        # Exact extra params: Linear(128+9, 32) = 4416 + Linear(32, 17) = 561 -> 4977
        self.assertEqual(p_res - p_base, (128 + 9) * 32 + 32 + 32 * 17 + 17)

        h = torch.randn((32, 96), device=device, dtype=torch.float32)
        g = torch.randn((32, 9), device=device, dtype=torch.float32)
        ep_base = mlp_base(h, mode="eval")
        ep_res_p1 = mlp_res(h, mode="eval", return_pre_h2=True)
        self.assertIsNotNone(ep_res_p1.pre_h2)
        fm, fs, rq, fst = mlp_res.forward_feature_from_pre_h2(ep_res_p1.pre_h2, g)
        self.assertLess(float((fm - ep_base.feature_mean).abs().max().item()), 1e-6)
        self.assertLess(float((fs - ep_base.feature_std).abs().max().item()), 1e-6)
        self.assertLess(float((rq - ep_base.feature_quant_adjustment).abs().max().item()), 1e-6)
        self.assertLess(float((fst - ep_base.feature_step).abs().max().item()), 1e-6)

    def test_res_mlp_trunk_detach_and_geom_grad_isolation(self) -> None:
        device = torch.device("cuda")
        # 1. Exact h2.detach() proof: perturbing geom_res weights must NOT change dL/d(pre_h2)
        # for a fixed linear upstream gradient on (f_ms, raw_q_f).
        cfg_res = SmolProbabilityMLPConfig(
            feat_dim=8,
            rotation_dim=3,
            feat_geom_ctx=True,
            feat_geom_ctx_mode="res_mlp",
            feat_geom_ctx_hidden=32,
        )
        mlp_res = SmolProbabilityMLP(cfg_res).to(device)
        pre_h2_0 = torch.randn((32, 128), device=device, dtype=torch.float32, requires_grad=True)
        g = torch.randn((32, 9), device=device, dtype=torch.float32)
        w_m = torch.randn((32, 8), device=device)
        w_q = torch.randn((32, 1), device=device)

        fm0, _, rq0, _ = mlp_res.forward_feature_from_pre_h2(pre_h2_0, g)
        ((fm0 * w_m).sum() + (rq0 * w_q).sum()).backward()
        assert pre_h2_0.grad is not None
        grad_trunk_zero = pre_h2_0.grad.detach().clone()

        assert mlp_res.geom_res is not None
        with torch.no_grad():
            mlp_res.geom_res[-1].weight.normal_(0.0, 0.2)
            mlp_res.geom_res[-1].bias.normal_(0.0, 0.1)
        pre_h2_1 = pre_h2_0.detach().clone().requires_grad_(True)
        fm1, _, rq1, _ = mlp_res.forward_feature_from_pre_h2(pre_h2_1, g)
        self.assertGreater(float((fm1 - fm0).abs().max().item()), 1e-3)
        ((fm1 * w_m).sum() + (rq1 * w_q).sum()).backward()
        assert pre_h2_1.grad is not None
        self.assertTrue(torch.equal(grad_trunk_zero, pre_h2_1.grad))

        # 2. Full train-mode prepare_compression_batch isolation check
        model = _build_ctx_model(num_pts=48, ctx_mode="res_mlp", ctx_hidden=32)
        assert model.entropy_context is not None
        assert model.entropy_context.mlp_h.geom_res is not None
        with torch.no_grad():
            model.entropy_context.mlp_h.geom_res[-1].weight.normal_(0.0, 0.05)

        model.zero_grad(set_to_none=True)
        batch = prepare_compression_batch(model=model, mode="train", compute_stats=True)
        batch.rate_f.backward()

        self.assertIsNone(model._scaling_controller.grad)
        self.assertIsNone(model._explicit_rotation.grad)
        self.assertIsNotNone(model._feature.grad)
        self.assertGreater(float(model._feature.grad.abs().sum().item()), 0.0)
        # Trunk fc2 still trains normally via fc3_feat(h2)
        self.assertIsNotNone(model.entropy_context.mlp_h.net[2].weight.grad)
        self.assertGreater(float(model.entropy_context.mlp_h.net[2].weight.grad.abs().sum().item()), 0.0)
        geom_res_grad_sum = sum(
            float(p.grad.abs().sum().item())
            for p in model.entropy_context.mlp_h.geom_res.parameters()
            if p.grad is not None
        )
        self.assertGreater(geom_res_grad_sum, 0.0)

    def test_res_mlp_package_float16_bitexact_roundtrip_and_cdf_hashes(self) -> None:
        self._assert_fp16_package_roundtrip(ctx_mode="res_mlp", ctx_hidden=32)

    def test_split_film_param_count_zero_init_and_bidirectional_branch_isolation(self) -> None:
        device = torch.device("cuda")
        cfg_base = SmolProbabilityMLPConfig(feat_dim=8, rotation_dim=3, feat_geom_ctx=False)
        cfg_sf = SmolProbabilityMLPConfig(
            feat_dim=8,
            rotation_dim=3,
            feat_geom_ctx=True,
            feat_geom_ctx_mode="split_film",
            feat_geom_ctx_hidden=16,
        )
        self.assertEqual(SmolProbabilityMLPConfig.from_dict(cfg_sf.to_dict()), cfg_sf)

        mlp_base = SmolProbabilityMLP(cfg_base).to(device)
        mlp_sf = SmolProbabilityMLP(cfg_sf).to(device)
        self.assertIsNotNone(mlp_sf.fc3_geom)
        self.assertIsNotNone(mlp_sf.fc3_feat)
        self.assertIsNotNone(mlp_sf.geom_mod)
        self.assertIsNone(mlp_sf.geom_res)

        p_base = mlp_base.parameter_summary()["total_params"]
        p_sf = mlp_sf.parameter_summary()["total_params"]
        # Splitting fc3 saves 128*31 - (64*14 + 64*17) = 1984 params; geom_mod (9->16->128) adds 2336 -> net +352!
        self.assertEqual(p_sf - p_base, 352)

        # Verify step zero-init and zero-init FiLM identity
        h = torch.randn((32, 96), device=device, dtype=torch.float32)
        g = torch.randn((32, 9), device=device, dtype=torch.float32)
        ep_p1 = mlp_sf(h, mode="eval", return_pre_h2=True)
        self.assertIsNotNone(ep_p1.pre_h2)
        self.assertLess(float((ep_p1.feature_step - cfg_sf.q_base_feature).abs().max().item()), 1e-6)
        self.assertLess(float((ep_p1.scaling_step - cfg_sf.q_base_scaling).abs().max().item()), 1e-6)
        assert ep_p1.rotation_step is not None
        self.assertLess(float((ep_p1.rotation_step - cfg_sf.q_base_rotation).abs().max().item()), 1e-6)

        fm, fs, rq, fst = mlp_sf.forward_feature_from_pre_h2(ep_p1.pre_h2, g)
        self.assertLess(float((fm - ep_p1.feature_mean).abs().max().item()), 1e-6)
        self.assertLess(float((fs - ep_p1.feature_std).abs().max().item()), 1e-6)
        self.assertLess(float((rq - ep_p1.feature_quant_adjustment).abs().max().item()), 1e-6)
        self.assertLess(float((fst - ep_p1.feature_step).abs().max().item()), 1e-6)

        # Full train-mode bidirectional fc2/fc3 branch decoupling test
        model = _build_ctx_model(num_pts=48, ctx_mode="split_film", ctx_hidden=16)
        assert model.entropy_context is not None
        mlp = model.entropy_context.mlp_h
        assert mlp.geom_mod is not None and mlp.fc3_geom is not None and mlp.fc3_feat is not None
        with torch.no_grad():
            mlp.geom_mod[-1].weight.normal_(0.0, 0.1)

        # Direction 1: rate_f backward -> zero grad on geometry params, fc3_geom, and fc2 geom rows [:64];
        # non-zero grad on fc3_feat, geom_mod, fc2 feat rows [64:], fc1, and hash_grid.
        model.zero_grad(set_to_none=True)
        batch = prepare_compression_batch(model=model, mode="train", compute_stats=True)
        batch.rate_f.backward()

        self.assertIsNone(model._scaling_controller.grad)
        self.assertIsNone(model._explicit_rotation.grad)
        self.assertIsNone(mlp.fc3_geom.weight.grad)
        assert mlp.net[2].weight.grad is not None and mlp.net[2].bias.grad is not None
        self.assertEqual(float(mlp.net[2].weight.grad[:64].abs().sum().item()), 0.0)
        self.assertEqual(float(mlp.net[2].bias.grad[:64].abs().sum().item()), 0.0)
        self.assertGreater(float(mlp.net[2].weight.grad[64:].abs().sum().item()), 0.0)
        self.assertIsNotNone(mlp.fc3_feat.weight.grad)
        self.assertGreater(float(mlp.fc3_feat.weight.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(mlp.net[0].weight.grad)
        self.assertGreater(float(mlp.net[0].weight.grad.abs().sum().item()), 0.0)
        geom_mod_grad = sum(
            float(p.grad.abs().sum().item()) for p in mlp.geom_mod.parameters() if p.grad is not None
        )
        self.assertGreater(geom_mod_grad, 0.0)

        # Direction 2: (rate_s + rate_r) backward -> zero grad on fc3_feat, geom_mod, and fc2 feat rows [64:];
        # non-zero grad on fc3_geom and fc2 geom rows [:64].
        model.zero_grad(set_to_none=True)
        batch2 = prepare_compression_batch(model=model, mode="train", compute_stats=True)
        assert batch2.rate_r is not None
        (batch2.rate_s + batch2.rate_r).backward()

        self.assertIsNone(mlp.fc3_feat.weight.grad)
        for p in mlp.geom_mod.parameters():
            self.assertIsNone(p.grad)
        assert mlp.net[2].weight.grad is not None and mlp.net[2].bias.grad is not None
        self.assertEqual(float(mlp.net[2].weight.grad[64:].abs().sum().item()), 0.0)
        self.assertEqual(float(mlp.net[2].bias.grad[64:].abs().sum().item()), 0.0)
        self.assertGreater(float(mlp.net[2].weight.grad[:64].abs().sum().item()), 0.0)
        self.assertIsNotNone(mlp.fc3_geom.weight.grad)
        self.assertGreater(float(mlp.fc3_geom.weight.grad.abs().sum().item()), 0.0)

    def test_split_film_package_float16_bitexact_roundtrip_and_cdf_hashes(self) -> None:
        self._assert_fp16_package_roundtrip(ctx_mode="split_film", ctx_hidden=16)


if __name__ == "__main__":
    unittest.main()
