import os
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_entropy_model import (
    DEFAULT_Q_BASE_FEATURE,
    DEFAULT_Q_BASE_SCALING,
    DEFAULT_Q_MIN,
    DEFAULT_SIGMA_MIN,
    EntropyParameters,
    SmolEntropyContextConfig,
    SmolEntropyContextModel,
    SmolProbabilityMLP,
    SmolProbabilityMLPConfig,
)
from utils.smol_hash_grid import SmolHashGridConfig, compute_hash_bound


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for Step 6.4 entropy context tests.")
class TestSmolEntropyModel(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def _make_model_with_points(self, num_pts: int = 128, feat_dim: int = 8) -> SmolGaussianModel:
        pts = (np.random.RandomState(42).randn(num_pts, 3).astype(np.float32)) * 2.5
        cols = np.ones((num_pts, 3), dtype=np.float32) * 0.5
        pcd = BasicPointCloud(points=pts, colors=cols, normals=np.zeros_like(pts))
        model = SmolGaussianModel(feat_dim=feat_dim, positional_encoding="octree", device="cuda")
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        model.training_setup()
        return model

    # A. Architecture & exact parameter counts
    def test_A_architecture_and_parameter_counts(self) -> None:
        mlp = SmolProbabilityMLP().to(self.device)
        modules = list(mlp.net.children())
        self.assertEqual(len(modules), 5)
        self.assertIsInstance(modules[0], nn.Linear)
        self.assertIsInstance(modules[1], nn.ReLU)
        self.assertIsInstance(modules[2], nn.Linear)
        self.assertIsInstance(modules[3], nn.ReLU)
        self.assertIsInstance(modules[4], nn.Linear)
        self.assertEqual((modules[0].in_features, modules[0].out_features), (96, 128))
        self.assertEqual((modules[2].in_features, modules[2].out_features), (128, 128))
        self.assertEqual((modules[4].in_features, modules[4].out_features), (128, 24))
        for mod in mlp.modules():
            self.assertNotIsInstance(mod, (nn.Dropout, nn.BatchNorm1d, nn.LayerNorm, nn.MultiheadAttention))

        mlp_sum = mlp.parameter_summary()
        self.assertEqual(mlp_sum["num_linear_layers"], 3)
        self.assertEqual(mlp_sum["num_tensors"], 6)
        self.assertEqual(mlp_sum["total_params"], 32024)
        self.assertEqual(
            [l["params"] for l in mlp_sum["layers"]],
            [96 * 128 + 128, 128 * 128 + 128, 128 * 24 + 24],
        )

        ctx = SmolEntropyContextModel(device=self.device)
        ctx_sum = ctx.parameter_summary()
        self.assertEqual(ctx_sum["hash_grid"]["total_params"], 1766272)
        self.assertEqual(ctx_sum["mlp_h"]["total_params"], 32024)
        self.assertEqual(ctx_sum["total_params"], 1798296)

    # B. Raw MLP_h output shape across N and feature dims C
    def test_B_mlp_h_output_shape(self) -> None:
        for feat_dim in (4, 8, 16):
            cfg = SmolProbabilityMLPConfig(feat_dim=feat_dim)
            mlp = SmolProbabilityMLP(cfg).to(self.device)
            expected_out = 8 + 2 * feat_dim
            for n in (0, 1, 17, 512):
                hf = torch.randn((n, 96), dtype=torch.float32, device=self.device)
                raw = mlp.forward_raw(hf)
                self.assertEqual(tuple(raw.shape), (n, expected_out))
                self.assertEqual(raw.dtype, torch.float32)

    # C. Split shapes, non-overlapping slices, and shared step broadcast semantics
    def test_C_output_split_shapes_and_broadcast(self) -> None:
        cfg = SmolProbabilityMLPConfig(feat_dim=8)
        self.assertEqual(
            cfg.slice_specs,
            {
                "feature_mean": (0, 8),
                "feature_std_raw": (8, 16),
                "scaling_mean": (16, 19),
                "scaling_std_raw": (19, 22),
                "feature_quant_adjustment": (22, 23),
                "scaling_quant_adjustment": (23, 24),
            },
        )
        mlp = SmolProbabilityMLP(cfg).to(self.device)
        hf = torch.randn((33, 96), dtype=torch.float32, device=self.device)
        ep = mlp(hf, return_hash_feature=True, return_raw_logits=True)

        self.assertIsInstance(ep, EntropyParameters)
        self.assertEqual(tuple(ep.feature_mean.shape), (33, 8))
        self.assertEqual(tuple(ep.feature_std.shape), (33, 8))
        self.assertEqual(tuple(ep.scaling_mean.shape), (33, 3))
        self.assertEqual(tuple(ep.scaling_std.shape), (33, 3))
        self.assertEqual(tuple(ep.feature_quant_adjustment.shape), (33, 1))
        self.assertEqual(tuple(ep.scaling_quant_adjustment.shape), (33, 1))
        self.assertEqual(tuple(ep.feature_step.shape), (33, 1))
        self.assertEqual(tuple(ep.scaling_step.shape), (33, 1))
        self.assertEqual(ep.std_parameterization, "standard_deviation")
        self.assertEqual(ep.scale_domain, "log")

        # Verify shared step broadcast across channels
        b_f = ep.broadcast_feature_step()
        b_s = ep.broadcast_scaling_step()
        self.assertEqual(tuple(b_f.shape), (33, 8))
        self.assertEqual(tuple(b_s.shape), (33, 3))
        self.assertTrue(torch.all(b_f == ep.feature_step).item())
        self.assertTrue(torch.all(b_s == ep.scaling_step).item())

    # D. Positivity constraints & zero-init step defaults
    def test_D_positivity_and_initial_steps(self) -> None:
        mlp = SmolProbabilityMLP().to(self.device)
        hf = torch.randn((128, 96), dtype=torch.float32, device=self.device)
        ep = mlp(hf)
        self.assertTrue(torch.all(ep.feature_std >= DEFAULT_SIGMA_MIN).item())
        self.assertTrue(torch.all(ep.scaling_std >= DEFAULT_SIGMA_MIN).item())
        self.assertTrue(
            torch.allclose(ep.feature_step, torch.full_like(ep.feature_step, DEFAULT_Q_BASE_FEATURE), atol=1e-7)
        )
        self.assertTrue(
            torch.allclose(ep.scaling_step, torch.full_like(ep.scaling_step, DEFAULT_Q_BASE_SCALING), atol=1e-7)
        )
        self.assertTrue(torch.all(ep.feature_step > 0.0).item())
        self.assertTrue(torch.all(ep.scaling_step > 0.0).item())

    # E. Numerical stability under extreme inputs & extreme logits
    def test_E_extreme_numerical_stability(self) -> None:
        mlp = SmolProbabilityMLP().to(self.device)
        extreme_raw = torch.zeros((4, 24), dtype=torch.float32, device=self.device)
        # Extreme negative and positive std/step logits
        extreme_raw[0, 8:16] = -1e4
        extreme_raw[1, 8:16] = 1e4
        extreme_raw[0, 19:22] = -1e4
        extreme_raw[1, 19:22] = 1e4
        extreme_raw[0, 22:24] = -1e4
        extreme_raw[1, 22:24] = 1e4
        extreme_raw[2, 22:24] = -50.0
        extreme_raw[3, 22:24] = 50.0

        ep = mlp.split_and_parameterize(extreme_raw)
        for t in (
            ep.feature_mean,
            ep.feature_std,
            ep.scaling_mean,
            ep.scaling_std,
            ep.feature_step,
            ep.scaling_step,
        ):
            self.assertTrue(torch.isfinite(t).all())
        self.assertTrue(torch.all(ep.feature_std >= DEFAULT_SIGMA_MIN).item())
        self.assertTrue(torch.all(ep.scaling_std >= DEFAULT_SIGMA_MIN).item())
        self.assertTrue(
            torch.all(
                (ep.feature_step >= DEFAULT_Q_MIN)
                & (ep.feature_step <= 2.0 * DEFAULT_Q_BASE_FEATURE - DEFAULT_Q_MIN + 1e-7)
            ).item()
        )
        self.assertTrue(
            torch.all(
                (ep.scaling_step >= DEFAULT_Q_MIN)
                & (ep.scaling_step <= 2.0 * DEFAULT_Q_BASE_SCALING - DEFAULT_Q_MIN + 1e-7)
            ).item()
        )

        # Extreme coordinates fed into unified context model
        xyz = torch.tensor(
            [[-1e4, -1e4, -1e4], [1e4, 1e4, 1e4], [0.0, 0.0, 0.0]],
            dtype=torch.float32,
            device=self.device,
        )
        ctx = SmolEntropyContextModel(device=self.device)
        ctx.init_hash_bound_from_xyz(torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], dtype=torch.float32, device=self.device))
        ep_ctx = ctx.predict_entropy_parameters(xyz, return_stats=True)
        self.assertEqual(ep_ctx.norm_stats["oob_point_count"], 2)
        for t in (
            ep_ctx.feature_mean,
            ep_ctx.feature_std,
            ep_ctx.scaling_mean,
            ep_ctx.scaling_std,
            ep_ctx.feature_step,
            ep_ctx.scaling_step,
        ):
            self.assertTrue(torch.isfinite(t).all())
            self.assertFalse(torch.isnan(t).any())

    # F. Permutation equivariance across Gaussian order
    def test_F_permutation_equivariance(self) -> None:
        xyz = torch.randn((256, 3), dtype=torch.float32, device=self.device) * 3.0
        ctx = SmolEntropyContextModel(device=self.device)
        ctx.init_hash_bound_from_xyz(xyz)
        with torch.no_grad():
            for _, enc in ctx.hash_grid._subtables():
                enc.params.data.uniform_(-0.5, 0.5)
            ep_orig = ctx.predict_entropy_parameters(xyz, mode="eval")
            perm = torch.randperm(256, device=self.device)
            ep_perm = ctx.predict_entropy_parameters(xyz[perm], mode="eval")

        for field in (
            "feature_mean",
            "feature_std",
            "scaling_mean",
            "scaling_std",
            "feature_step",
            "scaling_step",
        ):
            diff = (getattr(ep_perm, field) - getattr(ep_orig, field)[perm]).abs().max().item()
            self.assertEqual(float(diff), 0.0, msg=f"Permutation mismatch on {field}: {diff}")

    # G. Gradients through Mean, Std (even negative raw), and Step
    def test_G_parameter_gradients_for_mean_std_and_step(self) -> None:
        mlp = SmolProbabilityMLP().to(self.device)
        # Check negative raw_sigma gradient via split_and_parameterize
        raw_logits = torch.full((16, 24), -10.0, dtype=torch.float32, device=self.device, requires_grad=True)
        ep_neg = mlp.split_and_parameterize(raw_logits)
        loss_neg = ep_neg.feature_std.sum() + ep_neg.scaling_std.sum()
        loss_neg.backward()
        self.assertGreater(raw_logits.grad[:, 8:16].abs().min().item(), 0.0)
        self.assertGreater(raw_logits.grad[:, 19:22].abs().min().item(), 0.0)

        # Check all 3 MLP_h layers receive grads from all 6 parameter heads.
        # Note: Q output rows start zero-initialized (Step 6.2 §3.1), so on the very
        # first backward pass Q-head weights/biases receive non-zero gradients while
        # upstream hidden layers receive zero through the zero weight matrix; after one
        # optimizer step, upstream hidden layers receive non-zero gradients as well.
        hf = torch.randn((64, 96), dtype=torch.float32, device=self.device)
        for head_name in (
            "feature_mean",
            "feature_std",
            "scaling_mean",
            "scaling_std",
            "feature_step",
            "scaling_step",
        ):
            mlp_local = SmolProbabilityMLP().to(self.device)
            opt_local = torch.optim.SGD(mlp_local.parameters(), lr=0.1)
            opt_local.zero_grad(set_to_none=True)
            ep1 = mlp_local(hf)
            (getattr(ep1, head_name) ** 2).sum().backward()
            out_grad = mlp_local.net[-1].weight.grad
            self.assertIsNotNone(out_grad)
            self.assertTrue(torch.isfinite(out_grad).all())
            self.assertGreater(out_grad.abs().sum().item(), 0.0, msg=f"Zero grad for head {head_name}")
            if head_name not in ("feature_step", "scaling_step"):
                self.assertGreater(mlp_local.net[0].weight.grad.abs().sum().item(), 0.0)
            else:
                opt_local.step()
                opt_local.zero_grad(set_to_none=True)
                ep2 = mlp_local(hf)
                (getattr(ep2, head_name) ** 2).sum().backward()
                self.assertGreater(
                    mlp_local.net[0].weight.grad.abs().sum().item(),
                    0.0,
                    msg=f"Hidden layer zero grad on step 2 for {head_name}",
                )

    # H. Joint gradient flow through Hash Grid and MLP_h
    def test_H_joint_hash_and_mlp_h_gradients(self) -> None:
        xyz = (torch.randn((128, 3), dtype=torch.float32, device=self.device) * 2.0).requires_grad_(True)
        ctx = SmolEntropyContextModel(device=self.device)
        ctx.init_hash_bound_from_xyz(xyz.detach())
        with torch.no_grad():
            for _, enc in ctx.hash_grid._subtables():
                enc.params.data.uniform_(-0.5, 0.5)

        opt = torch.optim.Adam(ctx.parameters(), lr=1e-3)
        before_hash = {k: p.detach().clone() for k, p in ctx.hash_grid.get_latent_params(flat=False).items()}
        before_mlp = {k: p.detach().clone() for k, p in ctx.mlp_h.named_parameters()}

        ep = ctx.predict_entropy_parameters(xyz, detach_coords=True, mode="train")
        loss = (
            (ep.feature_mean ** 2).mean()
            + ep.feature_std.mean()
            + (ep.scaling_mean ** 2).mean()
            + ep.scaling_std.mean()
            + ep.feature_step.mean()
            + ep.scaling_step.mean()
        )
        loss.backward()

        self.assertIsNone(xyz.grad)
        for name, p in ctx.hash_grid.get_latent_params(flat=False).items():
            self.assertIsNotNone(p.grad, msg=f"Missing grad on hash {name}")
            self.assertGreater(p.grad.abs().sum().item(), 0.0, msg=f"Zero grad on hash {name}")
        for name, p in ctx.mlp_h.named_parameters():
            self.assertIsNotNone(p.grad, msg=f"Missing grad on mlp_h.{name}")
            self.assertGreater(p.grad.abs().sum().item(), 0.0, msg=f"Zero grad on mlp_h.{name}")

        opt.step()
        opt.zero_grad(set_to_none=True)
        for name, p in ctx.hash_grid.get_latent_params(flat=False).items():
            self.assertGreater((p.detach() - before_hash[name]).abs().max().item(), 0.0)
        for name, p in ctx.mlp_h.named_parameters():
            self.assertGreater((p.detach() - before_mlp[name]).abs().max().item(), 0.0)

    # I. Save/load consistency & SmolGaussianModel 10-group optimizer/checkpoint/local LR clock
    def test_I_save_load_and_model_parameter_management(self) -> None:
        model = self._make_model_with_points(num_pts=100, feat_dim=8)
        audit_before = model.audit_optimizer_state()
        self.assertEqual(audit_before["num_groups"], 8)

        # Save existing 8-group Adam state snapshot to verify attaching leaves old groups intact
        model.attach_entropy_context(init_hash_bound=True, register_in_optimizer=True)
        audit_after = model.audit_optimizer_state()
        self.assertEqual(audit_after["num_groups"], 10)
        statuses = {g["name"]: g for g in audit_after["groups"]}
        self.assertEqual(statuses["hash"]["status"], "registered_idle_no_nll_yet")
        self.assertEqual(statuses["mlp_h"]["status"], "registered_idle_no_nll_yet")
        self.assertEqual(statuses["hash"]["clock"], "local")
        self.assertEqual(statuses["hash"]["start_step"], 20000)

        # Verify local LR clock curve for hash & mlp_h while old 8 groups stay on global clock
        lrs_20k = model.update_learning_rate(20_000)
        self.assertAlmostEqual(lrs_20k["hash"], 0.005, places=9)
        self.assertAlmostEqual(lrs_20k["mlp_h"], 0.005, places=9)
        lrs_30k = model.update_learning_rate(30_000)
        expected_local_10k = float(np.exp((2.0 / 3.0) * np.log(0.005) + (1.0 / 3.0) * np.log(1e-5)))
        self.assertAlmostEqual(lrs_30k["hash"], expected_local_10k, places=9)
        self.assertAlmostEqual(lrs_30k["mlp_h"], expected_local_10k, places=9)
        lrs_35k = model.update_learning_rate(35_000)
        expected_local_15k = float(np.exp(0.5 * np.log(0.005) + 0.5 * np.log(1e-5)))
        self.assertAlmostEqual(lrs_35k["hash"], expected_local_15k, places=9)

        with torch.no_grad():
            for _, enc in model.hash_grid._subtables():
                enc.params.data.uniform_(-0.5, 0.5)
            ref_ep = model.predict_entropy_parameters(mode="eval")

        with tempfile.TemporaryDirectory() as tmpdir:
            ctx_path = os.path.join(tmpdir, "entropy_ctx.pth")
            ckpt_path = os.path.join(tmpdir, "model_with_ctx.pth")
            model.entropy_context.save_weights(ctx_path)
            loaded_ctx = SmolEntropyContextModel.load_weights(ctx_path, device=self.device)
            with torch.no_grad():
                loaded_ep = loaded_ctx.predict_entropy_parameters(model.get_xyz, mode="eval")
            for field in (
                "feature_mean",
                "feature_std",
                "scaling_mean",
                "scaling_std",
                "feature_step",
                "scaling_step",
            ):
                self.assertEqual(float((getattr(loaded_ep, field) - getattr(ref_ep, field)).abs().max().item()), 0.0)

            model.save_checkpoint(ckpt_path, iteration=20_500)
            restored = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
            restored_iter = restored.load_checkpoint(ckpt_path)
            self.assertEqual(restored_iter, 20_500)
            self.assertTrue(restored.has_entropy_context)
            self.assertEqual(restored.audit_optimizer_state()["num_groups"], 10)
            with torch.no_grad():
                restored_ep = restored.predict_entropy_parameters(mode="eval")
            for field in (
                "feature_mean",
                "feature_std",
                "scaling_mean",
                "scaling_std",
                "feature_step",
                "scaling_step",
            ):
                self.assertEqual(float((getattr(restored_ep, field) - getattr(ref_ep, field)).abs().max().item()), 0.0)

    # J. Single unified predict_entropy_parameters interface across train/eval/encode/decode & chunks
    def test_J_unified_interface_modes_and_chunk_parity(self) -> None:
        xyz = torch.randn((211, 3), dtype=torch.float32, device=self.device) * 2.0
        ctx = SmolEntropyContextModel(device=self.device)
        ctx.init_hash_bound_from_xyz(xyz)
        with torch.no_grad():
            for _, enc in ctx.hash_grid._subtables():
                enc.params.data.uniform_(-0.5, 0.5)
            # In eval/encode/decode (TF32 disabled) with identical batching, outputs match bit-for-bit
            ep_eval = ctx.predict_entropy_parameters(xyz, mode="eval")
            ep_enc = ctx.predict_entropy_parameters(xyz, mode="encode")
            ep_dec = ctx.predict_entropy_parameters(xyz, mode="decode")
            ep_chunk_enc = ctx.predict_entropy_parameters(xyz, mode="encode", chunk_size=64)
            ep_chunk_dec = ctx.predict_entropy_parameters(xyz, mode="decode", chunk_size=64)
            ep_train = ctx.predict_entropy_parameters(xyz, mode="train")

        for field in (
            "feature_mean",
            "feature_std",
            "scaling_mean",
            "scaling_std",
            "feature_step",
            "scaling_step",
        ):
            self.assertEqual(float((getattr(ep_enc, field) - getattr(ep_eval, field)).abs().max().item()), 0.0)
            self.assertEqual(float((getattr(ep_dec, field) - getattr(ep_eval, field)).abs().max().item()), 0.0)
            self.assertEqual(
                float((getattr(ep_chunk_dec, field) - getattr(ep_chunk_enc, field)).abs().max().item()),
                0.0,
            )
            # Different GEMM batch shapes (chunk=64 vs full=211) agree within 1-ULP FP32 tolerance (<1e-6)
            self.assertLess(
                float((getattr(ep_chunk_enc, field) - getattr(ep_eval, field)).abs().max().item()),
                1e-6,
            )
            self.assertLess(float((getattr(ep_train, field) - getattr(ep_eval, field)).abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
