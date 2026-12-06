import math
import os
import sys
import unittest
from argparse import ArgumentParser

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_smol
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import l1_loss, ssim
from utils.smol_entropy_model import EntropyParameters
from utils.smol_quantization import (
    ProbabilityLowerBound,
    activate_quantized_scaling_controller,
    compute_gaussian_likelihood,
    compute_gaussian_nll_rate_loss,
    dequantization,
    hard_quantization,
    prepare_compression_batch,
    probability_lower_bound,
    symbol_generation,
    training_quantization,
)


def _make_camera(width: int = 96, height: int = 96, seed: int = 0) -> Camera:
    rng = np.random.default_rng(seed)
    gt_np = rng.uniform(0.1, 0.9, size=(3, height, width)).astype(np.float32)
    gt_image = torch.from_numpy(gt_np)
    fov_rad = math.radians(60.0)
    return Camera(
        colmap_id=0,
        R=np.eye(3, dtype=np.float32),
        T=np.array([0.0, 0.0, 4.0], dtype=np.float32),
        FoVx=fov_rad,
        FoVy=fov_rad,
        image=gt_image,
        gt_alpha_mask=None,
        image_name="synth_view_0",
        uid=0,
        data_device="cuda",
    )


def _make_pcd(num_pts: int = 96, seed: int = 17) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-1.2, -1.2, -0.5], [1.2, 1.2, 0.5], size=(num_pts, 3)).astype(np.float32)
    cols = rng.uniform(0.1, 0.9, size=(num_pts, 3)).astype(np.float32)
    norms = np.zeros_like(pts, dtype=np.float32)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


def _module_grad_norm(module: torch.nn.Module) -> float:
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().float().norm().item() ** 2)
    return math.sqrt(total)


def _has_any_grad(module: torch.nn.Module) -> bool:
    return any(p.grad is not None for p in module.parameters())


class TestSmolQuantizationAndNLL(unittest.TestCase):
    def test_a_hard_quantization_symbols_and_safety_guards(self) -> None:
        raw = torch.tensor(
            [
                [1.2, -1.2, 0.25, 0.75],
                [-0.25, -0.75, 0.0, 2.3],
            ],
            dtype=torch.float32,
        )
        step = torch.tensor([[0.5], [0.5]], dtype=torch.float32)
        hat, syms = hard_quantization(raw, step)

        expected_syms = torch.tensor(
            [
                [2, -2, 0, 2],
                [0, -2, 0, 5],
            ],
            dtype=torch.int32,
        )
        expected_hat = expected_syms.to(torch.float32) * 0.5
        self.assertEqual(syms.dtype, torch.int32)
        self.assertTrue(torch.equal(syms, expected_syms))
        self.assertTrue(torch.allclose(hat, expected_hat, atol=1e-7, rtol=0.0))

        # Roundtrip dequantization consistency
        recon = dequantization(syms, step)
        self.assertTrue(torch.equal(recon, hat))

        # Invalid step / overflow / dtype guards
        with self.assertRaises(ValueError):
            symbol_generation(raw, torch.tensor([[0.0], [0.5]], dtype=torch.float32))
        with self.assertRaises(ValueError):
            symbol_generation(raw, torch.tensor([[-0.5], [0.5]], dtype=torch.float32))
        with self.assertRaises(ValueError):
            symbol_generation(
                torch.tensor([[1e10]], dtype=torch.float32),
                torch.tensor([[1.0]], dtype=torch.float32),
            )
        with self.assertRaises(TypeError):
            dequantization(torch.tensor([[1.0]], dtype=torch.float32), torch.tensor([[0.5]]))

        if torch.cuda.is_available():
            hat_cu, syms_cu = hard_quantization(raw.cuda(), step.cuda())
            self.assertTrue(torch.equal(syms_cu.cpu(), expected_syms))
            self.assertTrue(torch.allclose(hat_cu.cpu(), expected_hat, atol=1e-7, rtol=0.0))

    def test_b_gaussian_likelihood_reference_and_pmf_normalization(self) -> None:
        # 1) Standard normal exact check at k=0, Mean=0, Std=1, step=1
        values = torch.zeros((1, 1), dtype=torch.float64)
        mean = torch.zeros((1, 1), dtype=torch.float64)
        std = torch.ones((1, 1), dtype=torch.float64)
        step = torch.ones((1, 1), dtype=torch.float64)

        p, p_raw = compute_gaussian_likelihood(values, mean, std, step, p_min=1e-6)
        expected_p = math.erf(0.5 / math.sqrt(2.0))
        expected_bits = -math.log2(expected_p)
        self.assertAlmostEqual(float(p.item()), expected_p, places=12)
        self.assertAlmostEqual(float(p_raw.item()), expected_p, places=12)
        self.assertAlmostEqual(float((-torch.log2(p)).item()), expected_bits, places=12)
        self.assertAlmostEqual(expected_p, 0.38292492254802624, places=10)
        self.assertAlmostEqual(expected_bits, 1.3848665342909898, places=10)

        # 2) Discrete grid PMF normalization: non-overlapping (+-0.5*Q) sums to 1.0, Eq.7 (+-Q) sums to ~2.0
        k = torch.arange(-40, 41, dtype=torch.float64).unsqueeze(0)  # [1, 81]
        mu = torch.full_like(k, 0.37)
        sigma = torch.full_like(k, 1.5)
        q = torch.ones((1, 1), dtype=torch.float64)

        _, p_nonoverlap = compute_gaussian_likelihood(
            k, mu, sigma, q, p_min=1e-12, interval_half_width_scale=0.5
        )
        _, p_eq7 = compute_gaussian_likelihood(
            k, mu, sigma, q, p_min=1e-12, interval_half_width_scale=1.0
        )
        self.assertAlmostEqual(float(p_nonoverlap.sum().item()), 1.0, places=6)
        self.assertAlmostEqual(float(p_eq7.sum().item()), 2.0, places=6)

        # 3) Left-tail precision at 10 std away + lower bound clamping
        tail_val = torch.tensor([[10.0], [-10.0]], dtype=torch.float64)
        tail_mean = torch.zeros((2, 1), dtype=torch.float64)
        tail_std = torch.ones((2, 1), dtype=torch.float64)
        tail_step = torch.ones((2, 1), dtype=torch.float64)
        p_tail, p_tail_raw = compute_gaussian_likelihood(
            tail_val, tail_mean, tail_std, tail_step, p_min=1e-6
        )
        self.assertTrue(torch.allclose(p_tail_raw[0], p_tail_raw[1], atol=1e-30, rtol=1e-12))
        self.assertGreater(float(p_tail_raw.min().item()), 0.0)
        self.assertTrue(torch.all(p_tail >= 1e-6))

    def test_c_nll_rate_loss_aggregation_and_eq7_isolation(self) -> None:
        n_pts, c_dim = 4, 8
        feat_vals = torch.full((n_pts, c_dim), 0.0, dtype=torch.float32, requires_grad=True)
        scal_vals = torch.full((n_pts, 3), 0.0, dtype=torch.float32, requires_grad=True)

        params = EntropyParameters(
            feature_mean=torch.zeros((n_pts, c_dim), dtype=torch.float32),
            feature_std=torch.ones((n_pts, c_dim), dtype=torch.float32),
            scaling_mean=torch.zeros((n_pts, 3), dtype=torch.float32),
            scaling_std=torch.ones((n_pts, 3), dtype=torch.float32),
            feature_quant_adjustment=torch.zeros((n_pts, 1), dtype=torch.float32),
            scaling_quant_adjustment=torch.zeros((n_pts, 1), dtype=torch.float32),
            feature_step=torch.ones((n_pts, 1), dtype=torch.float32),
            scaling_step=torch.ones((n_pts, 1), dtype=torch.float32),
            hash_feature=torch.zeros((n_pts, 96), dtype=torch.float32),
            raw_logits=torch.zeros((n_pts, 2 * c_dim + 8), dtype=torch.float32),
        )

        out_plain = compute_gaussian_nll_rate_loss(
            feat_vals, scal_vals, params, p_min=1e-6, include_eq7_diagnostic=False
        )
        out_diag = compute_gaussian_nll_rate_loss(
            feat_vals, scal_vals, params, p_min=1e-6, include_eq7_diagnostic=True
        )

        expected_bit_per_dim = -math.log2(math.erf(0.5 / math.sqrt(2.0)))
        self.assertEqual(out_plain["unit"], "bits/splat")
        self.assertAlmostEqual(float(out_plain["rate_f"].item()), c_dim * expected_bit_per_dim, places=5)
        self.assertAlmostEqual(float(out_plain["rate_s"].item()), 3.0 * expected_bit_per_dim, places=5)
        self.assertAlmostEqual(
            float(out_plain["rate_loss"].item()),
            float((out_plain["rate_f"] + out_plain["rate_s"]).item()),
            places=6,
        )
        self.assertIsNone(out_plain["eq7_diagnostic"])
        self.assertIsNotNone(out_diag["eq7_diagnostic"])
        self.assertAlmostEqual(
            float(out_plain["rate_loss"].item()),
            float(out_diag["rate_loss"].item()),
            places=6,
        )
        self.assertLess(
            out_diag["eq7_diagnostic"]["rate_total_bits_per_splat"],
            float(out_diag["rate_loss"].item()),
        )

    def test_d_finite_difference_gradients_likelihood_and_noise(self) -> None:
        # 1) ProbabilityLowerBound gradient mask semantics
        x = torch.tensor([1e-8, 1e-8, 1e-3], dtype=torch.float64, requires_grad=True)
        y = probability_lower_bound(x, p_min=1e-6)
        grad_out = torch.tensor([-5.0, 5.0, 2.0], dtype=torch.float64)
        y.backward(grad_out)
        # x[0] < p_min and grad < 0 -> passes (-5.0)
        # x[1] < p_min and grad > 0 -> blocked (0.0)
        # x[2] >= p_min -> passes (2.0)
        self.assertTrue(
            torch.allclose(x.grad, torch.tensor([-5.0, 0.0, 2.0], dtype=torch.float64))
        )

        # 2) Central finite-diff check on NLL w.r.t. values, mean, std, step
        vals = torch.tensor([[0.42, -0.31]], dtype=torch.float64, requires_grad=True)
        mean = torch.tensor([[0.10, -0.05]], dtype=torch.float64, requires_grad=True)
        std = torch.tensor([[0.75, 1.25]], dtype=torch.float64, requires_grad=True)
        step = torch.tensor([[0.45]], dtype=torch.float64, requires_grad=True)

        p, _ = compute_gaussian_likelihood(vals, mean, std, step, p_min=1e-9)
        loss = (-torch.log2(p)).sum()
        loss.backward()

        eps = 1e-6
        for name, tensor in (("vals", vals), ("mean", mean), ("std", std), ("step", step)):
            grad_auto = tensor.grad.clone()
            with torch.no_grad():
                for idx in range(tensor.numel()):
                    orig = float(tensor.view(-1)[idx].item())
                    tensor.view(-1)[idx] = orig + eps
                    p_plus, _ = compute_gaussian_likelihood(vals, mean, std, step, p_min=1e-9)
                    l_plus = float((-torch.log2(p_plus)).sum().item())

                    tensor.view(-1)[idx] = orig - eps
                    p_minus, _ = compute_gaussian_likelihood(vals, mean, std, step, p_min=1e-9)
                    l_minus = float((-torch.log2(p_minus)).sum().item())

                    tensor.view(-1)[idx] = orig
                    fd = (l_plus - l_minus) / (2.0 * eps)
                    self.assertAlmostEqual(float(grad_auto.view(-1)[idx].item()), fd, places=6, msg=name)

        # 3) Additive uniform noise training_quantization gradient check
        raw = torch.tensor([[1.1, -0.7, 0.3], [0.2, 0.8, -1.4]], dtype=torch.float64, requires_grad=True)
        q_step = torch.tensor([[0.4], [0.6]], dtype=torch.float64, requires_grad=True)
        gen = torch.Generator().manual_seed(12345)
        expected_noise = torch.rand(raw.shape, dtype=raw.dtype, generator=gen) - 0.5

        gen2 = torch.Generator().manual_seed(12345)
        z = training_quantization(raw, q_step, generator=gen2)
        weights = torch.tensor([[1.5, -2.0, 0.7], [0.9, 1.1, -0.5]], dtype=torch.float64)
        (z * weights).sum().backward()

        self.assertTrue(torch.allclose(raw.grad, weights, atol=1e-12, rtol=0.0))
        expected_q_grad = (weights * expected_noise).sum(dim=1, keepdim=True)
        self.assertTrue(torch.allclose(q_step.grad, expected_q_grad, atol=1e-12, rtol=0.0))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for full SmolGaussianModel gradient test")
    def test_e_dual_loss_7_target_gradient_matrix(self) -> None:
        torch.manual_seed(7)
        device = "cuda"
        model = SmolGaussianModel(feat_dim=8, device=device, pos_encoding_mode="octree_code")
        model.create_from_pcd(_make_pcd(num_pts=96), spatial_lr_scale=1.0)

        opt_parser = ArgumentParser()
        opt_args = OptimizationParams(opt_parser).extract(opt_parser.parse_args([]))
        pipe = PipelineParams(ArgumentParser()).extract(ArgumentParser().parse_args([]))
        model.training_setup(opt_args)
        model.attach_entropy_context(register_in_optimizer=True)

        cam = _make_camera()
        bg = torch.zeros(3, dtype=torch.float32, device=device)
        raw_feat_before = model._feature.detach().clone()
        raw_scal_before = model._scaling_controller.detach().clone()

        # Pass 1: Rate loss alone (even with zero-init Q head, mean/std drive full Hash+MLP_h)
        model.optimizer.zero_grad(set_to_none=True)
        batch_nll = prepare_compression_batch(model, mode="train", detach_coords=True)
        batch_nll.rate_loss.backward()

        self.assertIsNone(model._xyz.grad)
        self.assertIsNotNone(model._feature.grad)
        self.assertGreater(float(model._feature.grad.norm().item()), 0.0)
        self.assertIsNotNone(model._scaling_controller.grad)
        self.assertGreater(float(model._scaling_controller.grad.norm().item()), 0.0)
        self.assertFalse(_has_any_grad(model.attribute_decoder))
        self.assertGreater(_module_grad_norm(model.entropy_context.hash_grid), 0.0)
        self.assertGreater(_module_grad_norm(model.entropy_context.mlp_h), 0.0)
        for name, param in model.entropy_context.mlp_h.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"Missing NLL grad on MLP_h.{name}")
            self.assertGreater(float(param.grad.abs().max().item()), 0.0, msg=f"Zero NLL grad on MLP_h.{name}")

        # Apply one optimizer step so MLP_h Q-adjustment rows become non-zero (mirrors Stage 4 step >= 2)
        model.update_learning_rate(20_001)
        model.optimizer.step()

        # Pass 2: Reconstruction loss alone with quantized proxies
        model.optimizer.zero_grad(set_to_none=True)
        batch_rec = prepare_compression_batch(model, mode="train", detach_coords=True)
        out = render_smol(
            viewpoint_camera=cam,
            pc=model,
            pipe=pipe,
            bg_color=bg,
            use_prefilter=True,
            override_feature=batch_rec.quantized_feature,
            override_scaling_controller=batch_rec.effective_scaling_controller,
        )
        gt = cam.original_image.to(device=device)
        recon_loss = 0.8 * l1_loss(out["render"], gt) + 0.2 * (1.0 - ssim(out["render"], gt))
        recon_loss.backward()

        self.assertIsNotNone(model._xyz.grad)
        self.assertGreater(float(model._xyz.grad.norm().item()), 0.0)
        self.assertIsNotNone(model._feature.grad)
        self.assertGreater(float(model._feature.grad.norm().item()), 0.0)
        self.assertIsNotNone(model._scaling_controller.grad)
        self.assertGreater(float(model._scaling_controller.grad.norm().item()), 0.0)
        self.assertGreater(_module_grad_norm(model.attribute_decoder), 0.0)
        self.assertGreater(_module_grad_norm(model.entropy_context.hash_grid), 0.0)
        self.assertGreater(_module_grad_norm(model.entropy_context.mlp_h), 0.0)

        # Ensure prepare_compression_batch never mutated raw nn.Parameters before explicit step
        model.optimizer.zero_grad(set_to_none=True)
        feat_snap = model._feature.detach().clone()
        scal_snap = model._scaling_controller.detach().clone()
        _ = prepare_compression_batch(model, mode="train", detach_coords=True)
        self.assertTrue(torch.equal(model._feature.detach(), feat_snap))
        self.assertTrue(torch.equal(model._scaling_controller.detach(), scal_snap))
        # And confirm Step 1 actually updated raw parameters
        self.assertFalse(torch.equal(feat_snap, raw_feat_before))
        self.assertFalse(torch.equal(scal_snap, raw_scal_before))

        # Pass 3: Chunked vs unchunked parity (< 1e-5)
        with torch.no_grad():
            full_eval = prepare_compression_batch(model, mode="eval_hard", chunk_size=None)
            chunk_eval = prepare_compression_batch(model, mode="eval_hard", chunk_size=32)
            self.assertLess(
                float((full_eval.rate_loss - chunk_eval.rate_loss).abs().item()),
                1e-5,
            )
            self.assertTrue(torch.equal(full_eval.feature_symbols, chunk_eval.feature_symbols))
            self.assertTrue(torch.equal(full_eval.scaling_symbols, chunk_eval.scaling_symbols))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for renderer integration test")
    def test_f_eval_hard_encode_decode_and_single_exp(self) -> None:
        torch.manual_seed(13)
        device = "cuda"
        model = SmolGaussianModel(feat_dim=8, device=device, pos_encoding_mode="octree_code")
        model.create_from_pcd(_make_pcd(num_pts=64), spatial_lr_scale=1.0)
        model.attach_entropy_context(register_in_optimizer=False)
        cam = _make_camera()
        pipe = PipelineParams(ArgumentParser()).extract(ArgumentParser().parse_args([]))
        bg = torch.zeros(3, dtype=torch.float32, device=device)

        with torch.no_grad():
            train_b = prepare_compression_batch(model, mode="train")
            eval_a = prepare_compression_batch(model, mode="eval_hard")
            eval_b = prepare_compression_batch(model, mode="eval_hard")
            enc_b = prepare_compression_batch(model, mode="encode")
            dec_b = prepare_compression_batch(
                model,
                mode="decode",
                feature_symbols=enc_b.feature_symbols,
                scaling_symbols=enc_b.scaling_symbols,
            )

            # Train noise differs from deterministic eval hard rounding
            self.assertFalse(torch.allclose(train_b.quantized_feature, eval_a.quantized_feature))
            self.assertTrue(torch.equal(eval_a.quantized_feature, eval_b.quantized_feature))
            self.assertTrue(torch.equal(eval_a.feature_symbols, enc_b.feature_symbols))
            self.assertTrue(torch.equal(enc_b.quantized_feature, dec_b.quantized_feature))
            self.assertTrue(torch.equal(enc_b.quantized_log_scaling, dec_b.quantized_log_scaling))
            self.assertTrue(
                torch.equal(enc_b.effective_scaling_controller, dec_b.effective_scaling_controller)
            )
            self.assertAlmostEqual(
                float(enc_b.rate_loss.item()), float(dec_b.rate_loss.item()), places=6
            )

            # Single exp() check: effective_scaling_controller == exp(quantized_log_scaling)
            # and decoded Gaussian scaling <= effective_scaling_controller (s* = s_ctrl * sigmoid(...))
            self.assertTrue(
                torch.allclose(
                    dec_b.effective_scaling_controller,
                    torch.exp(dec_b.quantized_log_scaling),
                    atol=1e-7,
                    rtol=1e-6,
                )
            )

            render_enc = render_smol(
                viewpoint_camera=cam,
                pc=model,
                pipe=pipe,
                bg_color=bg,
                override_feature=enc_b.quantized_feature,
                override_scaling_controller=enc_b.effective_scaling_controller,
            )
            render_dec = render_smol(
                viewpoint_camera=cam,
                pc=model,
                pipe=pipe,
                bg_color=bg,
                override_feature=dec_b.quantized_feature,
                override_scaling_controller=dec_b.effective_scaling_controller,
            )
            self.assertTrue(torch.equal(render_enc["render"], render_dec["render"]))

            # Strict scaling <= s_ctrl invariant proves exp() was NOT applied twice
            vis_idx = render_dec["rendered_to_abstract_idx"]
            s_ctrl_vis = dec_b.effective_scaling_controller[vis_idx]
            self.assertTrue(bool((render_dec["scales"] <= s_ctrl_vis + 1e-6).all().item()))

            # Negative/non-positive activated scaling overflow guard
            bad_log = torch.full((4, 3), 200.0, dtype=torch.float32, device=device)
            with self.assertRaises(ValueError):
                activate_quantized_scaling_controller(bad_log, check_finite=True)

            # Missing symbols in decode mode must raise ValueError
            with self.assertRaises(ValueError):
                prepare_compression_batch(model, mode="decode")


if __name__ == "__main__":
    unittest.main()
