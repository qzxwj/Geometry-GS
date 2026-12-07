import copy
import os
import sys
import tempfile
import unittest

import torch
from torch import nn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scene.smol_attribute_decoder import (
    SmolAttributeDecoder,
    build_augmented_feature,
    build_mlp,
    compute_viewing_information,
    normalize_quaternions_safe,
)


def _set_zero_bias_positive_first_row_mlp(
    mlp: nn.Sequential,
    out_val: torch.Tensor,
) -> None:
    """Configure an MLP with deterministic constant output for any input."""
    with torch.no_grad():
        for module in mlp:
            if isinstance(module, nn.Linear):
                module.weight.zero_()
                module.bias.zero_()
        last_linear = [m for m in mlp if isinstance(m, nn.Linear)][-1]
        last_linear.bias.copy_(out_val)


class TestSmolAttributeDecoder(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.devices = ["cpu"]
        if torch.cuda.is_available():
            self.devices.append("cuda")

    # ------------------------------------------------------------------
    # A. 网络结构测试
    # ------------------------------------------------------------------
    def test_a_network_architecture_layers_dims_activations_and_params(self) -> None:
        decoder = SmolAttributeDecoder()
        cfg = decoder.get_config()

        self.assertEqual(cfg["feature_dim"], 8)
        self.assertEqual(cfg["octree_depth"], 16)
        self.assertEqual(cfg["octree_code_dim"], 48)
        self.assertEqual(cfg["octree_embedding_dim"], 8)
        self.assertEqual(cfg["view_direction_dim"], 3)
        self.assertEqual(cfg["view_distance_dim"], 1)
        self.assertEqual(cfg["augmented_feature_dim"], 20)
        self.assertEqual(cfg["attribute_hidden_dim"], 128)
        self.assertEqual(cfg["octree_hidden_dim"], 64)
        self.assertEqual(cfg["mlp_num_layers"], 3)

        expected_specs = {
            "mlp_opacity": ([(20, 128), (128, 128), (128, 1)], nn.Tanh, 19329),
            "mlp_color": ([(20, 128), (128, 128), (128, 3)], nn.Sigmoid, 19587),
            "mlp_rotation": ([(20, 128), (128, 128), (128, 4)], None, 19716),
            "mlp_scaling": ([(20, 128), (128, 128), (128, 3)], None, 19587),
            "mlp_oct": ([(48, 64), (64, 64), (64, 8)], None, 7816),
        }

        for name, (dims, out_act_cls, expected_count) in expected_specs.items():
            mlp = getattr(decoder, name)
            linears = [m for m in mlp if isinstance(m, nn.Linear)]
            relus = [m for m in mlp if isinstance(m, nn.ReLU)]
            self.assertEqual(len(linears), 3, f"{name} linear layer count mismatch")
            self.assertEqual(len(relus), 2, f"{name} ReLU count mismatch")
            for layer, (in_d, out_d) in zip(linears, dims):
                self.assertEqual(layer.in_features, in_d)
                self.assertEqual(layer.out_features, out_d)

            if out_act_cls is None:
                self.assertIsInstance(mlp[-1], nn.Linear, f"{name} should have no output activation")
            else:
                self.assertIsInstance(mlp[-1], out_act_cls, f"{name} output activation mismatch")

            for sub in mlp.modules():
                self.assertNotIsInstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d, nn.Dropout))

            actual_count = sum(p.numel() for p in mlp.parameters())
            self.assertEqual(actual_count, expected_count)

        counts = decoder.count_parameters()
        self.assertEqual(counts["total"], 86035)
        self.assertEqual(sum(p.numel() for p in decoder.parameters()), 86035)

        # Ensure parameter tensors are strictly independent across MLPs
        param_ptrs = [p.data_ptr() for p in decoder.parameters()]
        self.assertEqual(len(set(param_ptrs)), len(param_ptrs))

        # Ensure dynamic derivation for custom feature_dim and octree_depth
        custom = SmolAttributeDecoder(feature_dim=16, octree_depth=12, octree_embedding_dim=10)
        self.assertEqual(custom.octree_code_dim, 36)
        self.assertEqual(custom.augmented_feature_dim, 16 + 3 + 1 + 10)
        self.assertEqual(custom.mlp_opacity[0].in_features, 30)
        self.assertEqual(custom.mlp_oct[0].in_features, 36)
        self.assertEqual(custom.mlp_oct[-1].out_features, 10)

        # Support train()/eval(), CPU/CUDA, state_dict, and no parameter creation during forward
        for dev in self.devices:
            dec_dev = SmolAttributeDecoder().to(dev)
            dec_dev.eval()
            self.assertFalse(dec_dev.training)
            dec_dev.train()
            self.assertTrue(dec_dev.training)
            before_ids = [id(p) for p in dec_dev.parameters()]
            xyz = torch.randn(5, 3, device=dev)
            feat = torch.randn(5, 8, device=dev)
            s_ctrl = torch.rand(5, 3, device=dev) + 0.1
            cam = torch.tensor([0.0, 0.0, 3.0], device=dev)
            _ = dec_dev(xyz, feat, s_ctrl, cam)
            after_ids = [id(p) for p in dec_dev.parameters()]
            self.assertEqual(before_ids, after_ids)

    # ------------------------------------------------------------------
    # B. Shape 测试 (M = 0, 1, multi)
    # ------------------------------------------------------------------
    def test_b_tensor_shapes_zero_one_and_multi(self) -> None:
        for dev in self.devices:
            decoder = SmolAttributeDecoder().to(dev)
            cam = torch.tensor([1.0, -2.0, 4.0], dtype=torch.float32, device=dev)

            for m in (0, 1, 37):
                xyz = torch.randn(m, 3, device=dev)
                feat = torch.randn(m, 8, device=dev)
                s_ctrl = torch.rand(m, 3, device=dev) + 0.1
                oct_code = torch.randint(0, 2, (m, 48), device=dev).float()

                out_zero = decoder(
                    xyz,
                    feat,
                    s_ctrl,
                    cam,
                    pos_encoding_mode="zero_placeholder",
                    return_debug=True,
                )
                out_oct = decoder(
                    xyz,
                    feat,
                    s_ctrl,
                    cam,
                    pos_encoding_mode="octree_code",
                    octree_code=oct_code,
                    validate_binary_code=True,
                    return_debug=True,
                )

                for out in (out_zero, out_oct):
                    self.assertEqual(tuple(out["color"].shape), (m, 3))
                    self.assertEqual(tuple(out["opacity"].shape), (m, 1))
                    self.assertEqual(tuple(out["rotation"].shape), (m, 4))
                    self.assertEqual(tuple(out["scaling"].shape), (m, 3))
                    for k in ("color", "opacity", "rotation", "scaling"):
                        self.assertEqual(out[k].device.type, torch.device(dev).type)
                        self.assertEqual(out[k].dtype, torch.float32)

                    dbg = out["debug"]
                    self.assertEqual(tuple(dbg["view_direction"].shape), (m, 3))
                    self.assertEqual(tuple(dbg["view_distance"].shape), (m, 1))
                    self.assertEqual(tuple(dbg["octree_embedding"].shape), (m, 8))
                    self.assertEqual(tuple(dbg["augmented_feature"].shape), (m, 20))
                    # Debug tensors must not hold autograd graphs
                    for d_key in (
                        "view_direction",
                        "view_distance",
                        "octree_embedding",
                        "augmented_feature",
                        "raw_opacity",
                        "raw_rotation",
                        "raw_scaling",
                    ):
                        self.assertFalse(dbg[d_key].requires_grad)

                self.assertFalse(out_zero["debug"]["used_mlp_oct"])
                self.assertTrue(out_oct["debug"]["used_mlp_oct"])
                self.assertEqual(float(out_zero["debug"]["octree_embedding"].abs().sum().item()), 0.0)

    # ------------------------------------------------------------------
    # C. 数学测试
    # ------------------------------------------------------------------
    def test_c_mathematical_formulas_and_no_double_activations(self) -> None:
        decoder = SmolAttributeDecoder()

        # 1. Handcrafted camera & xyz for Viewing Direction = Camera - Gaussian
        cam = torch.tensor([4.0, 0.0, 0.0], dtype=torch.float32)
        xyz = torch.tensor(
            [
                [1.0, 0.0, 0.0],  # delta = (3, 0, 0), dist = 3, dir = (1, 0, 0)
                [4.0, 3.0, 4.0],  # delta = (0, -3, -4), dist = 5, dir = (0, -0.6, -0.8)
            ],
            dtype=torch.float32,
        )
        v_dir, v_dist = compute_viewing_information(xyz, cam)
        self.assertTrue(
            torch.allclose(
                v_dir,
                torch.tensor([[1.0, 0.0, 0.0], [0.0, -0.6, -0.8]]),
                atol=1e-6,
            )
        )
        self.assertTrue(torch.allclose(v_dist, torch.tensor([[3.0], [5.0]]), atol=1e-6))
        self.assertTrue(
            torch.allclose(torch.linalg.norm(v_dir, dim=-1), torch.ones(2), atol=1e-6)
        )

        # 2. Verify augmented feature exact Eq. (2) concatenation order
        feat = torch.arange(16, dtype=torch.float32).reshape(2, 8)
        oct_emb = torch.arange(16, dtype=torch.float32).reshape(2, 8) + 100.0
        f_aug = build_augmented_feature(feat, v_dir, v_dist, oct_emb)
        self.assertEqual(tuple(f_aug.shape), (2, 20))
        self.assertTrue(torch.equal(f_aug[:, :8], feat))
        self.assertTrue(torch.equal(f_aug[:, 8:11], v_dir))
        self.assertTrue(torch.equal(f_aug[:, 11:12], v_dist))
        self.assertTrue(torch.equal(f_aug[:, 12:20], oct_emb))

        # 3. Verify Opacity = abs(tanh(logit)), including negative logits (no HAC++ culling)
        decoder_fixed = copy.deepcopy(decoder)
        with torch.no_grad():
            for name in decoder_fixed.MLP_NAMES:
                for layer in getattr(decoder_fixed, name):
                    if isinstance(layer, nn.Linear):
                        layer.weight.zero_()
                        layer.bias.zero_()
            # Make mlp_opacity depend linearly on feat[:, 0] with positive/negative values
            decoder_fixed.mlp_opacity[0].weight[0, 0] = 1.0
            decoder_fixed.mlp_opacity[2].weight[0, 0] = 1.0
            decoder_fixed.mlp_opacity[4].weight[0, 0] = 1.0
            # Note: ReLU passes positive x, so test negative final bias via second row:
            # Instead, drive last layer bias directly in separate check
        _set_zero_bias_positive_first_row_mlp(decoder_fixed.mlp_opacity, torch.tensor([-0.75]))
        _set_zero_bias_positive_first_row_mlp(
            decoder_fixed.mlp_color, torch.tensor([-2.0, 0.0, 2.0])
        )
        _set_zero_bias_positive_first_row_mlp(
            decoder_fixed.mlp_rotation, torch.tensor([0.0, 3.0, 4.0, 0.0])
        )
        _set_zero_bias_positive_first_row_mlp(
            decoder_fixed.mlp_scaling, torch.tensor([-1.5, 0.0, 1.5])
        )

        s_ctrl = torch.tensor([[2.0, 0.5, 4.0], [1.0, 3.0, 0.25]], dtype=torch.float32)
        out = decoder_fixed(xyz, feat, s_ctrl, cam, return_debug=True)

        expected_opacity = torch.abs(torch.tanh(torch.tensor([[-0.75], [-0.75]])))
        self.assertTrue(torch.allclose(out["opacity"], expected_opacity, atol=1e-6))
        self.assertTrue(torch.allclose(out["debug"]["raw_opacity"], torch.tanh(torch.tensor([[-0.75], [-0.75]])), atol=1e-6))

        expected_color = torch.sigmoid(torch.tensor([[-2.0, 0.0, 2.0], [-2.0, 0.0, 2.0]]))
        self.assertTrue(torch.allclose(out["color"], expected_color, atol=1e-6))
        self.assertTrue(torch.all((out["color"] > 0.0) & (out["color"] < 1.0)).item())

        expected_rot = torch.tensor([[0.0, 0.6, 0.8, 0.0], [0.0, 0.6, 0.8, 0.0]])
        self.assertTrue(torch.allclose(out["rotation"], expected_rot, atol=1e-6))

        expected_scaling = s_ctrl * torch.sigmoid(torch.tensor([[-1.5, 0.0, 1.5], [-1.5, 0.0, 1.5]]))
        self.assertTrue(torch.allclose(out["scaling"], expected_scaling, atol=1e-6))
        self.assertTrue(torch.all((out["scaling"] > 0.0) & (out["scaling"] < s_ctrl)).item())

        # Log-space scaling_controller equivalence
        out_log = decoder_fixed(
            xyz, feat, torch.log(s_ctrl), cam, scaling_controller_is_log=True
        )
        self.assertTrue(torch.allclose(out_log["scaling"], out["scaling"], atol=1e-6))

        # 4. Verify zero_placeholder bypasses mlp_oct even when mlp_oct has non-zero biases
        with torch.no_grad():
            decoder_fixed.mlp_oct[-1].bias.fill_(3.25)
        zero_code = torch.zeros(2, 48, dtype=torch.float32)
        self.assertFalse(torch.allclose(decoder_fixed.encode_octree_code(zero_code), torch.zeros(2, 8)))
        out_bypass = decoder_fixed(xyz, feat, s_ctrl, cam, pos_encoding_mode="zero_placeholder", return_debug=True)
        self.assertEqual(float(out_bypass["debug"]["octree_embedding"].abs().sum().item()), 0.0)

    # ------------------------------------------------------------------
    # D. 梯度测试
    # ------------------------------------------------------------------
    def test_d_gradients_zero_placeholder_and_octree_code(self) -> None:
        for dev in self.devices:
            # 1. zero_placeholder mode: inputs & 4 attribute MLPs get grads; mlp_oct gets None
            decoder_zp = SmolAttributeDecoder().to(dev)
            xyz = torch.randn(16, 3, device=dev, requires_grad=True)
            feat = torch.randn(16, 8, device=dev, requires_grad=True)
            s_ctrl = (torch.rand(16, 3, device=dev) + 0.2).requires_grad_(True)
            cam = torch.tensor([0.0, 0.0, 5.0], device=dev)

            out_zp = decoder_zp(xyz, feat, s_ctrl, cam, pos_encoding_mode="zero_placeholder")
            loss_zp = (
                out_zp["color"].pow(2).sum()
                + out_zp["opacity"].pow(2).sum()
                + out_zp["rotation"].pow(2).sum()
                + out_zp["scaling"].pow(2).sum()
            )
            loss_zp.backward()

            for name, tensor in (("xyz", xyz), ("abstract_feature", feat), ("scaling_controller", s_ctrl)):
                self.assertIsNotNone(tensor.grad, f"{name}.grad is None")
                self.assertTrue(torch.isfinite(tensor.grad).all().item())
                self.assertGreater(tensor.grad.norm().item(), 0.0)

            for mlp_name in ("mlp_opacity", "mlp_color", "mlp_rotation", "mlp_scaling"):
                for idx, p in enumerate(getattr(decoder_zp, mlp_name).parameters()):
                    self.assertIsNotNone(p.grad, f"{mlp_name}.param[{idx}].grad is None")
                    self.assertTrue(torch.isfinite(p.grad).all().item())
                    self.assertGreater(p.grad.norm().item(), 0.0)

            for idx, p in enumerate(decoder_zp.mlp_oct.parameters()):
                self.assertIsNone(
                    p.grad,
                    f"mlp_oct.param[{idx}] must have None grad in zero_placeholder mode",
                )

            # 2. octree_code mode with artificial binary inputs: mlp_oct also receives grads
            decoder_oct = SmolAttributeDecoder().to(dev)
            xyz2 = torch.randn(16, 3, device=dev, requires_grad=True)
            feat2 = torch.randn(16, 8, device=dev, requires_grad=True)
            s_ctrl2 = (torch.rand(16, 3, device=dev) + 0.2).requires_grad_(True)
            oct_code = torch.randint(0, 2, (16, 48), device=dev).float()

            out_oct = decoder_oct(
                xyz2,
                feat2,
                s_ctrl2,
                cam,
                pos_encoding_mode="octree_code",
                octree_code=oct_code,
                validate_binary_code=True,
            )
            loss_oct = (
                out_oct["color"].pow(2).sum()
                + out_oct["opacity"].pow(2).sum()
                + out_oct["rotation"].pow(2).sum()
                + out_oct["scaling"].pow(2).sum()
            )
            loss_oct.backward()

            for mlp_name in decoder_oct.MLP_NAMES:
                for idx, p in enumerate(getattr(decoder_oct, mlp_name).parameters()):
                    self.assertIsNotNone(p.grad, f"{mlp_name}.param[{idx}].grad is None")
                    self.assertTrue(torch.isfinite(p.grad).all().item())
                    self.assertGreater(p.grad.norm().item(), 0.0, f"{mlp_name}.param[{idx}] zero grad")

            # 3. Verify negative raw_opacity branch produces non-zero gradient via abs(tanh)
            decoder_neg = SmolAttributeDecoder().to(dev)
            with torch.no_grad():
                decoder_neg.mlp_opacity[-2].bias.fill_(-0.5)
            feat_neg = torch.randn(8, 8, device=dev, requires_grad=True)
            xyz_neg = torch.randn(8, 3, device=dev)
            s_neg = torch.ones(8, 3, device=dev)
            out_neg = decoder_neg(xyz_neg, feat_neg, s_neg, cam, return_debug=True)
            self.assertTrue(torch.all(out_neg["debug"]["raw_opacity"] < 0.0).item())
            self.assertTrue(torch.all(out_neg["opacity"] > 0.0).item())
            out_neg["opacity"].sum().backward()
            self.assertIsNotNone(feat_neg.grad)
            self.assertGreater(feat_neg.grad.norm().item(), 0.0)
            self.assertGreater(decoder_neg.mlp_opacity[-2].bias.grad.abs().item(), 0.0)

    # ------------------------------------------------------------------
    # E. 边界测试
    # ------------------------------------------------------------------
    def test_e_boundary_and_error_cases(self) -> None:
        decoder = SmolAttributeDecoder()
        cam = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)

        # 1. Coincident camera & Gaussian center (zero distance), tiny distance, large distance
        xyz_edge = torch.tensor(
            [
                [1.0, 2.0, 3.0],         # exact zero distance
                [1.0 + 1e-9, 2.0, 3.0],  # tiny distance
                [1.0 + 1e-6, 2.0, 3.0],  # eps-scale distance
                [1.0 + 1e5, 2.0, 3.0],   # huge distance
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        feat = torch.randn(4, 8, requires_grad=True)
        s_ctrl = torch.ones(4, 3, requires_grad=True)

        out_edge = decoder(xyz_edge, feat, s_ctrl, cam, return_debug=True)
        for k in ("color", "opacity", "rotation", "scaling"):
            self.assertTrue(torch.isfinite(out_edge[k]).all().item(), f"{k} not finite on boundary")
        self.assertTrue(torch.all(out_edge["debug"]["view_distance"] > 0.0).item())
        (
            out_edge["color"].sum()
            + out_edge["opacity"].sum()
            + out_edge["rotation"].sum()
            + out_edge["scaling"].sum()
        ).backward()
        self.assertTrue(torch.isfinite(xyz_edge.grad).all().item())
        self.assertTrue(torch.isfinite(feat.grad).all().item())

        # 2. Extreme MLP outputs and degenerate zero quaternion fallback
        extreme_dec = SmolAttributeDecoder()
        _set_zero_bias_positive_first_row_mlp(extreme_dec.mlp_opacity, torch.tensor([50.0]))
        _set_zero_bias_positive_first_row_mlp(extreme_dec.mlp_color, torch.tensor([-50.0, 50.0, 0.0]))
        _set_zero_bias_positive_first_row_mlp(extreme_dec.mlp_scaling, torch.tensor([-100.0, 100.0, 0.0]))
        _set_zero_bias_positive_first_row_mlp(extreme_dec.mlp_rotation, torch.tensor([0.0, 0.0, 0.0, 0.0]))

        xyz_small = torch.randn(3, 3, requires_grad=True)
        feat_small = torch.randn(3, 8, requires_grad=True)
        s_small = torch.ones(3, 3)
        out_ext = extreme_dec(xyz_small, feat_small, s_small, cam)
        for k in ("color", "opacity", "rotation", "scaling"):
            self.assertTrue(torch.isfinite(out_ext[k]).all().item())
        self.assertGreaterEqual(float(out_ext["scaling"].min().item()), 1e-6 - 1e-9)
        self.assertLessEqual(float(out_ext["scaling"].max().item()), 1.0 + 1e-6)
        aspect_ratios = out_ext["scaling"].max(dim=-1).values / out_ext["scaling"].min(dim=-1).values
        self.assertLessEqual(float(aspect_ratios.max().item()), 500.0 + 1e-3)

        s_tiny = torch.full((3, 3), 1e-8)
        out_tiny = extreme_dec(xyz_small, feat_small, s_tiny, cam)
        self.assertLessEqual(float(out_tiny["scaling"].max().item()), 1e-8 + 1e-12)
        self.assertGreaterEqual(float(out_tiny["scaling"].min().item()), 1e-8 - 1e-12)
        self.assertTrue(
            torch.allclose(out_ext["rotation"], torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(3, 4))
        )
        out_ext["rotation"].sum().backward()
        self.assertTrue(torch.isfinite(xyz_small.grad).all().item())
        self.assertTrue(torch.isfinite(feat_small.grad).all().item())

        # Also test normalize_quaternions_safe directly with mixed zero and valid rows
        mixed_q = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 4.0]], requires_grad=True)
        norm_q = normalize_quaternions_safe(mixed_q)
        self.assertTrue(torch.allclose(norm_q[0], torch.tensor([1.0, 0.0, 0.0, 0.0])))
        self.assertTrue(torch.allclose(norm_q[1], torch.tensor([0.0, 0.6, 0.0, 0.8])))
        norm_q.sum().backward()
        self.assertTrue(torch.isfinite(mixed_q.grad).all().item())

        # 3. Invalid tensor shapes & illegal arguments
        with self.assertRaises(ValueError):
            decoder(torch.randn(3, 2), feat_small, s_small, cam)  # bad xyz dim
        with self.assertRaises(ValueError):
            decoder(xyz_small, torch.randn(3, 7), s_small, cam)  # bad feature dim
        with self.assertRaises(ValueError):
            decoder(xyz_small, torch.randn(4, 8), s_small, cam)  # batch mismatch
        with self.assertRaises(ValueError):
            decoder(xyz_small, feat_small, -torch.ones(3, 3), cam)  # non-positive controller
        with self.assertRaises(ValueError):
            decoder(xyz_small, feat_small, s_small, cam, pos_encoding_mode="invalid")
        with self.assertRaises(ValueError):
            decoder(xyz_small, feat_small, s_small, cam, pos_encoding_mode="octree_code", octree_code=None)
        with self.assertRaises(ValueError):
            decoder(
                xyz_small,
                feat_small,
                s_small,
                cam,
                pos_encoding_mode="zero_placeholder",
                octree_code=torch.zeros(3, 48),
            )
        with self.assertRaises(ValueError):
            decoder.encode_octree_code(torch.full((2, 48), 2.0), validate_binary=True)

    # ------------------------------------------------------------------
    # F. 一致性测试
    # ------------------------------------------------------------------
    def test_f_permutation_determinism_and_state_dict_consistency(self) -> None:
        for dev in self.devices:
            decoder = SmolAttributeDecoder().to(dev)
            decoder.eval()

            m = 19
            xyz = torch.randn(m, 3, device=dev)
            feat = torch.randn(m, 8, device=dev)
            s_ctrl = torch.rand(m, 3, device=dev) + 0.1
            oct_code = torch.randint(0, 2, (m, 48), device=dev).float()
            cam = torch.tensor([2.0, -1.0, 3.5], device=dev)

            out1 = decoder(
                xyz,
                feat,
                s_ctrl,
                cam,
                pos_encoding_mode="octree_code",
                octree_code=oct_code,
            )
            out2 = decoder(
                xyz,
                feat,
                s_ctrl,
                cam,
                pos_encoding_mode="octree_code",
                octree_code=oct_code,
            )
            for k in ("color", "opacity", "rotation", "scaling"):
                self.assertTrue(torch.equal(out1[k], out2[k]))

            # Permutation equivariance
            perm = torch.randperm(m, device=dev)
            out_perm = decoder(
                xyz[perm],
                feat[perm],
                s_ctrl[perm],
                cam,
                pos_encoding_mode="octree_code",
                octree_code=oct_code[perm],
            )
            for k in ("color", "opacity", "rotation", "scaling"):
                self.assertTrue(torch.allclose(out_perm[k], out1[k][perm], atol=1e-6))

            # Save & reload state_dict roundtrip
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = os.path.join(tmpdir, "decoder_state.pth")
                torch.save(decoder.state_dict(), ckpt_path)
                reloaded = SmolAttributeDecoder().to(dev)
                reloaded.load_state_dict(torch.load(ckpt_path, map_location=dev))
                reloaded.eval()

                out_reload = reloaded(
                    xyz,
                    feat,
                    s_ctrl,
                    cam,
                    pos_encoding_mode="octree_code",
                    octree_code=oct_code,
                )
                for k in ("color", "opacity", "rotation", "scaling"):
                    self.assertTrue(torch.equal(out1[k], out_reload[k]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
