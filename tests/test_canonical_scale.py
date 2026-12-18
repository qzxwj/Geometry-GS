"""Unit and CUDA integration tests for Geometry-GS Step 1:
Removing MLP_s, native canonical ordered scale (l1, d12, d23), and dual-step MLP_h (Q_s1, Q_delta).
"""

from __future__ import annotations

import argparse
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arguments import ModelParams
from scene.cameras import Camera
from scene.attribute_decoder import AttributeDecoder
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.rd_experiment_manager import (
    build_train_command,
    load_rd_protocol,
    resolve_experiment_config,
)
from utils.package_codec import (
    deserialize_decoder_mlps,
    serialize_decoder_mlps,
)
from utils.quantization import (
    activate_quantized_scaling_controller,
    canonical_scale_raw_to_log_scales,
    log_scales_to_canonical_raw,
    project_canonical_scale_raw,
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


class TestCanonicalScale(unittest.TestCase):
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
        dec5 = AttributeDecoder(use_mlp_scaling=True)
        dec4 = AttributeDecoder(use_mlp_scaling=False)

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

    def test_cli_and_rd_protocol_canonical_scale_wiring(self) -> None:
        parser = argparse.ArgumentParser()
        mp = ModelParams(parser)
        d_default = mp.extract(parser.parse_args([]))
        self.assertTrue(d_default.use_mlp_scaling)
        self.assertEqual(d_default.scale_param_mode, "unordered_log")

        d_canonical = mp.extract(
            parser.parse_args(
                ["--no_use_mlp_scaling", "--scale_param_mode", "canonical_ordered"]
            )
        )
        self.assertFalse(d_canonical.use_mlp_scaling)
        self.assertEqual(d_canonical.scale_param_mode, "canonical_ordered")

        bundle = load_rd_protocol()
        rcfg_in = resolve_experiment_config(
            bundle=bundle,
            method="geometry_gs",
            dataset_name="mipnerf360",
            scene_name="room",
            rate_point="geometry_base",
            seed=0,
        )
        cmd_in = build_train_command(rcfg_in, exp_dir="/tmp/test_canonical_room")
        self.assertIn("--no_use_mlp_scaling", cmd_in)
        self.assertIn("--scale_param_mode", cmd_in)
        self.assertEqual(cmd_in[cmd_in.index("--scale_param_mode") + 1], "unordered_log")
        self.assertEqual(cmd_in[cmd_in.index("--scale_step_mode") + 1], "shared")
        self.assertEqual(cmd_in[cmd_in.index("--q_base_scaling") + 1], "0.04")
        self.assertEqual(cmd_in[cmd_in.index("--log_scale_max_aspect") + 1], "6.0")

        rcfg_out = resolve_experiment_config(
            bundle=bundle,
            method="geometry_gs",
            dataset_name="mipnerf360",
            scene_name="bicycle",
            rate_point="geometry_base",
            seed=0,
        )
        cmd_out = build_train_command(rcfg_out, exp_dir="/tmp/test_canonical_bicycle")
        self.assertEqual(cmd_out[cmd_out.index("--log_scale_max_aspect") + 1], "8.0")

    def test_octahedral_sigma_invariance_and_canonical_targets(self) -> None:
        from utils.adc import quaternion_to_rotation_matrix
        from utils.canonicalization import (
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
        from utils.canonicalization import canonicalize_model_scales_and_rotations

        torch.manual_seed(9)
        model = GaussianModel(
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

if __name__ == "__main__":
    unittest.main()
