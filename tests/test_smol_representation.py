import os
import sys
import tempfile
import unittest
from argparse import ArgumentParser

import numpy as np
import torch
from plyfile import PlyData, PlyElement

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams
from scene.gaussian_model import GaussianModel
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud


def make_synthetic_pcd(num_points: int = 64, seed: int = 42) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    points = rng.uniform(-2.0, 2.0, size=(num_points, 3)).astype(np.float32)
    colors = rng.uniform(0.0, 1.0, size=(num_points, 3)).astype(np.float32)
    normals = np.zeros_like(points, dtype=np.float32)
    return BasicPointCloud(points=points, colors=colors, normals=normals)


class TestSmolGaussianRepresentation(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        opt_parser = ArgumentParser()
        opt_group = OptimizationParams(opt_parser)
        self.opt_args = opt_group.extract(opt_parser.parse_args([]))

    def test_parameter_shapes_and_shared_N(self) -> None:
        n_pts = 53
        pcd = make_synthetic_pcd(n_pts)

        # Default feat_dim = 8
        model_default = SmolGaussianModel(device=self.device)
        model_default.create_from_pcd(pcd, spatial_lr_scale=2.5)
        self.assertEqual(model_default.num_gaussians, n_pts)
        self.assertEqual(tuple(model_default.get_xyz.shape), (n_pts, 3))
        self.assertEqual(tuple(model_default.get_feature.shape), (n_pts, 8))
        self.assertEqual(tuple(model_default.get_scaling_controller.shape), (n_pts, 3))
        self.assertEqual(tuple(model_default.get_scaling_controller_raw.shape), (n_pts, 3))

        # Custom feat_dim = 16
        model_16 = SmolGaussianModel(feat_dim=16, device=self.device)
        model_16.create_from_pcd(pcd, spatial_lr_scale=1.0)
        self.assertEqual(model_16.num_gaussians, n_pts)
        self.assertEqual(tuple(model_16.get_feature.shape), (n_pts, 16))
        self.assertEqual(tuple(model_16.get_xyz.shape), (n_pts, 3))
        self.assertEqual(tuple(model_16.get_scaling_controller.shape), (n_pts, 3))

    def test_initialization_validity_and_semantics(self) -> None:
        # Include near-duplicate coordinates to verify NO voxelize_sample deduplication
        rng = np.random.default_rng(7)
        pts = rng.uniform(-1.0, 1.0, size=(32, 3)).astype(np.float32)
        pts[1] = pts[0] + np.array([1e-5, 0.0, 0.0], dtype=np.float32)
        pcd = BasicPointCloud(
            points=pts,
            colors=np.ones_like(pts),
            normals=np.zeros_like(pts),
        )

        model = SmolGaussianModel(feat_dim=8, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(123)
        model.create_from_pcd(pcd, spatial_lr_scale=3.0, generator=gen)

        self.assertEqual(model.num_gaussians, 32)
        self.assertTrue(torch.allclose(model.get_xyz.detach().cpu(), torch.from_numpy(pts), atol=1e-6))

        for tensor in (
            model.get_xyz,
            model.get_feature,
            model.get_scaling_controller,
            model.get_scaling_controller_raw,
        ):
            self.assertTrue(torch.isfinite(tensor).all().item())

        self.assertTrue((model.get_scaling_controller > 0).all().item())
        self.assertGreater(model.get_feature.abs().sum().item(), 0.0)

        # Verify Eq. (3) scaling controller relationship: s* = s * sigmoid(mod) in (0, s)
        s_ctrl = model.get_scaling_controller
        mod = torch.randn_like(s_ctrl)
        s_star = s_ctrl * torch.sigmoid(mod)
        self.assertTrue((s_star > 0).all().item())
        self.assertTrue((s_star < s_ctrl).all().item())

    def test_no_anchor_offset_structure(self) -> None:
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(make_synthetic_pcd(40), spatial_lr_scale=1.0)
        n_pts = model.num_gaussians

        forbidden_attrs = (
            "_offset",
            "_mask",
            "n_offsets",
            "_anchor",
            "_anchor_feat",
            "_scaling",
            "_rotation",
            "_opacity",
            "offset_gradient_accum",
            "offset_denom",
            "anchor_demon",
            "encoding_xyz",
            "mlp_deform",
            "mlp_grid",
        )
        for attr in forbidden_attrs:
            self.assertFalse(hasattr(model, attr), f"Forbidden legacy attribute found: {attr}")

        core_params = [model._xyz, model._feature, model._scaling_controller]
        for p in core_params:
            self.assertEqual(p.ndim, 2)
            self.assertEqual(p.shape[0], n_pts)
        # 3 per-Gaussian tensors + 5 MLPs * 3 layers * (weight + bias) = 33 parameters
        self.assertEqual(len(list(model.parameters())), 3 + 5 * 3 * 2)
        self.assertEqual(model.octree_code_dim, 48)
        self.assertEqual(model.augmented_feature_dim, 20)

    def test_optimizer_registration_and_lr_schedule(self) -> None:
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(make_synthetic_pcd(48), spatial_lr_scale=5.0)
        model.training_setup(self.opt_args)
        model.verify_optimizer_registration()

        group_names = [g["name"] for g in model.optimizer.param_groups]
        self.assertEqual(
            set(group_names),
            {
                "xyz",
                "feature",
                "scaling_controller",
                "mlp_opacity",
                "mlp_color",
                "mlp_rotation",
                "mlp_scaling",
                "mlp_oct",
            },
        )

        # Verify Table A5 schedule at steps 0, 15000, 30000
        lrs_0 = model.update_learning_rate(0)
        self.assertAlmostEqual(lrs_0["xyz"], 0.0002, places=9)
        self.assertAlmostEqual(lrs_0["feature"], 0.0075, places=9)
        self.assertAlmostEqual(lrs_0["scaling_controller"], 0.01, places=9)
        self.assertAlmostEqual(lrs_0["mlp_opacity"], 0.002, places=9)
        self.assertAlmostEqual(lrs_0["mlp_color"], 0.008, places=9)
        self.assertAlmostEqual(lrs_0["mlp_rotation"], 0.004, places=9)
        self.assertAlmostEqual(lrs_0["mlp_scaling"], 0.004, places=9)
        self.assertAlmostEqual(lrs_0["mlp_oct"], 0.008, places=9)

        lrs_mid = model.update_learning_rate(15_000)
        expected_xyz_mid = float(np.exp(0.5 * np.log(0.0002) + 0.5 * np.log(1e-5)))
        expected_scale_mid = float(np.exp(0.5 * np.log(0.01) + 0.5 * np.log(0.002)))
        self.assertAlmostEqual(lrs_mid["xyz"], expected_xyz_mid, places=8)
        self.assertAlmostEqual(lrs_mid["feature"], 0.0075, places=8)
        self.assertAlmostEqual(lrs_mid["scaling_controller"], expected_scale_mid, places=8)
        self.assertAlmostEqual(lrs_mid["mlp_oct"], 0.008, places=9)

        lrs_end = model.update_learning_rate(30_000)
        self.assertAlmostEqual(lrs_end["xyz"], 1e-5, places=9)
        self.assertAlmostEqual(lrs_end["feature"], 0.0075, places=9)
        self.assertAlmostEqual(lrs_end["scaling_controller"], 0.002, places=9)
        self.assertAlmostEqual(lrs_end["mlp_opacity"], 2e-5, places=9)
        self.assertAlmostEqual(lrs_end["mlp_color"], 5e-5, places=9)
        self.assertAlmostEqual(lrs_end["mlp_rotation"], 0.004, places=9)
        self.assertAlmostEqual(lrs_end["mlp_scaling"], 0.004, places=9)
        self.assertAlmostEqual(lrs_end["mlp_oct"], 0.008, places=9)

        audit = model.audit_optimizer_state()
        self.assertEqual(audit["num_groups"], 8)
        self.assertEqual(audit["current_iteration"], 30_000)
        oct_entry = [g for g in audit["groups"] if g["name"] == "mlp_oct"][0]
        self.assertFalse(oct_entry["active_in_current_mode"])
        self.assertEqual(oct_entry["status"], "registered_bypassed_zero_placeholder")

    def test_gradient_flow_and_optimizer_step(self) -> None:
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(make_synthetic_pcd(36), spatial_lr_scale=1.0)
        model.training_setup(self.opt_args)
        model.update_learning_rate(1)

        xyz_before = model._xyz.detach().clone()
        feat_before = model._feature.detach().clone()
        scale_before = model._scaling_controller.detach().clone()

        # Synthetic differentiable objective touching all 3 core tensors
        s_star = model.get_scaling_controller * torch.sigmoid(model.get_feature[:, :3])
        loss = (
            (model.get_xyz ** 2).mean()
            + ((model.get_feature - 0.5) ** 2).mean()
            + (s_star ** 2).mean()
        )
        loss.backward()

        for p_name, p in (
            ("_xyz", model._xyz),
            ("_feature", model._feature),
            ("_scaling_controller", model._scaling_controller),
        ):
            self.assertIsNotNone(p.grad, f"{p_name}.grad is None")
            self.assertTrue(torch.isfinite(p.grad).all().item(), f"{p_name}.grad has NaN/Inf")
            self.assertGreater(p.grad.norm().item(), 0.0, f"{p_name}.grad norm is zero")

        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        self.assertFalse(torch.allclose(model._xyz.detach(), xyz_before))
        self.assertFalse(torch.allclose(model._feature.detach(), feat_before))
        self.assertFalse(torch.allclose(model._scaling_controller.detach(), scale_before))

        # Also check optimizer-aware append & prune helpers
        model.cat_tensors_to_optimizer(
            {
                "xyz": torch.zeros(4, 3, device=self.device),
                "feature": torch.zeros(4, 8, device=self.device),
                "scaling_controller": torch.zeros(4, 3, device=self.device),
            }
        )
        self.assertEqual(model.num_gaussians, 40)
        keep_mask = torch.ones(40, dtype=torch.bool, device=self.device)
        keep_mask[:5] = False
        model.prune_tensors_in_optimizer(keep_mask)
        self.assertEqual(model.num_gaussians, 35)
        model.verify_optimizer_registration()

    def test_checkpoint_and_capture_restore_roundtrip(self) -> None:
        model = SmolGaussianModel(feat_dim=12, device=self.device)
        model.create_from_pcd(make_synthetic_pcd(30), spatial_lr_scale=2.0)
        model.training_setup(self.opt_args)
        model.update_learning_rate(10)

        for _ in range(2):
            oct_code = torch.randint(0, 2, (30, 48), device=self.device).float()
            f_aug = torch.cat(
                [
                    model.get_feature,
                    torch.zeros((30, 4), device=self.device),
                    model.get_octree_mlp(oct_code),
                ],
                dim=-1,
            )
            loss = (
                model.get_xyz.pow(2).sum()
                + model.get_feature.pow(2).sum()
                + model.get_scaling_controller.pow(2).sum()
                + model.get_opacity_mlp(f_aug).pow(2).sum()
                + model.get_color_mlp(f_aug).pow(2).sum()
                + model.get_rotation_mlp(f_aug).pow(2).sum()
                + model.get_scaling_mlp(f_aug).pow(2).sum()
            )
            loss.backward()
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "smol_ckpt.pth")
            model.save_checkpoint(ckpt_path, iteration=123)

            restored = SmolGaussianModel(feat_dim=8, device=self.device)
            restored_iter = restored.load_checkpoint(ckpt_path)
            self.assertEqual(restored_iter, 123)
            self.assertEqual(restored.current_iteration, 123)

            self.assertEqual(restored.feat_dim, 12)
            self.assertEqual(restored.num_gaussians, 30)
            self.assertTrue(torch.allclose(restored._xyz, model._xyz, atol=1e-7))
            self.assertTrue(torch.allclose(restored._feature, model._feature, atol=1e-7))
            self.assertTrue(
                torch.allclose(restored._scaling_controller, model._scaling_controller, atol=1e-7)
            )
            for mlp_name in SmolGaussianModel.MLP_ATTR_NAMES:
                for p_orig, p_rest in zip(
                    getattr(model, mlp_name).parameters(), getattr(restored, mlp_name).parameters()
                ):
                    self.assertTrue(torch.allclose(p_orig, p_rest, atol=1e-7))

            # Verify Adam optimizer states match for all groups
            for g_orig, g_rest in zip(model.optimizer.param_groups, restored.optimizer.param_groups):
                for p_orig, p_rest in zip(g_orig["params"], g_rest["params"]):
                    if p_orig in model.optimizer.state:
                        st_orig = model.optimizer.state[p_orig]
                        st_rest = restored.optimizer.state[p_rest]
                        self.assertTrue(torch.allclose(st_orig["exp_avg"], st_rest["exp_avg"], atol=1e-7))
                        self.assertTrue(torch.allclose(st_orig["exp_avg_sq"], st_rest["exp_avg_sq"], atol=1e-7))
                        self.assertEqual(float(st_orig["step"]), float(st_rest["step"]))

            # Verify scheduler continuation matches after restore without training_args
            lrs_orig_next = model.update_learning_rate(124)
            lrs_rest_next = restored.update_learning_rate(124)
            for k in lrs_orig_next:
                self.assertAlmostEqual(lrs_orig_next[k], lrs_rest_next[k], places=10)

            # Reject Step 2 format_version=2 checkpoint explicitly (never strict=False)
            step2_ckpt = copy_dict = {
                "format_name": SmolGaussianModel.FORMAT_NAME,
                "format_version": 2,
                "params": {},
                "mlp_state_dicts": {},
            }
            with self.assertRaisesRegex(ValueError, "format_version=2"):
                restored.restore(step2_ckpt)

            step2_mlp_path = os.path.join(tmpdir, "step2_mlp.pth")
            torch.save(
                {"format_name": SmolGaussianModel.FORMAT_NAME, "format_version": 2, "config": {}},
                step2_mlp_path,
            )
            with self.assertRaisesRegex(ValueError, "format_version=2"):
                restored.load_mlp_checkpoints(step2_mlp_path)

            # Also verify save_mlp_checkpoints / load_mlp_checkpoints roundtrip
            mlp_path = os.path.join(tmpdir, "smol_mlp.pth")
            model.save_mlp_checkpoints(mlp_path)
            loaded_mlp_model = SmolGaussianModel(feat_dim=12, device=self.device)
            loaded_mlp_model.load_mlp_checkpoints(mlp_path)
            for mlp_name in SmolGaussianModel.MLP_ATTR_NAMES:
                for p_orig, p_rest in zip(
                    getattr(model, mlp_name).parameters(),
                    getattr(loaded_mlp_model, mlp_name).parameters(),
                ):
                    self.assertTrue(torch.allclose(p_orig, p_rest, atol=1e-7))

    def test_abstract_ply_roundtrip_and_rejection(self) -> None:
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(make_synthetic_pcd(25), spatial_lr_scale=1.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            ply_path = os.path.join(tmpdir, "abstract.ply")
            model.save_abstract_ply(ply_path)

            plydata = PlyData.read(ply_path)
            self.assertTrue(
                any("format=smol_gs_abstract_gaussian" in c for c in plydata.comments),
                "PLY comments missing internal Abstract Gaussian format marker",
            )

            loaded = SmolGaussianModel(feat_dim=8, device=self.device)
            loaded.load_abstract_ply(ply_path)
            self.assertTrue(torch.allclose(loaded._xyz, model._xyz, atol=1e-7))
            self.assertTrue(torch.allclose(loaded._feature, model._feature, atol=1e-7))
            self.assertTrue(
                torch.allclose(loaded._scaling_controller, model._scaling_controller, atol=1e-7)
            )

            # Reject legacy HAC++ tuple checkpoint
            with self.assertRaises(ValueError):
                loaded.restore((torch.zeros(1), torch.zeros(1)), training_args=self.opt_args)

            # Reject unknown dict checkpoint
            with self.assertRaises(ValueError):
                loaded.restore({"format_name": "hac_plus", "format_version": 1}, training_args=self.opt_args)

            # Reject legacy HAC++ PLY (has f_offset_0)
            legacy_hac_ply = os.path.join(tmpdir, "legacy_hac.ply")
            hac_arr = np.empty(2, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("f_offset_0", "f4")])
            hac_arr[:] = [(0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0.0)]
            PlyData([PlyElement.describe(hac_arr, "vertex")]).write(legacy_hac_ply)
            with self.assertRaises(ValueError):
                loaded.load_abstract_ply(legacy_hac_ply)

            # Reject standard 3DGS PLY (has f_dc_0)
            std_3dgs_ply = os.path.join(tmpdir, "std_3dgs.ply")
            gs_arr = np.empty(2, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("f_dc_0", "f4")])
            gs_arr[:] = [(0.0, 0.0, 0.0, 0.1), (1.0, 1.0, 1.0, 0.2)]
            PlyData([PlyElement.describe(gs_arr, "vertex")]).write(std_3dgs_ply)
            with self.assertRaises(ValueError):
                loaded.load_abstract_ply(std_3dgs_ply)

    def test_original_hac_non_regression(self) -> None:
        parser = ArgumentParser()
        mp = ModelParams(parser)
        args = mp.extract(parser.parse_args([]))
        self.assertEqual(args.representation, "hac")
        self.assertEqual(args.n_offsets, 10)
        self.assertEqual(args.feat_dim, 50)

        hac_model = GaussianModel(feat_dim=args.feat_dim, n_offsets=args.n_offsets)
        self.assertEqual(hac_model.n_offsets, 10)
        self.assertEqual(hac_model.feat_dim, 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
