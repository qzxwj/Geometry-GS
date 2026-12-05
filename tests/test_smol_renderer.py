import math
import os
import sys
import unittest
from argparse import ArgumentParser

import numpy as np
import torch
import torchvision

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import (
    compute_view_features,
    decode_abstract_gaussians,
    prefilter_abstract_gaussians,
    render_smol,
)
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import l1_loss, ssim


def make_camera(
    width: int = 128,
    height: int = 128,
    fov_deg: float = 60.0,
    t_vec: np.ndarray = None,
    gt_image: torch.Tensor = None,
) -> Camera:
    if t_vec is None:
        t_vec = np.array([0.0, 0.0, 4.0], dtype=np.float32)
    if gt_image is None:
        gt_image = torch.full((3, height, width), 0.5, dtype=torch.float32)
    fov_rad = math.radians(fov_deg)
    return Camera(
        colmap_id=0,
        R=np.eye(3, dtype=np.float32),
        T=t_vec.astype(np.float32),
        FoVx=fov_rad,
        FoVy=fov_rad,
        image=gt_image,
        gt_alpha_mask=None,
        image_name="synth_view_0",
        uid=0,
        data_device="cuda",
    )


def make_front_and_back_pcd(n_front: int = 96, n_back: int = 16, seed: int = 11) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    front = rng.uniform([-1.2, -1.2, -0.5], [1.2, 1.2, 0.5], size=(n_front, 3)).astype(np.float32)
    back = rng.uniform([-1.0, -1.0, -12.0], [1.0, 1.0, -8.0], size=(n_back, 3)).astype(np.float32)
    pts = np.concatenate([front, back], axis=0)
    cols = rng.uniform(0.1, 0.9, size=(pts.shape[0], 3)).astype(np.float32)
    norms = np.zeros_like(pts, dtype=np.float32)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GaussianRasterizer tests")
class TestSmolRendererAndGraph(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.device = "cuda"
        self.bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        pipe_parser = ArgumentParser()
        pipe_group = PipelineParams(pipe_parser)
        self.pipe = pipe_group.extract(pipe_parser.parse_args([]))

        opt_parser = ArgumentParser()
        opt_group = OptimizationParams(opt_parser)
        self.opt_args = opt_group.extract(opt_parser.parse_args([]))

    def test_one_to_one_mapping_and_rasterizer_legality(self) -> None:
        pcd = make_front_and_back_pcd(n_front=80, n_back=16)
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        cam = make_camera()

        decoded = decode_abstract_gaussians(cam, model, validate_inputs=True)
        n_total = model.num_gaussians
        m_rendered = decoded["num_rendered"]

        self.assertGreater(m_rendered, 0)
        self.assertLessEqual(m_rendered, n_total)
        self.assertEqual(tuple(decoded["means3D"].shape), (m_rendered, 3))
        self.assertEqual(tuple(decoded["colors"].shape), (m_rendered, 3))
        self.assertEqual(tuple(decoded["opacity"].shape), (m_rendered, 1))
        self.assertEqual(tuple(decoded["scales"].shape), (m_rendered, 3))
        self.assertEqual(tuple(decoded["rotations"].shape), (m_rendered, 4))

        idx = decoded["rendered_to_abstract_idx"]
        self.assertEqual(tuple(idx.shape), (m_rendered,))
        self.assertEqual(torch.unique(idx).numel(), m_rendered)
        self.assertTrue(torch.equal(decoded["means3D"], model.get_xyz[idx]))

        s_ctrl_active = model.get_scaling_controller[idx]
        self.assertTrue(torch.all(decoded["scales"] > 0).item())
        self.assertTrue(torch.all(decoded["scales"] <= s_ctrl_active).item())
        rot_norms = torch.linalg.norm(decoded["rotations"], dim=-1)
        self.assertTrue(torch.allclose(rot_norms, torch.ones_like(rot_norms), atol=1e-5))

        out = render_smol(cam, model, self.pipe, self.bg_color, use_prefilter=False, validate_inputs=True)
        self.assertEqual(tuple(out["render"].shape), (3, 128, 128))
        self.assertTrue(torch.isfinite(out["render"]).all().item())
        self.assertEqual(out["num_abstract"], n_total)
        self.assertEqual(out["num_rendered"], n_total)
        self.assertEqual(out["pos_encoding_mode"], "zero_placeholder")
        self.assertFalse(out["used_mlp_oct"])

    def test_camera_direction_sign_and_near_zero_distance(self) -> None:
        cam = make_camera()
        cam_center = cam.camera_center.detach()
        xyz = torch.stack(
            [
                cam_center.clone(),
                cam_center + torch.tensor([0.0, 0.0, 2.0], device=self.device),
            ],
            dim=0,
        ).requires_grad_(True)

        view_dir, view_dist = compute_view_features(xyz, cam_center)
        self.assertTrue(torch.isfinite(view_dir).all().item())
        self.assertTrue(torch.isfinite(view_dist).all().item())

        # Second point is at cam_center + (0, 0, +2), so x_c - x points along (0, 0, -1)
        self.assertTrue(
            torch.allclose(view_dir[1], torch.tensor([0.0, 0.0, -1.0], device=self.device), atol=1e-5)
        )
        self.assertAlmostEqual(float(view_dist[1].item()), 2.0, places=5)

        # Verify gradients at zero distance (point == camera_center) remain finite
        loss = (view_dir.pow(2).sum() + view_dist.pow(2).sum())
        loss.backward()
        self.assertIsNotNone(xyz.grad)
        self.assertTrue(torch.isfinite(xyz.grad).all().item())

    def test_prefilter_disabled_vs_conservative_sphere(self) -> None:
        pcd = make_front_and_back_pcd(n_front=72, n_back=20, seed=99)
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        # Make scaling_controller strongly anisotropic to stress-test conservative sphere bound
        with torch.no_grad():
            model._scaling_controller[:, 0] += 1.5
            model._scaling_controller[:, 1] -= 1.0

        cam = make_camera()
        mask_prefilter = prefilter_abstract_gaussians(cam, model, self.pipe, self.bg_color)
        # Back points (-12 <= z <= -8) should be culled while front points survive
        self.assertFalse(mask_prefilter[72:].any().item())
        self.assertTrue(mask_prefilter[:72].any().item())

        out_full = render_smol(cam, model, self.pipe, self.bg_color, use_prefilter=False)
        out_pref = render_smol(cam, model, self.pipe, self.bg_color, use_prefilter=True)
        self.assertTrue(torch.allclose(out_full["render"], out_pref["render"], atol=1e-5))

    def test_backward_gradients_and_anomaly_detection(self) -> None:
        pcd = make_front_and_back_pcd(n_front=64, n_back=12, seed=5)
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        # Boost initial scaling slightly so front Gaussians project onto multiple pixels
        with torch.no_grad():
            model._scaling_controller.add_(0.5)
        model.training_setup(self.opt_args)

        target = torch.zeros((3, 128, 128), dtype=torch.float32)
        target[0, 32:96, 32:96] = 0.8
        target[1, 16:80, 48:112] = 0.6
        target[2, :, :] = 0.2
        cam = make_camera(gt_image=target)

        with torch.autograd.detect_anomaly():
            pkg = render_smol(cam, model, self.pipe, self.bg_color, use_prefilter=False, retain_grad=True)
            img = pkg["render"]
            gt = cam.original_image.cuda()
            loss = (1.0 - self.opt_args.lambda_dssim) * l1_loss(img, gt) + self.opt_args.lambda_dssim * (
                1.0 - ssim(img, gt)
            )
            loss.backward()

        # All 3 per-Gaussian tensors must have finite, non-zero grads
        for name, param in (
            ("_xyz", model._xyz),
            ("_feature", model._feature),
            ("_scaling_controller", model._scaling_controller),
        ):
            self.assertIsNotNone(param.grad, f"{name}.grad is None")
            self.assertTrue(torch.isfinite(param.grad).all().item(), f"{name}.grad has NaN/Inf")
            self.assertGreater(param.grad.norm().item(), 0.0, f"{name}.grad norm is zero")

        # Behind-camera Gaussians (indices 64..75) must not receive pixel gradients
        self.assertEqual(float(model._xyz.grad[64:].abs().sum().item()), 0.0)
        # Visible rendered Gaussians must receive gradients on feature and xyz
        vis_idx = pkg["visible_abstract_idx"]
        self.assertGreater(vis_idx.numel(), 0)
        self.assertGreater(model._xyz.grad[vis_idx].norm().item(), 0.0)
        self.assertGreater(model._feature.grad[vis_idx].norm().item(), 0.0)
        self.assertGreater(model._scaling_controller.grad[vis_idx].norm().item(), 0.0)

        # Every parameter in the 4 attribute MLPs must have finite, non-zero grads;
        # mlp_oct is explicitly bypassed in zero_placeholder mode so its grads stay None.
        for mlp_name in ("mlp_opacity", "mlp_color", "mlp_rotation", "mlp_scaling"):
            mlp = getattr(model, mlp_name)
            for p_idx, p in enumerate(mlp.parameters()):
                self.assertIsNotNone(p.grad, f"{mlp_name}.param[{p_idx}].grad is None")
                self.assertTrue(torch.isfinite(p.grad).all().item())
                self.assertGreater(p.grad.norm().item(), 0.0, f"{mlp_name}.param[{p_idx}].grad is zero")

        for p_idx, p in enumerate(model.mlp_oct.parameters()):
            self.assertIsNone(p.grad, f"mlp_oct.param[{p_idx}] should stay None in zero_placeholder mode")

    def test_negative_raw_opacity_not_culled_and_view_dependent_attrs(self) -> None:
        pcd = make_front_and_back_pcd(n_front=48, n_back=0, seed=31)
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        with torch.no_grad():
            model._scaling_controller.add_(0.5)
            # Force negative raw_opacity output so only abs(tanh(...)) keeps splats positive
            model.mlp_opacity[-2].bias.fill_(-0.6)
        model.training_setup(self.opt_args)

        cam_a = make_camera(t_vec=np.array([0.0, 0.0, 4.0], dtype=np.float32))
        cam_b = make_camera(t_vec=np.array([2.5, 1.5, 3.0], dtype=np.float32))

        out_a = render_smol(cam_a, model, self.pipe, self.bg_color, return_debug=True, validate_inputs=True)
        out_b = render_smol(cam_b, model, self.pipe, self.bg_color, return_debug=True, validate_inputs=True)

        self.assertTrue(torch.all(out_a["debug"]["raw_opacity"] < 0.0).item())
        self.assertTrue(torch.all(out_a["opacity"] > 0.0).item())
        self.assertEqual(out_a["num_rendered"], 48)

        # Verify view-dependent attribute changes directly at the MLP output level
        self.assertGreater((out_a["colors"] - out_b["colors"]).abs().max().item(), 1e-5)
        self.assertGreater((out_a["opacity"] - out_b["opacity"]).abs().max().item(), 1e-5)
        self.assertGreater((out_a["scales"] - out_b["scales"]).abs().max().item(), 1e-5)
        self.assertGreater((out_a["rotations"] - out_b["rotations"]).abs().max().item(), 1e-5)

        out_a["render"].sum().backward()
        self.assertGreater(model._feature.grad.norm().item(), 0.0)
        self.assertGreater(model.mlp_opacity[-2].bias.grad.abs().item(), 0.0)

    def test_octree_code_mode_end_to_end_gradients(self) -> None:
        pcd = make_front_and_back_pcd(n_front=40, n_back=0, seed=41)
        model = SmolGaussianModel(feat_dim=8, pos_encoding_mode="octree_code", device=self.device)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        with torch.no_grad():
            model._scaling_controller.add_(0.4)
        cam = make_camera()
        oct_code = torch.randint(0, 2, (40, 48), device=self.device).float()

        pkg = render_smol(
            cam,
            model,
            self.pipe,
            self.bg_color,
            octree_code=oct_code,
            validate_inputs=True,
            validate_binary_code=True,
        )
        self.assertTrue(pkg["used_mlp_oct"])
        pkg["render"].sum().backward()
        for mlp_name in SmolGaussianModel.MLP_ATTR_NAMES:
            for p_idx, p in enumerate(getattr(model, mlp_name).parameters()):
                self.assertIsNotNone(p.grad, f"{mlp_name}.param[{p_idx}].grad is None")
                self.assertGreater(p.grad.norm().item(), 0.0)

    def test_multi_step_optimization_and_save_renders(self) -> None:
        pcd = make_front_and_back_pcd(n_front=128, n_back=0, seed=17)
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        with torch.no_grad():
            model._scaling_controller.add_(0.4)
        model.training_setup(self.opt_args)

        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, 128), torch.linspace(0.0, 1.0, 128), indexing="ij"
        )
        target = torch.stack([xx, yy, 0.5 * (1.0 - xx)], dim=0).float()
        cam = make_camera(gt_image=target)
        gt = cam.original_image.cuda()

        out_dir = os.path.join(REPO_ROOT, "outputs", "step2_4_verify")
        os.makedirs(out_dir, exist_ok=True)
        torchvision.utils.save_image(gt.clamp(0.0, 1.0), os.path.join(out_dir, "target_gt.png"))

        before_snapshots = {
            "xyz": model._xyz.detach().clone(),
            "feature": model._feature.detach().clone(),
            "scaling_controller": model._scaling_controller.detach().clone(),
            "mlp_color_0": list(model.mlp_color.parameters())[0].detach().clone(),
        }

        losses = []
        for step in range(1, 31):
            model.update_learning_rate(step)
            pkg = render_smol(cam, model, self.pipe, self.bg_color, use_prefilter=False)
            rendered = pkg["render"]
            if step == 1:
                torchvision.utils.save_image(
                    rendered.detach().clamp(0.0, 1.0), os.path.join(out_dir, "render_step01.png")
                )

            loss = (1.0 - self.opt_args.lambda_dssim) * l1_loss(rendered, gt) + self.opt_args.lambda_dssim * (
                1.0 - ssim(rendered, gt)
            )
            losses.append(float(loss.item()))
            loss.backward()
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)

            if step == 30:
                with torch.no_grad():
                    final_pkg = render_smol(cam, model, self.pipe, self.bg_color, use_prefilter=False)
                    torchvision.utils.save_image(
                        final_pkg["render"].clamp(0.0, 1.0), os.path.join(out_dir, "render_step30.png")
                    )

        self.assertLess(losses[-1], losses[0])
        self.assertFalse(torch.allclose(model._xyz.detach(), before_snapshots["xyz"]))
        self.assertFalse(torch.allclose(model._feature.detach(), before_snapshots["feature"]))
        self.assertFalse(
            torch.allclose(model._scaling_controller.detach(), before_snapshots["scaling_controller"])
        )
        self.assertFalse(
            torch.allclose(list(model.mlp_color.parameters())[0].detach(), before_snapshots["mlp_color_0"])
        )
        for fname in ("target_gt.png", "render_step01.png", "render_step30.png"):
            self.assertTrue(os.path.isfile(os.path.join(out_dir, fname)))

    def test_zero_active_gaussians_edge_case(self) -> None:
        pcd = make_front_and_back_pcd(n_front=16, n_back=0, seed=21)
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        cam = make_camera()

        # Empty visible_mask tests M == 0 safe rendering without synthetic opacity thresholding
        empty_mask = torch.zeros(model.num_gaussians, dtype=torch.bool, device=self.device)
        pkg = render_smol(cam, model, self.pipe, self.bg_color, visible_mask=empty_mask, validate_inputs=True)
        self.assertEqual(pkg["num_rendered"], 0)
        self.assertEqual(tuple(pkg["render"].shape), (3, 128, 128))
        self.assertEqual(float(pkg["render"].abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
