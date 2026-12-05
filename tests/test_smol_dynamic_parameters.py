import gc
import math
import os
import sys
import tempfile
import unittest
import warnings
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


def make_synthetic_pcd(num_points: int = 8, seed: int = 42, scale: float = 1.2) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    points = rng.uniform(-scale, scale, size=(num_points, 3)).astype(np.float32)
    colors = rng.uniform(0.1, 0.9, size=(num_points, 3)).astype(np.float32)
    normals = np.zeros_like(points, dtype=np.float32)
    return BasicPointCloud(points=points, colors=colors, normals=normals)


def make_camera(width: int = 64, height: int = 64, device: str = "cuda") -> Camera:
    fov_rad = math.radians(60.0)
    gt = torch.full((3, height, width), 0.4, dtype=torch.float32)
    return Camera(
        colmap_id=0,
        R=np.eye(3, dtype=np.float32),
        T=np.array([0.0, 0.0, 4.0], dtype=np.float32),
        FoVx=fov_rad,
        FoVy=fov_rad,
        image=gt,
        gt_alpha_mask=None,
        image_name="dyn_test_cam",
        uid=0,
        data_device=device,
    )


def run_synthetic_adam_steps(model: SmolGaussianModel, num_steps: int = 3, start_iter: int = 1) -> None:
    for step_offset in range(num_steps):
        model.update_learning_rate(start_iter + step_offset)
        oct_code = torch.randint(
            0, 2, (model.num_gaussians, model.octree_code_dim), device=model.device
        ).float()
        f_aug = torch.cat(
            [
                model.get_feature,
                torch.full((model.num_gaussians, 4), 0.25, device=model.device),
                model.get_octree_mlp(oct_code),
            ],
            dim=-1,
        )
        loss = (
            (model.get_xyz - 0.1).pow(2).sum()
            + (model.get_feature + 0.2).pow(2).sum()
            + (model.get_scaling_controller - 0.3).pow(2).sum()
            + model.get_opacity_mlp(f_aug).pow(2).sum()
            + model.get_color_mlp(f_aug).pow(2).sum()
            + model.get_rotation_mlp(f_aug).pow(2).sum()
            + model.get_scaling_mlp(f_aug).pow(2).sum()
        )
        loss.backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)


def snapshot_per_gaussian_state(model: SmolGaussianModel) -> dict:
    snap = {
        "xyz": model._xyz.detach().clone(),
        "feature": model._feature.detach().clone(),
        "scaling_controller": model._scaling_controller.detach().clone(),
        "gaussian_id": model.gaussian_id.detach().clone(),
        "buffers": {
            buf_name: getattr(model, buf_name).detach().clone()
            for buf_name, _, _ in SmolGaussianModel.ADC_BUFFER_SPECS
        },
        "adam": {},
    }
    if model.optimizer is not None:
        for group in model.optimizer.param_groups:
            gname = group["name"]
            if gname in SmolGaussianModel.PARAM_ATTR_MAP:
                p = group["params"][0]
                if p in model.optimizer.state:
                    st = model.optimizer.state[p]
                    snap["adam"][gname] = {
                        k: (v.detach().clone() if torch.is_tensor(v) else v)
                        for k, v in st.items()
                    }
    return snap


def snapshot_mlp_state(model: SmolGaussianModel) -> dict:
    mlps = {}
    for mlp_name in SmolGaussianModel.MLP_ATTR_NAMES:
        mod = getattr(model, mlp_name)
        mlps[mlp_name] = {
            "param_ids": [id(p) for p in mod.parameters()],
            "weights": [p.detach().clone() for p in mod.parameters()],
            "adam": [],
        }
        if model.optimizer is not None:
            for p in mod.parameters():
                if p in model.optimizer.state:
                    st = model.optimizer.state[p]
                    mlps[mlp_name]["adam"].append(
                        {
                            k: (v.detach().clone() if torch.is_tensor(v) else v)
                            for k, v in st.items()
                        }
                    )
                else:
                    mlps[mlp_name]["adam"].append(None)
    return mlps


class TestSmolDynamicParameters(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        opt_parser = ArgumentParser()
        self.opt_args = OptimizationParams(opt_parser).extract(opt_parser.parse_args([]))
        pipe_parser = ArgumentParser()
        self.pipe_args = PipelineParams(pipe_parser).extract(pipe_parser.parse_args([]))

    def _build_model(self, num_points: int, seed: int = 42, setup_opt: bool = True) -> SmolGaussianModel:
        model = SmolGaussianModel(feat_dim=8, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        model.create_from_pcd(make_synthetic_pcd(num_points, seed=seed), spatial_lr_scale=1.5, generator=gen)
        if setup_opt:
            model.training_setup(self.opt_args)
        return model

    def test_a_append_k2_to_n5(self) -> None:
        model = self._build_model(num_points=5, seed=101)
        run_synthetic_adam_steps(model, num_steps=3, start_iter=1)

        # Populate distinct non-zero ADC buffers before append
        model.grad_accum.copy_(torch.arange(1, 6, device=self.device, dtype=torch.float32).unsqueeze(1) * 0.1)
        model.grad_count.copy_(torch.arange(1, 6, device=self.device, dtype=torch.int64).unsqueeze(1))
        model.opacity_accum.copy_(torch.arange(1, 6, device=self.device, dtype=torch.float32).unsqueeze(1) * 0.2)
        model.opacity_count.copy_(torch.arange(1, 6, device=self.device, dtype=torch.int64).unsqueeze(1) * 2)
        model.visibility_count.copy_(torch.arange(1, 6, device=self.device, dtype=torch.int64).unsqueeze(1) * 3)
        model.consecutive_invisible_steps.copy_(torch.arange(0, 5, device=self.device, dtype=torch.int64).unsqueeze(1))
        model.observation_steps.copy_(torch.full((5, 1), 10, device=self.device, dtype=torch.int64))

        before = snapshot_per_gaussian_state(model)
        cache_ver_before = model.geometry_cache_version

        new_xyz = torch.tensor([[3.0, 3.0, 3.0], [-3.5, 2.0, -2.5]], dtype=torch.float32, device=self.device)
        new_feat = torch.randn((2, 8), dtype=torch.float32, device=self.device)
        new_sctrl = torch.full((2, 3), -1.2, dtype=torch.float32, device=self.device)

        res = model.append_gaussians(new_xyz, new_feat, new_sctrl)
        self.assertFalse(res["is_noop"])
        self.assertEqual(res["num_gaussians"], 7)
        self.assertEqual(res["num_added"], 2)
        self.assertEqual(model.num_gaussians, 7)
        self.assertTrue(torch.equal(res["new_gaussian_ids"], torch.tensor([5, 6], dtype=torch.int64, device=self.device)))
        self.assertEqual(model.next_gaussian_id, 7)
        self.assertEqual(model.geometry_cache_version, cache_ver_before + 1)
        self.assertFalse(model.geometry_cache_valid)
        model.validate_dynamic_state(check_optimizer=True)

        # Check shape and exact preservation of first 5 rows + newly appended 2 rows
        self.assertEqual(tuple(model._xyz.shape), (7, 3))
        self.assertEqual(tuple(model._feature.shape), (7, 8))
        self.assertEqual(tuple(model._scaling_controller.shape), (7, 3))
        self.assertTrue(torch.equal(model._xyz[:5], before["xyz"]))
        self.assertTrue(torch.equal(model._xyz[5:], new_xyz))
        self.assertTrue(torch.equal(model._feature[:5], before["feature"]))
        self.assertTrue(torch.equal(model._feature[5:], new_feat))
        self.assertTrue(torch.equal(model._scaling_controller[:5], before["scaling_controller"]))
        self.assertTrue(torch.equal(model._scaling_controller[5:], new_sctrl))
        self.assertTrue(torch.equal(model.gaussian_id, torch.arange(7, dtype=torch.int64, device=self.device)))

        # Check Adam state shapes, preserved rows, zero-initialized new rows, and scalar step
        for gname, attr_name in SmolGaussianModel.PARAM_ATTR_MAP.items():
            param = getattr(model, attr_name)
            st = model.optimizer.state[param]
            st_before = before["adam"][gname]
            self.assertEqual(st["step"].ndim, 0)
            self.assertTrue(torch.equal(st["step"], st_before["step"]))
            for moment_key in ("exp_avg", "exp_avg_sq"):
                self.assertEqual(tuple(st[moment_key].shape), tuple(param.shape))
                self.assertTrue(torch.equal(st[moment_key][:5], st_before[moment_key]))
                self.assertTrue(torch.equal(st[moment_key][5:], torch.zeros_like(st[moment_key][5:])))

        # Check ADC buffers extended with expected defaults
        for buf_name, cols, _ in SmolGaussianModel.ADC_BUFFER_SPECS:
            buf = getattr(model, buf_name)
            self.assertEqual(tuple(buf.shape), (7, cols))
            self.assertTrue(torch.equal(buf[:5], before["buffers"][buf_name]))
            if buf_name == "last_visible_iter":
                expected_ext = torch.full((2, cols), -1, dtype=buf.dtype, device=self.device)
            elif buf_name == "created_iter":
                expected_ext = torch.full(
                    (2, cols), model.current_iteration, dtype=buf.dtype, device=self.device
                )
            else:
                expected_ext = torch.zeros((2, cols), dtype=buf.dtype, device=self.device)
            self.assertTrue(torch.equal(buf[5:], expected_ext))

    def test_b_prune_two_from_n7(self) -> None:
        model = self._build_model(num_points=7, seed=102)
        run_synthetic_adam_steps(model, num_steps=4, start_iter=1)

        model.grad_accum.copy_(torch.arange(1, 8, device=self.device, dtype=torch.float32).unsqueeze(1) * 0.15)
        model.grad_count.copy_(torch.arange(1, 8, device=self.device, dtype=torch.int64).unsqueeze(1))
        model.opacity_accum.copy_(torch.arange(1, 8, device=self.device, dtype=torch.float32).unsqueeze(1) * 0.05)
        model.opacity_count.copy_(torch.arange(1, 8, device=self.device, dtype=torch.int64).unsqueeze(1) * 2)
        model.visibility_count.copy_(torch.arange(1, 8, device=self.device, dtype=torch.int64).unsqueeze(1) * 3)
        model.consecutive_invisible_steps.copy_(torch.arange(0, 7, device=self.device, dtype=torch.int64).unsqueeze(1))
        model.observation_steps.copy_(torch.arange(10, 17, device=self.device, dtype=torch.int64).unsqueeze(1))

        old_params = [getattr(model, a) for a in SmolGaussianModel.PARAM_ATTR_MAP.values()]
        before = snapshot_per_gaussian_state(model)

        # Prune rows 1 and 5 via keep_mask
        keep_mask = torch.tensor([True, False, True, True, True, False, True], dtype=torch.bool, device=self.device)
        res = model.prune_gaussians(keep_mask=keep_mask)
        self.assertFalse(res["is_noop"])
        self.assertEqual(res["num_gaussians"], 5)
        self.assertEqual(res["num_pruned"], 2)
        self.assertTrue(torch.equal(res["kept_gaussian_ids"], torch.tensor([0, 2, 3, 4, 6], dtype=torch.int64, device=self.device)))
        self.assertTrue(torch.equal(res["removed_gaussian_ids"], torch.tensor([1, 5], dtype=torch.int64, device=self.device)))
        model.validate_dynamic_state(check_optimizer=True)

        # Verify old Parameter objects are absent from optimizer.state
        for old_p in old_params:
            self.assertNotIn(old_p, model.optimizer.state)

        self.assertTrue(torch.equal(model._xyz, before["xyz"][keep_mask]))
        self.assertTrue(torch.equal(model._feature, before["feature"][keep_mask]))
        self.assertTrue(torch.equal(model._scaling_controller, before["scaling_controller"][keep_mask]))
        self.assertTrue(torch.equal(model.gaussian_id, before["gaussian_id"][keep_mask]))

        for buf_name, _, _ in SmolGaussianModel.ADC_BUFFER_SPECS:
            self.assertTrue(torch.equal(getattr(model, buf_name), before["buffers"][buf_name][keep_mask]))

        for gname, attr_name in SmolGaussianModel.PARAM_ATTR_MAP.items():
            param = getattr(model, attr_name)
            st = model.optimizer.state[param]
            st_before = before["adam"][gname]
            self.assertTrue(torch.equal(st["step"], st_before["step"]))
            self.assertTrue(torch.equal(st["exp_avg"], st_before["exp_avg"][keep_mask]))
            self.assertTrue(torch.equal(st["exp_avg_sq"], st_before["exp_avg_sq"][keep_mask]))

        # Verify prune_mask equivalence & anti-inversion validation
        with self.assertRaises(ValueError):
            model.prune_gaussians(keep_mask=torch.ones(5, dtype=torch.bool, device=self.device),
                                  prune_mask=torch.zeros(5, dtype=torch.bool, device=self.device))
        with self.assertRaises(ValueError):
            model.prune_gaussians()
        with self.assertRaises(ValueError):
            model.prune_gaussians(keep_mask=torch.ones(5, dtype=torch.int64, device=self.device))

        # Prune index 0 and 4 using prune_mask
        prune_mask = torch.tensor([True, False, False, False, True], dtype=torch.bool, device=self.device)
        res2 = model.prune_gaussians(prune_mask=prune_mask)
        self.assertEqual(res2["num_gaussians"], 3)
        self.assertTrue(torch.equal(model.gaussian_id, torch.tensor([2, 3, 4], dtype=torch.int64, device=self.device)))

    def test_c_append_zero_noop(self) -> None:
        model = self._build_model(num_points=6, seed=103)
        run_synthetic_adam_steps(model, num_steps=2)

        xyz_id = id(model._xyz)
        feat_id = id(model._feature)
        sctrl_id = id(model._scaling_controller)
        cache_ver = model.geometry_cache_version
        next_gid = model.next_gaussian_id

        res = model.append_gaussians(
            torch.empty((0, 3), dtype=torch.float32, device=self.device),
            torch.empty((0, 8), dtype=torch.float32, device=self.device),
            torch.empty((0, 3), dtype=torch.float32, device=self.device),
        )
        self.assertTrue(res["is_noop"])
        self.assertEqual(res["num_added"], 0)
        self.assertEqual(res["num_gaussians"], 6)
        self.assertEqual(id(model._xyz), xyz_id)
        self.assertEqual(id(model._feature), feat_id)
        self.assertEqual(id(model._scaling_controller), sctrl_id)
        self.assertEqual(model.geometry_cache_version, cache_ver)
        self.assertEqual(model.next_gaussian_id, next_gid)
        model.validate_dynamic_state(check_optimizer=True)

    def test_d_prune_none_noop(self) -> None:
        model = self._build_model(num_points=6, seed=104)
        run_synthetic_adam_steps(model, num_steps=2)

        xyz_id = id(model._xyz)
        feat_id = id(model._feature)
        sctrl_id = id(model._scaling_controller)
        cache_ver = model.geometry_cache_version

        res_keep = model.prune_gaussians(keep_mask=torch.ones(6, dtype=torch.bool, device=self.device))
        self.assertTrue(res_keep["is_noop"])
        self.assertEqual(res_keep["num_pruned"], 0)
        self.assertEqual(id(model._xyz), xyz_id)
        self.assertEqual(id(model._feature), feat_id)
        self.assertEqual(id(model._scaling_controller), sctrl_id)
        self.assertEqual(model.geometry_cache_version, cache_ver)

        res_prune = model.prune_gaussians(prune_mask=torch.zeros(6, dtype=torch.bool, device=self.device))
        self.assertTrue(res_prune["is_noop"])
        self.assertEqual(id(model._xyz), xyz_id)
        model.validate_dynamic_state(check_optimizer=True)

    def test_e_prune_all_protection(self) -> None:
        model = self._build_model(num_points=5, seed=105)
        run_synthetic_adam_steps(model, num_steps=2)
        before = snapshot_per_gaussian_state(model)

        all_drop_keep = torch.zeros(5, dtype=torch.bool, device=self.device)
        with self.assertRaisesRegex(ValueError, "empty or under-minimum"):
            model.prune_gaussians(keep_mask=all_drop_keep)

        # Verify model remained completely untouched after rejection
        self.assertEqual(model.num_gaussians, 5)
        self.assertTrue(torch.equal(model._xyz, before["xyz"]))
        self.assertTrue(torch.equal(model.gaussian_id, before["gaussian_id"]))
        model.validate_dynamic_state(check_optimizer=True)

        # Now test explicit engineering fallback guard
        model.opacity_count.copy_(torch.full((5, 1), 10, dtype=torch.int64, device=self.device))
        model.opacity_accum.copy_(torch.tensor([[0.1], [0.9], [0.2], [0.05], [0.4]], dtype=torch.float32, device=self.device))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = model.prune_gaussians(
                prune_mask=torch.ones(5, dtype=torch.bool, device=self.device),
                min_num_gaussians=1,
                allow_empty_fallback=True,
            )
        self.assertTrue(res["fallback_triggered"])
        self.assertEqual(model.num_gaussians, 1)
        self.assertTrue(torch.equal(model.gaussian_id, torch.tensor([1], dtype=torch.int64, device=self.device)))
        self.assertTrue(any("Engineering safety guard" in str(w.message) for w in caught))
        model.validate_dynamic_state(check_optimizer=True)

    def test_f_mutate_before_first_optimizer_step(self) -> None:
        model = self._build_model(num_points=5, seed=106, setup_opt=True)
        self.assertEqual(len(model.optimizer.state), 0)

        model.append_gaussians(
            torch.randn((3, 3), dtype=torch.float32, device=self.device),
            torch.randn((3, 8), dtype=torch.float32, device=self.device),
            torch.zeros((3, 3), dtype=torch.float32, device=self.device),
        )
        self.assertEqual(model.num_gaussians, 8)
        self.assertEqual(len(model.optimizer.state), 0)
        model.validate_dynamic_state(check_optimizer=True)

        keep_mask = torch.tensor([True, False, True, True, False, True, True, False], dtype=torch.bool, device=self.device)
        model.prune_gaussians(keep_mask=keep_mask)
        self.assertEqual(model.num_gaussians, 5)
        self.assertEqual(len(model.optimizer.state), 0)
        model.validate_dynamic_state(check_optimizer=True)

        # First optimizer.step() after pre-step mutations must initialize state cleanly with N=5
        run_synthetic_adam_steps(model, num_steps=2, start_iter=1)
        model.validate_dynamic_state(check_optimizer=True)
        self.assertEqual(tuple(model.optimizer.state[model._xyz]["exp_avg"].shape), (5, 3))

    def test_g_multi_round_append_prune_and_memory(self) -> None:
        model = self._build_model(num_points=32, seed=107)
        run_synthetic_adam_steps(model, num_steps=2, start_iter=1)

        if self.device == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            mem_baseline = torch.cuda.memory_allocated()

        for rnd in range(10):
            # Append 8
            model.append_gaussians(
                torch.randn((8, 3), dtype=torch.float32, device=self.device),
                torch.randn((8, 8), dtype=torch.float32, device=self.device),
                torch.full((8, 3), -1.0, dtype=torch.float32, device=self.device),
            )
            self.assertEqual(model.num_gaussians, 40)
            run_synthetic_adam_steps(model, num_steps=1, start_iter=10 + rnd * 2)

            # Prune 8
            keep = torch.ones(model.num_gaussians, dtype=torch.bool, device=self.device)
            keep[:8] = False
            model.prune_gaussians(keep_mask=keep)
            self.assertEqual(model.num_gaussians, 32)
            run_synthetic_adam_steps(model, num_steps=1, start_iter=11 + rnd * 2)

            # Verify no stale gradients or stale optimizer.state entries
            for p in model.parameters():
                self.assertIsNone(p.grad)
            self.assertLessEqual(len(model.optimizer.state), 33)
            model.validate_dynamic_state(check_optimizer=True)

        self.assertEqual(model.next_gaussian_id, 32 + 10 * 8)
        if self.device == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            mem_after = torch.cuda.memory_allocated()
            # Equal-sized cycles should not accumulate leaked tensors (allow small allocator rounding)
            self.assertLess(mem_after - mem_baseline, 512 * 1024)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for render_smol test")
    def test_h_continue_training_after_mutation_with_renderer(self) -> None:
        cam = make_camera(device=self.device)
        bg = torch.zeros(3, dtype=torch.float32, device=self.device)
        gt = cam.original_image.cuda()

        for pe_mode in ("none", "octree"):
            model = SmolGaussianModel(feat_dim=8, positional_encoding=pe_mode, aabb_update_mode="dynamic", device=self.device)
            gen = torch.Generator(device=self.device).manual_seed(108)
            model.create_from_pcd(make_synthetic_pcd(24, seed=108, scale=0.8), spatial_lr_scale=1.0, generator=gen)
            model.training_setup(self.opt_args)

            # Train 2 steps before mutation
            for step in range(1, 3):
                model.update_learning_rate(step)
                pkg = render_smol(cam, model, self.pipe_args, bg, use_prefilter=False)
                loss = 0.8 * l1_loss(pkg["render"], gt) + 0.2 * (1.0 - ssim(pkg["render"], gt))
                loss.backward()
                model.optimizer.step()
                model.optimizer.zero_grad(set_to_none=True)

            # Append Gaussians deliberately OUTSIDE the prior AABB
            old_aabb_max = model.aabb.xyz_max.detach().clone()
            out_xyz = torch.tensor(
                [[5.0, 4.5, -0.5], [-4.5, -5.0, 0.5], [0.2, 0.3, 0.1]],
                dtype=torch.float32,
                device=self.device,
            )
            model.append_gaussians(
                out_xyz,
                torch.randn((3, 8), dtype=torch.float32, device=self.device) * 0.01,
                torch.full((3, 3), -1.5, dtype=torch.float32, device=self.device),
            )
            self.assertEqual(model.num_gaussians, 27)
            self.assertTrue(bool((model.aabb.xyz_max >= out_xyz.amax(dim=0)).all().item()))
            self.assertTrue(bool((model.aabb.xyz_max > old_aabb_max).any().item()))

            # Prune 4 initial Gaussians
            keep = torch.ones(27, dtype=torch.bool, device=self.device)
            keep[:4] = False
            model.prune_gaussians(keep_mask=keep)
            self.assertEqual(model.num_gaussians, 23)
            xyz_snapshot = model._xyz.detach().clone()

            # Continue training for 3 steps after mutation
            for step in range(3, 6):
                model.update_learning_rate(step)
                pkg = render_smol(cam, model, self.pipe_args, bg, use_prefilter=False)
                loss = 0.8 * l1_loss(pkg["render"], gt) + 0.2 * (1.0 - ssim(pkg["render"], gt))
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                self.assertIsNotNone(model._xyz.grad)
                self.assertTrue(torch.isfinite(model._xyz.grad).all().item())
                self.assertGreater(model._xyz.grad.norm().item(), 0.0)
                if pe_mode == "octree":
                    oct_grads = [p.grad.norm().item() for p in model.mlp_oct.parameters() if p.grad is not None]
                    self.assertGreater(sum(oct_grads), 0.0)
                model.optimizer.step()
                model.optimizer.zero_grad(set_to_none=True)

            self.assertFalse(torch.allclose(model._xyz.detach(), xyz_snapshot))
            model.validate_dynamic_state(check_optimizer=True)

    def test_i_unique_id_index_consistency(self) -> None:
        model = self._build_model(num_points=6, seed=109)
        run_synthetic_adam_steps(model, num_steps=2, start_iter=1)

        # Assign unique values per initial ID 0..5
        for idx in range(6):
            model.grad_accum[idx, 0] = float(idx + 100)
            model.opacity_count[idx, 0] = idx + 10

        # Track ground-truth values keyed by gaussian_id
        expected_by_id = {}
        for row in range(6):
            gid = int(model.gaussian_id[row].item())
            expected_by_id[gid] = {
                "xyz": model._xyz[row].detach().clone(),
                "grad_accum": model.grad_accum[row].detach().clone(),
                "opacity_count": model.opacity_count[row].detach().clone(),
                "exp_avg": model.optimizer.state[model._xyz]["exp_avg"][row].detach().clone(),
            }

        # Prune IDs 1 and 4
        keep1 = torch.tensor([True, False, True, True, False, True], dtype=torch.bool, device=self.device)
        model.prune_gaussians(keep_mask=keep1)
        del expected_by_id[1]
        del expected_by_id[4]

        # Append 2 with custom metadata
        meta = {
            "grad_accum": torch.tensor([[200.0], [201.0]], dtype=torch.float32, device=self.device),
            "opacity_count": torch.tensor([[50], [51]], dtype=torch.int64, device=self.device),
        }
        new_xyz = torch.randn((2, 3), dtype=torch.float32, device=self.device)
        res_app = model.append_gaussians(
            new_xyz,
            torch.randn((2, 8), dtype=torch.float32, device=self.device),
            torch.zeros((2, 3), dtype=torch.float32, device=self.device),
            metadata=meta,
        )
        new_ids = res_app["new_gaussian_ids"].tolist()
        self.assertEqual(new_ids, [6, 7])
        for i, gid in enumerate(new_ids):
            expected_by_id[gid] = {
                "xyz": new_xyz[i].detach().clone(),
                "grad_accum": meta["grad_accum"][i].detach().clone(),
                "opacity_count": meta["opacity_count"][i].detach().clone(),
                "exp_avg": torch.zeros(3, dtype=torch.float32, device=self.device),
            }

        # Prune ID 0
        row_of_0 = int(model.get_row_indices_by_ids([0]).item())
        prune_mask2 = torch.zeros(model.num_gaussians, dtype=torch.bool, device=self.device)
        prune_mask2[row_of_0] = True
        model.prune_gaussians(prune_mask=prune_mask2)
        del expected_by_id[0]

        id_map = model.get_gaussian_id_to_row_map()
        self.assertEqual(set(id_map.keys()), set(expected_by_id.keys()))
        rows_tensor = model.get_row_indices_by_ids(list(expected_by_id.keys()))
        for gid, row in zip(expected_by_id.keys(), rows_tensor.tolist()):
            self.assertEqual(id_map[gid], row)
            self.assertTrue(torch.equal(model._xyz[row], expected_by_id[gid]["xyz"]))
            self.assertTrue(torch.equal(model.grad_accum[row], expected_by_id[gid]["grad_accum"]))
            self.assertTrue(torch.equal(model.opacity_count[row], expected_by_id[gid]["opacity_count"]))
            self.assertTrue(torch.equal(model.optimizer.state[model._xyz]["exp_avg"][row], expected_by_id[gid]["exp_avg"]))

    def test_j_shared_mlp_weights_and_adam_untouched(self) -> None:
        model = self._build_model(num_points=10, seed=110)
        run_synthetic_adam_steps(model, num_steps=3, start_iter=1)
        mlp_before = snapshot_mlp_state(model)

        model.append_gaussians(
            torch.randn((4, 3), dtype=torch.float32, device=self.device),
            torch.randn((4, 8), dtype=torch.float32, device=self.device),
            torch.zeros((4, 3), dtype=torch.float32, device=self.device),
        )
        keep = torch.ones(14, dtype=torch.bool, device=self.device)
        keep[::3] = False
        model.prune_gaussians(keep_mask=keep)

        mlp_after = snapshot_mlp_state(model)
        for mlp_name in SmolGaussianModel.MLP_ATTR_NAMES:
            self.assertEqual(mlp_before[mlp_name]["param_ids"], mlp_after[mlp_name]["param_ids"])
            for w_b, w_a in zip(mlp_before[mlp_name]["weights"], mlp_after[mlp_name]["weights"]):
                self.assertTrue(torch.equal(w_b, w_a))
            for st_b, st_a in zip(mlp_before[mlp_name]["adam"], mlp_after[mlp_name]["adam"]):
                if st_b is None:
                    self.assertIsNone(st_a)
                else:
                    self.assertEqual(set(st_b.keys()), set(st_a.keys()))
                    for k in st_b:
                        if torch.is_tensor(st_b[k]):
                            self.assertTrue(torch.equal(st_b[k], st_a[k]))
                        else:
                            self.assertEqual(st_b[k], st_a[k])

    def test_k_atomicity_amsgrad_and_checkpoint_roundtrip(self) -> None:
        # 1. Atomicity on invalid append input
        model = self._build_model(num_points=5, seed=111)
        run_synthetic_adam_steps(model, num_steps=2)
        before = snapshot_per_gaussian_state(model)
        bad_feat = torch.randn((2, 8), dtype=torch.float32, device=self.device)
        bad_feat[1, 3] = float("nan")
        with self.assertRaises(ValueError):
            model.append_gaussians(
                torch.randn((2, 3), dtype=torch.float32, device=self.device),
                bad_feat,
                torch.zeros((2, 3), dtype=torch.float32, device=self.device),
            )
        self.assertEqual(model.num_gaussians, 5)
        self.assertEqual(model.next_gaussian_id, 5)
        self.assertTrue(torch.equal(model._feature, before["feature"]))
        model.validate_dynamic_state(check_optimizer=True)

        # 2. AMSGrad max_exp_avg_sq migration
        model_ams = self._build_model(num_points=5, seed=112, setup_opt=False)
        model_ams.training_setup(self.opt_args)
        # Rebuild optimizer with amsgrad=True (strip inherited group 'amsgrad': False)
        param_groups = [
            {"params": g["params"], "lr": g["lr"], "name": g["name"]}
            for g in model_ams.optimizer.param_groups
        ]
        model_ams.optimizer = torch.optim.Adam(param_groups, lr=0.0, eps=1e-15, amsgrad=True)
        run_synthetic_adam_steps(model_ams, num_steps=2)
        self.assertIn("max_exp_avg_sq", model_ams.optimizer.state[model_ams._xyz])

        model_ams.append_gaussians(
            torch.ones((2, 3), dtype=torch.float32, device=self.device),
            torch.ones((2, 8), dtype=torch.float32, device=self.device),
            torch.zeros((2, 3), dtype=torch.float32, device=self.device),
        )
        max_sq_after_cat = model_ams.optimizer.state[model_ams._xyz]["max_exp_avg_sq"]
        self.assertEqual(tuple(max_sq_after_cat.shape), (7, 3))
        self.assertTrue(torch.equal(max_sq_after_cat[5:], torch.zeros((2, 3), dtype=torch.float32, device=self.device)))
        keep_ams = torch.tensor([True, False, True, True, False, True, True], dtype=torch.bool, device=self.device)
        model_ams.prune_gaussians(keep_mask=keep_ams)
        self.assertEqual(tuple(model_ams.optimizer.state[model_ams._xyz]["max_exp_avg_sq"].shape), (5, 3))
        model_ams.validate_dynamic_state(check_optimizer=True)

        # 3. Dynamic checkpoint capture / restore with adc_state
        model.grad_accum.fill_(0.75)
        model.observation_steps.copy_(torch.arange(1, 6, device=self.device, dtype=torch.int64).unsqueeze(1))
        model.append_gaussians(
            torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32, device=self.device),
            torch.zeros((1, 8), dtype=torch.float32, device=self.device),
            torch.zeros((1, 3), dtype=torch.float32, device=self.device),
        )
        model.prune_gaussians(keep_mask=torch.tensor([False, True, True, False, True, True], dtype=torch.bool, device=self.device))

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "dynamic_ckpt.pth")
            model.save_checkpoint(ckpt_path, iteration=55)

            restored = SmolGaussianModel(feat_dim=8, device=self.device)
            restored_iter = restored.load_checkpoint(ckpt_path)
            self.assertEqual(restored_iter, 55)
            self.assertEqual(restored.num_gaussians, model.num_gaussians)
            self.assertEqual(restored.next_gaussian_id, model.next_gaussian_id)
            self.assertTrue(torch.equal(restored.gaussian_id, model.gaussian_id))
            for buf_name, _, _ in SmolGaussianModel.ADC_BUFFER_SPECS:
                self.assertTrue(torch.equal(getattr(restored, buf_name), getattr(model, buf_name)))
            restored.validate_dynamic_state(check_optimizer=True)

            # Continue training on restored dynamic model
            run_synthetic_adam_steps(restored, num_steps=2, start_iter=56)
            restored.validate_dynamic_state(check_optimizer=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
