import math
import os
import sys
import tempfile
import unittest
from argparse import ArgumentParser

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer.smol_renderer import render_smol
from scene.cameras import Camera
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_geometry import (
    SmolAABB,
    binary_to_morton,
    morton_decode,
    morton_encode,
    morton_to_binary,
    morton_to_octree_path,
)


def _available_devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


def _make_camera(
    width: int = 96,
    height: int = 96,
    fov_deg: float = 60.0,
    t_vec: np.ndarray = None,
    R_mat: np.ndarray = None,
    gt_image: torch.Tensor = None,
) -> Camera:
    if t_vec is None:
        t_vec = np.array([0.0, 0.0, 4.0], dtype=np.float32)
    if R_mat is None:
        R_mat = np.eye(3, dtype=np.float32)
    if gt_image is None:
        gt_image = torch.full((3, height, width), 0.5, dtype=torch.float32)
    fov_rad = math.radians(fov_deg)
    return Camera(
        colmap_id=0,
        R=R_mat.astype(np.float32),
        T=t_vec.astype(np.float32),
        FoVx=fov_rad,
        FoVy=fov_rad,
        image=gt_image,
        gt_alpha_mask=None,
        image_name="synth_view",
        uid=0,
        data_device="cuda",
    )


def _make_pcd(points: np.ndarray, seed: int = 0) -> BasicPointCloud:
    rng = np.random.default_rng(seed)
    pts = points.astype(np.float32)
    cols = rng.uniform(0.1, 0.9, size=pts.shape).astype(np.float32)
    norms = np.zeros_like(pts, dtype=np.float32)
    return BasicPointCloud(points=pts, colors=cols, normals=norms)


class TestMortonCodeAndBinaryPE(unittest.TestCase):
    def test_manual_reference_r1_exhaustive_and_r3_example(self):
        """Task 2: Exhaustive R=1 child_id check and R=3 q=[5,3,6] -> path=[5,3,6], bits=[1,0,1,0,1,1,1,1,0], code=350."""
        for dev in _available_devices():
            # R=1: all 8 combinations of (x_bit, y_bit, z_bit)
            q_r1 = torch.tensor(
                [
                    [0, 0, 0],
                    [0, 0, 1],
                    [0, 1, 0],
                    [0, 1, 1],
                    [1, 0, 0],
                    [1, 0, 1],
                    [1, 1, 0],
                    [1, 1, 1],
                ],
                dtype=torch.int64,
                device=dev,
            )
            expected_codes_r1 = 4 * q_r1[:, 0] + 2 * q_r1[:, 1] + q_r1[:, 2]
            codes_r1 = morton_encode(q_r1, depth=1)
            self.assertEqual(codes_r1.dtype, torch.int64)
            self.assertTrue(torch.equal(codes_r1, expected_codes_r1))

            bits_r1 = morton_to_binary(codes_r1, depth=1)
            self.assertTrue(torch.equal(bits_r1, q_r1.to(torch.float32)))
            self.assertTrue(torch.equal(morton_decode(codes_r1, depth=1), q_r1))
            self.assertTrue(torch.equal(binary_to_morton(bits_r1, depth=1), codes_r1))

            # R=3: q = [5, 3, 6]
            q_r3 = torch.tensor([[5, 3, 6]], dtype=torch.int64, device=dev)
            code_r3 = morton_encode(q_r3, depth=3)
            self.assertEqual(int(code_r3.item()), 350)

            path_r3 = morton_to_octree_path(code_r3, depth=3)
            self.assertEqual(path_r3[0].tolist(), [5, 3, 6])

            bits_r3 = morton_to_binary(code_r3, depth=3)
            expected_bits_r3 = torch.tensor(
                [[1, 0, 1, 0, 1, 1, 1, 1, 0]], dtype=torch.float32, device=dev
            )
            self.assertEqual(tuple(bits_r3.shape), (1, 9))
            self.assertTrue(torch.equal(bits_r3, expected_bits_r3))
            self.assertTrue(torch.equal(morton_decode(code_r3, depth=3), q_r3))
            self.assertTrue(torch.equal(binary_to_morton(bits_r3, depth=3), code_r3))

    def test_edge_coordinates_leading_zeros_and_high_depths(self):
        for dev in _available_devices():
            for r in (1, 2, 16, 18):
                max_idx = (1 << r) - 1
                high_only = 1 << (r - 1)
                q_edges = torch.tensor(
                    [
                        [0, 0, 0],              # all zeros (all leading zeros)
                        [0, 0, 1],              # 3R-1 leading zeros + trailing 1
                        [max_idx, 0, 0],        # x max only
                        [0, max_idx, 0],        # y max only
                        [0, 0, max_idx],        # z max only
                        [max_idx, max_idx, max_idx],  # all max
                        [high_only, 0, high_only],    # high bit set, low bits zero
                    ],
                    dtype=torch.int64,
                    device=dev,
                )
                codes = morton_encode(q_edges, depth=r)
                bits = morton_to_binary(codes, depth=r)
                self.assertEqual(tuple(bits.shape), (7, 3 * r))
                self.assertTrue(torch.all((bits == 0.0) | (bits == 1.0)).item())

                # Check leading zeros preserved for [0, 0, 1]
                self.assertTrue(torch.all(bits[1, :-1] == 0.0).item())
                self.assertEqual(float(bits[1, -1].item()), 1.0)
                # Check [0, 0, 0] all zeros and [max, max, max] all ones
                self.assertTrue(torch.all(bits[0] == 0.0).item())
                self.assertTrue(torch.all(bits[5] == 1.0).item())

                # Check roundtrip
                self.assertTrue(torch.equal(morton_decode(codes, depth=r), q_edges))
                self.assertTrue(torch.equal(binary_to_morton(bits, depth=r), codes))

                # Random coordinates at R=1,2,16,18
                gen = torch.Generator(device="cpu").manual_seed(100 + r)
                q_rand = torch.randint(0, 1 << r, (512, 3), generator=gen, dtype=torch.int64).to(dev)
                c_rand = morton_encode(q_rand, depth=r)
                b_rand = morton_to_binary(c_rand, depth=r)
                self.assertTrue(torch.equal(morton_decode(c_rand, depth=r), q_rand))
                self.assertTrue(torch.equal(binary_to_morton(b_rand, depth=r), c_rand))

    def test_exhaustive_r2_r3_bijection_sorting_and_shared_ancestors(self):
        for r in (2, 3):
            res = 1 << r
            grid = torch.meshgrid(
                torch.arange(res, dtype=torch.int64),
                torch.arange(res, dtype=torch.int64),
                torch.arange(res, dtype=torch.int64),
                indexing="ij",
            )
            q_all = torch.stack([g.reshape(-1) for g in grid], dim=1)
            codes = morton_encode(q_all, depth=r)
            bits = morton_to_binary(codes, depth=r)
            paths = morton_to_octree_path(codes, depth=r)

            # Bijection onto {0, ..., 8^R - 1}
            sorted_codes, order = torch.sort(codes)
            self.assertTrue(torch.equal(sorted_codes, torch.arange(1 << (3 * r), dtype=torch.int64)))

            # Lexicographic path order matches Morton sort order
            sorted_paths = paths[order].tolist()
            self.assertEqual(sorted_paths, sorted(sorted_paths))

            # Shared first k ancestor levels <=> identical first 3*k binary bits
            bits_sorted = bits[order]
            paths_sorted = paths[order]
            for k in range(1, r):
                same_anc = (paths_sorted[:-1, :k] == paths_sorted[1:, :k]).all(dim=1)
                same_prefix_bits = (bits_sorted[:-1, : 3 * k] == bits_sorted[1:, : 3 * k]).all(dim=1)
                self.assertTrue(torch.equal(same_anc, same_prefix_bits))

    def test_cpu_gpu_consistency_and_invalid_inputs(self):
        # Invalid depths and indices
        with self.assertRaises(ValueError):
            morton_encode(torch.zeros((1, 3), dtype=torch.int64), depth=0)
        with self.assertRaises(ValueError):
            morton_encode(torch.zeros((1, 3), dtype=torch.int64), depth=21)
        with self.assertRaises(ValueError):
            morton_encode(torch.tensor([[0, 0, 65536]], dtype=torch.int64), depth=16)
        with self.assertRaises(ValueError):
            morton_encode(torch.tensor([[-1, 0, 0]], dtype=torch.int64), depth=16)
        with self.assertRaises(ValueError):
            morton_encode(torch.zeros((1, 3), dtype=torch.int16), depth=16)
        with self.assertRaises(ValueError):
            morton_decode(torch.tensor([-1], dtype=torch.int64), depth=2)
        with self.assertRaises(ValueError):
            morton_decode(torch.tensor([64], dtype=torch.int64), depth=2)
        with self.assertRaises(ValueError):
            morton_decode(torch.tensor([0.0], dtype=torch.float32), depth=2)
        with self.assertRaises(ValueError):
            binary_to_morton(torch.tensor([[0.0, 2.0, 1.0]], dtype=torch.float32), depth=1)

        if torch.cuda.is_available():
            gen = torch.Generator(device="cpu").manual_seed(77)
            for r in (1, 2, 16, 18):
                q_cpu = torch.randint(0, 1 << r, (1024, 3), generator=gen, dtype=torch.int64)
                q_gpu = q_cpu.cuda()
                c_cpu = morton_encode(q_cpu, depth=r)
                c_gpu = morton_encode(q_gpu, depth=r)
                self.assertTrue(torch.equal(c_cpu, c_gpu.cpu()))
                b_cpu = morton_to_binary(c_cpu, depth=r)
                b_gpu = morton_to_binary(c_gpu, depth=r)
                self.assertTrue(torch.equal(b_cpu, b_gpu.cpu()))
                self.assertTrue(torch.equal(morton_decode(c_cpu, depth=r), morton_decode(c_gpu, depth=r).cpu()))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SmolGaussianModel/Renderer integration tests")
class TestOctreePositionalEncodingIntegration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = "cuda"
        self.bg_color = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        pp = ArgumentParser()
        self.pipe = PipelineParams(pp).extract(pp.parse_args([]))
        op = ArgumentParser()
        self.opt_args = OptimizationParams(op).extract(op.parse_args([]))

    def test_a_single_gaussian_positional_encoding(self):
        """Task 9A: Single Gaussian N=1 positional encoding and rendering."""
        pcd = _make_pcd(np.array([[0.25, -0.5, 0.75]], dtype=np.float32))
        model = SmolGaussianModel(positional_encoding="octree", device=self.device)
        model.create_from_pcd(pcd, spatial_lr_scale=1.0)
        self.assertEqual(model.positional_encoding, "octree")
        self.assertEqual(model.pos_encoding_mode, "octree_code")
        self.assertEqual(model.num_gaussians, 1)

        code = model.compute_octree_positional_code()
        self.assertEqual(tuple(code.shape), (1, 48))
        self.assertFalse(code.requires_grad)
        self.assertTrue(torch.all(code == 0.0).item())

        cam = _make_camera()
        pkg = render_smol(cam, model, self.pipe, self.bg_color, return_debug=True, validate_inputs=True)
        self.assertTrue(pkg["used_mlp_oct"])
        self.assertEqual(pkg["positional_encoding"], "octree")
        self.assertEqual(tuple(pkg["debug"]["octree_embedding"].shape), (1, 8))
        self.assertEqual(tuple(pkg["debug"]["augmented_feature"].shape), (1, 20))
        self.assertEqual(model.num_gaussians, 1)

    def test_b_multi_gaussian_index_consistency_and_c_cross_camera_consistency(self):
        """Task 9B & 9C: Prefilter index consistency and cross-camera global-AABB consistency."""
        # Construct left-side cluster and right-side cluster so two cameras see different subsets
        rng = np.random.default_rng(12)
        left_pts = rng.uniform([-3.5, -0.8, -0.5], [-1.5, 0.8, 0.5], size=(48, 3))
        right_pts = rng.uniform([1.5, -0.8, -0.5], [3.5, 0.8, 0.5], size=(48, 3))
        shared_pts = rng.uniform([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], size=(32, 3))
        pts = np.concatenate([left_pts, shared_pts, right_pts], axis=0)

        model = SmolGaussianModel(positional_encoding="octree", device=self.device)
        model.create_from_pcd(_make_pcd(pts), spatial_lr_scale=1.0)
        with torch.no_grad():
            model._scaling_controller.fill_(-1.5)

        cam_left = _make_camera(fov_deg=45.0, t_vec=np.array([1.8, 0.0, 2.8], dtype=np.float32))
        cam_right = _make_camera(fov_deg=45.0, t_vec=np.array([-1.8, 0.0, 2.8], dtype=np.float32))

        with torch.no_grad():
            out_full_l = render_smol(cam_left, model, self.pipe, self.bg_color, use_prefilter=False, return_debug=True)
            out_pref_l = render_smol(cam_left, model, self.pipe, self.bg_color, use_prefilter=True, return_debug=True)
            out_pref_r = render_smol(cam_right, model, self.pipe, self.bg_color, use_prefilter=True, return_debug=True)

        # Prefilter should produce distinct subsets for left vs right camera
        idx_l = out_pref_l["rendered_to_abstract_idx"]
        idx_r = out_pref_r["rendered_to_abstract_idx"]
        self.assertLess(idx_l.numel(), model.num_gaussians)
        self.assertLess(idx_r.numel(), model.num_gaussians)
        self.assertFalse(torch.equal(out_pref_l["visible_mask"], out_pref_r["visible_mask"]))

        # B: Full vs prefiltered octree_embedding at mapped indices are identical
        emb_full = out_full_l["debug"]["octree_embedding"]
        emb_pref_l = out_pref_l["debug"]["octree_embedding"]
        self.assertTrue(torch.allclose(emb_full[idx_l], emb_pref_l, atol=0.0, rtol=0.0))

        # C: Overlapping visible Gaussians between cam_left and cam_right get identical octree_embedding
        overlap_mask = out_pref_l["visible_mask"] & out_pref_r["visible_mask"]
        overlap_global_idx = torch.nonzero(overlap_mask, as_tuple=False).squeeze(1)
        self.assertGreater(overlap_global_idx.numel(), 0)

        emb_global_from_l = torch.zeros((model.num_gaussians, 8), device=self.device)
        emb_global_from_r = torch.zeros((model.num_gaussians, 8), device=self.device)
        emb_global_from_l[idx_l] = emb_pref_l
        emb_global_from_r[idx_r] = out_pref_r["debug"]["octree_embedding"]
        self.assertTrue(
            torch.equal(
                emb_global_from_l[overlap_global_idx],
                emb_global_from_r[overlap_global_idx],
            )
        )

    def test_d_voxel_boundary_crossing_mode_toggle_and_gradients(self):
        """Task 9D + Tasks 5, 7, 8: Boundary crossing refreshes code, mode toggle preserves xyz/N, gradients & checkpoint."""
        pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [8.0, 8.0, 8.0],
            ],
            dtype=np.float32,
        )
        # Include surrounding random points so middle point crossing doesn't alter global AABB
        rng = np.random.default_rng(5)
        extra = rng.uniform(0.1, 7.9, size=(37, 3)).astype(np.float32)
        all_pts = np.concatenate([pts, extra], axis=0)

        model = SmolGaussianModel(positional_encoding="octree", device=self.device)
        model.create_from_pcd(_make_pcd(all_pts), spatial_lr_scale=1.0)
        with torch.no_grad():
            model._scaling_controller.add_(0.5)
        model.training_setup(self.opt_args)

        code_before = model.compute_octree_positional_code()
        xyz_snapshot = model._xyz.detach().clone()

        # Move point 1 across a coarse voxel boundary (global AABB stays [0, 8]^3)
        with torch.no_grad():
            model._xyz[1] = torch.tensor([5.2, 5.2, 5.2], device=self.device)
        code_after = model.compute_octree_positional_code()
        self.assertFalse(torch.equal(code_before[1], code_after[1]))
        self.assertTrue(torch.equal(code_before[0], code_after[0]))
        self.assertTrue(torch.equal(code_before[2], code_after[2]))

        # Mode toggle 'none' <-> 'octree' preserves N and _xyz
        model.set_positional_encoding("none")
        self.assertEqual(model.positional_encoding, "none")
        self.assertEqual(model.num_gaussians, 40)
        model.set_positional_encoding("octree")
        self.assertEqual(model.positional_encoding, "octree")
        self.assertEqual(model.num_gaussians, 40)
        self.assertFalse(torch.equal(model._xyz.detach(), xyz_snapshot))  # only point 1 moved manually

        # Gradient flow: xyz, feature, scaling_controller, 4 attr MLPs, AND mlp_oct all receive grads & update
        cam = _make_camera(gt_image=torch.full((3, 96, 96), 0.3, dtype=torch.float32))
        model.update_learning_rate(1)
        mlp_oct_before = [p.detach().clone() for p in model.mlp_oct.parameters()]
        xyz_before_step = model._xyz.detach().clone()

        pkg = render_smol(cam, model, self.pipe, self.bg_color, use_prefilter=False)
        gt = cam.original_image.cuda()
        loss = (pkg["render"] - gt).abs().mean()
        loss.backward()

        for g in model.optimizer.param_groups:
            grad_norm = sum(float(p.grad.detach().pow(2).sum().item()) for p in g["params"] if p.grad is not None) ** 0.5
            self.assertGreater(grad_norm, 0.0, f"Group {g['name']} received zero gradient in octree mode")

        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        # Confirm mlp_oct and _xyz actually updated
        oct_changed = any(
            not torch.allclose(p0, p1.detach()) for p0, p1 in zip(mlp_oct_before, model.mlp_oct.parameters())
        )
        self.assertTrue(oct_changed)
        self.assertFalse(torch.allclose(model._xyz.detach(), xyz_before_step))
        self.assertEqual(model.num_gaussians, 40)

        # Checkpoint save & restore preserves depth, positional_encoding, and AABB
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "octree_ckpt.pth")
            model.save_checkpoint(ckpt_path, iteration=7)

            restored = SmolGaussianModel(device=self.device)
            restored_iter = restored.load_checkpoint(ckpt_path)
            self.assertEqual(restored_iter, 7)
            self.assertEqual(restored.octree_depth, 16)
            self.assertEqual(restored.positional_encoding, "octree")
            self.assertIsNotNone(restored.aabb)
            self.assertTrue(torch.equal(restored.aabb.xyz_min, model.aabb.xyz_min))
            self.assertTrue(torch.equal(restored.aabb.xyz_max, model.aabb.xyz_max))
            self.assertTrue(
                torch.equal(
                    restored.compute_octree_positional_code(),
                    model.compute_octree_positional_code(),
                )
            )
            with torch.no_grad():
                r_orig = render_smol(cam, model, self.pipe, self.bg_color)["render"]
                r_rest = render_smol(cam, restored, self.pipe, self.bg_color)["render"]
                self.assertTrue(torch.allclose(r_orig, r_rest, atol=0.0, rtol=0.0))

            # Verify strict depth mismatch rejection
            wrong_depth_model = SmolGaussianModel(octree_depth=14, device=self.device)
            with self.assertRaises(ValueError):
                wrong_depth_model.load_checkpoint(ckpt_path) if False else wrong_depth_model.restore(
                    torch.load(ckpt_path, map_location="cpu"), strict_depth=True
                )
            mlp_path = os.path.join(tmpdir, "oct_mlp.pth")
            model.save_mlp_checkpoints(mlp_path)
            with self.assertRaises(ValueError):
                wrong_depth_model.load_mlp_checkpoints(mlp_path)


if __name__ == "__main__":
    unittest.main()
