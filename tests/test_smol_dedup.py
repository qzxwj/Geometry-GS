import os
import sys
import unittest
from argparse import ArgumentParser

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import OptimizationParams
from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_dedup import analyze_voxel_conflicts, deduplicate_voxels
from utils.smol_geometry import SmolAABB, compute_aabb, dequantize_xyz, morton_encode, quantize_xyz


def _available_devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


def _make_id_encoded_model(points: np.ndarray, depth: int, device: str) -> SmolGaussianModel:
    """Create a SmolGaussianModel where each Gaussian's feature and scaling_controller uniquely encode its original ID."""
    n = points.shape[0]
    pcd = BasicPointCloud(
        points=points.astype(np.float32),
        colors=np.zeros_like(points, dtype=np.float32),
        normals=np.zeros_like(points, dtype=np.float32),
    )
    model = SmolGaussianModel(feat_dim=8, octree_depth=depth, positional_encoding="octree", device=device)
    model.create_from_pcd(pcd, spatial_lr_scale=1.0)
    with torch.no_grad():
        ids = torch.arange(n, dtype=torch.float32, device=device)
        for col in range(8):
            model._feature[:, col] = ids * 10.0 + float(col)
        model._scaling_controller[:, 0] = torch.log(ids + 1.0)
        model._scaling_controller[:, 1] = torch.log(ids + 2.5)
        model._scaling_controller[:, 2] = torch.log(ids + 5.0)
    return model


class TestSmolDeduplication(unittest.TestCase):
    def test_attribute_index_synchronization_and_determinism(self):
        """Task 6: Synthetic Gaussians with unique IDs in _feature and _scaling_controller; verify zero misalignment."""
        for dev in _available_devices():
            # AABB [0, 8]^3 with R=2 -> voxel_size = 2.0
            # Voxel centers: (1,1,1), (3,1,1), (5,5,5), (7,7,7)
            pts = np.array(
                [
                    [0.0, 0.0, 0.0],   # id=0 -> voxel [0,0,0], center [1,1,1], dist2=3.0
                    [0.9, 1.0, 1.0],   # id=1 -> voxel [0,0,0], center [1,1,1], dist2=0.01 (nearest!)
                    [5.1, 5.1, 5.1],   # id=2 -> voxel [2,2,2], center [5,5,5] (unique)
                    [1.8, 1.8, 1.8],   # id=3 -> voxel [0,0,0], center [1,1,1], dist2=1.92
                    [8.0, 8.0, 8.0],   # id=4 -> voxel [3,3,3], center [7,7,7] (max boundary, unique)
                    [2.2, 0.5, 0.5],   # id=5 -> voxel [1,0,0], center [3,1,1], dist2=1.14
                    [3.0, 1.0, 1.0],   # id=6 -> voxel [1,0,0], center [3,1,1], dist2=0.00 (exact center!)
                ],
                dtype=np.float32,
            )
            model = _make_id_encoded_model(pts, depth=2, device=dev)

            for policy, expected_kept_set in (("first", {0, 2, 4, 5}), ("nearest_center", {1, 2, 4, 6})):
                snap1 = model.create_geometry_snapshot(depth=2, policy=policy)
                snap2 = model.create_geometry_snapshot(depth=2, policy=policy)

                self.assertEqual(snap1.dedup_result.stats.num_original, 7)
                self.assertEqual(snap1.dedup_result.stats.num_unique_voxels, 4)
                self.assertEqual(snap1.dedup_result.stats.num_duplicate_gaussians, 3)
                self.assertEqual(snap1.dedup_result.stats.max_collision_count, 3)
                self.assertEqual(snap1.dedup_result.stats.voxel_occupancy_histogram, {1: 2, 2: 1, 3: 1})

                # Repeatability check
                self.assertTrue(torch.equal(snap1.morton_codes, snap2.morton_codes))
                self.assertTrue(torch.equal(snap1.dedup_result.sorted_keep_indices, snap2.dedup_result.sorted_keep_indices))
                self.assertTrue(torch.equal(snap1.abstract_feature, snap2.abstract_feature))

                # Strictly unique and ascending Morton codes
                self.assertTrue(torch.all(snap1.morton_codes[1:] > snap1.morton_codes[:-1]).item())
                self.assertEqual(set(snap1.dedup_result.keep_indices.tolist()), expected_kept_set)

                # Verify zero attribute misalignment: XYZ, feature, and scaling_controller all match the exact same orig_id
                sorted_ids = snap1.dedup_result.sorted_keep_indices
                self.assertTrue(
                    torch.equal(
                        snap1.dedup_result.keep_indices[snap1.dedup_result.keep_to_sorted_perm],
                        sorted_ids,
                    )
                )
                for u, orig_id in enumerate(sorted_ids.tolist()):
                    expected_feat = torch.tensor(
                        [orig_id * 10.0 + float(c) for c in range(8)], dtype=torch.float32, device=dev
                    )
                    self.assertTrue(torch.allclose(snap1.abstract_feature[u], expected_feat, atol=0.0, rtol=0.0))

                    expected_scale_raw = torch.log(
                        torch.tensor([orig_id + 1.0, orig_id + 2.5, orig_id + 5.0], dtype=torch.float32, device=dev)
                    )
                    self.assertTrue(torch.allclose(snap1.scaling_controller_raw[u], expected_scale_raw, atol=1e-6))
                    self.assertTrue(
                        torch.allclose(snap1.scaling_controller[u], torch.exp(expected_scale_raw), atol=1e-6)
                    )

                    # Check quantized_xyz matches dequantized voxel of original model._xyz[orig_id]
                    q_orig = quantize_xyz(model._xyz[orig_id : orig_id + 1], snap1.aabb, depth=2)
                    self.assertTrue(torch.equal(snap1.voxel_indices[u : u + 1], q_orig))
                    self.assertTrue(
                        torch.allclose(snap1.quantized_xyz[u : u + 1], dequantize_xyz(q_orig, snap1.aabb, depth=2))
                    )

                # Check inverse mapping: original_to_voxel_mapping maps every original Gaussian to its unique Morton code
                all_morton = morton_encode(quantize_xyz(model._xyz, snap1.aabb, depth=2), depth=2)
                self.assertTrue(
                    torch.equal(
                        snap1.morton_codes[snap1.dedup_result.original_to_voxel_mapping],
                        all_morton,
                    )
                )

    def test_original_model_and_optimizer_immutability(self):
        """Task 5: Building snapshot leaves _xyz, _feature, _scaling_controller, N, MLPs, and Adam state bit-exact."""
        for dev in _available_devices():
            rng = np.random.default_rng(9)
            pts = rng.uniform(-2.0, 2.0, size=(32, 3)).astype(np.float32)
            # Force collisions
            pts[:5] = np.array([0.1, 0.2, 0.3], dtype=np.float32)
            model = _make_id_encoded_model(pts, depth=16, device=dev)

            opt_parser = ArgumentParser()
            opt_args = OptimizationParams(opt_parser).extract(opt_parser.parse_args([]))
            model.training_setup(opt_args)

            # Populate Adam exp_avg, exp_avg_sq, and step
            for step in (1, 2):
                model.update_learning_rate(step)
                code = model.compute_octree_positional_code()
                oct_emb = model.mlp_oct(code)
                loss = model._xyz.pow(2).sum() + model._feature.pow(2).sum() + model._scaling_controller.pow(2).sum() + oct_emb.pow(2).sum()
                loss.backward()
                model.optimizer.step()
                model.optimizer.zero_grad(set_to_none=True)

            xyz_snap = model._xyz.detach().clone()
            feat_snap = model._feature.detach().clone()
            scale_snap = model._scaling_controller.detach().clone()
            mlp_snap = {
                name: [p.detach().clone() for p in getattr(model, name).parameters()]
                for name in SmolGaussianModel.MLP_ATTR_NAMES
            }
            adam_snap = {
                id(p): {
                    "exp_avg": st["exp_avg"].detach().clone(),
                    "exp_avg_sq": st["exp_avg_sq"].detach().clone(),
                    "step": float(st["step"]),
                }
                for p, st in model.optimizer.state.items()
            }

            snap = model.create_geometry_snapshot(depth=16, policy="nearest_center")
            self.assertLess(snap.dedup_result.stats.num_unique_voxels, 32)
            self.assertEqual(model.num_gaussians, 32)
            self.assertTrue(torch.equal(model._xyz.detach(), xyz_snap))
            self.assertTrue(torch.equal(model._feature.detach(), feat_snap))
            self.assertTrue(torch.equal(model._scaling_controller.detach(), scale_snap))
            for name, params_before in mlp_snap.items():
                for p_b, p_a in zip(params_before, getattr(model, name).parameters()):
                    self.assertTrue(torch.equal(p_b, p_a.detach()))
            for p, st in model.optimizer.state.items():
                self.assertTrue(torch.equal(st["exp_avg"], adam_snap[id(p)]["exp_avg"]))
                self.assertTrue(torch.equal(st["exp_avg_sq"], adam_snap[id(p)]["exp_avg_sq"]))
                self.assertEqual(float(st["step"]), adam_snap[id(p)]["step"])

    def test_edge_cases_permutation_and_cpu_gpu_consistency(self):
        """Task 7: No duplicates, all in one voxel, identical coords, equidistant ties, permutation sensitivity, invalid inputs, CPU/GPU."""
        for dev in _available_devices():
            # 1. No duplicates
            pts_uniq = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], dtype=np.float32)
            res_uniq = deduplicate_voxels(torch.tensor(pts_uniq, device=dev), depth=16, policy="first")
            self.assertEqual(res_uniq.stats.num_original, 4)
            self.assertEqual(res_uniq.stats.num_unique_voxels, 4)
            self.assertEqual(res_uniq.stats.num_duplicate_gaussians, 0)
            self.assertEqual(res_uniq.stats.collision_ratio, 0.0)
            self.assertEqual(res_uniq.stats.max_collision_count, 1)
            self.assertEqual(res_uniq.removed_indices.numel(), 0)

            # 2. All Gaussians in same voxel (single coordinate repeated / identical)
            pts_same = np.tile(np.array([[1.25, -3.5, 7.75]], dtype=np.float32), (10, 1))
            res_same = deduplicate_voxels(torch.tensor(pts_same, device=dev), depth=16, policy="nearest_center")
            self.assertEqual(res_same.stats.num_unique_voxels, 1)
            self.assertEqual(res_same.stats.num_duplicate_gaussians, 9)
            self.assertEqual(res_same.stats.max_collision_count, 10)
            self.assertEqual(res_same.keep_indices.tolist(), [0])
            self.assertEqual(res_same.removed_indices.tolist(), list(range(1, 10)))

            # 3. Equidistant tie-breaking in 'nearest_center'
            # AABB [0,0,0]..[4,4,4], R=1 -> voxel [0,0,0] has center [1,1,1]
            # Points [0.5, 1.0, 1.0] (dist=0.5) and [1.5, 1.0, 1.0] (dist=0.5) are equidistant from [1,1,1]
            aabb_tie = SmolAABB(
                xyz_min=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=dev),
                xyz_max=torch.tensor([4.0, 4.0, 4.0], dtype=torch.float32, device=dev),
                depth=1,
            )
            pts_tie = torch.tensor(
                [
                    [0.5, 1.0, 1.0],  # id=0, dist2=0.25
                    [1.5, 1.0, 1.0],  # id=1, dist2=0.25 (exact tie!)
                    [3.0, 3.0, 3.0],  # id=2, voxel [1,1,1]
                ],
                dtype=torch.float32,
                device=dev,
            )
            res_tie = deduplicate_voxels(pts_tie, aabb=aabb_tie, depth=1, policy="nearest_center")
            self.assertEqual(res_tie.keep_indices.tolist(), [0, 2])

            # 4. Input permutation sensitivity analysis
            # With unique distances to center:
            pts_perm_base = torch.tensor(
                [
                    [0.1, 0.1, 0.1],   # orig 0: far from [1,1,1]
                    [1.0, 1.0, 1.05],  # orig 1: nearest to [1,1,1]
                    [3.0, 3.0, 3.0],   # orig 2: unique in [1,1,1]
                ],
                dtype=torch.float32,
                device=dev,
            )
            perm = torch.tensor([2, 0, 1], dtype=torch.int64, device=dev)
            pts_permuted = pts_perm_base[perm]

            # 'first' IS permutation-sensitive (kept physical point changes from orig 0 to orig 0-after-perm=2? wait: inside voxel [0,0,0], orig 0 vs orig 1 keep order swaps)
            r_first_a = deduplicate_voxels(pts_perm_base, aabb=aabb_tie, depth=1, policy="first")
            r_first_b = deduplicate_voxels(pts_permuted, aabb=aabb_tie, depth=1, policy="first")
            kept_phys_a_first = pts_perm_base[r_first_a.sorted_keep_indices]
            kept_phys_b_first = pts_permuted[r_first_b.sorted_keep_indices]
            # Wait: orig 0 ([0.1,0.1,0.1]) came before orig 1 ([1.0,1.0,1.05]) in both [0,1] and [2,0,1]!
            # Test swap where 1 comes before 0:
            perm_swap = torch.tensor([1, 0, 2], dtype=torch.int64, device=dev)
            pts_swapped = pts_perm_base[perm_swap]
            r_first_swap = deduplicate_voxels(pts_swapped, aabb=aabb_tie, depth=1, policy="first")
            kept_phys_swap_first = pts_swapped[r_first_swap.sorted_keep_indices]
            self.assertFalse(torch.allclose(kept_phys_a_first, kept_phys_swap_first))  # 'first' is order-sensitive!

            # 'nearest_center' IS permutation-invariant when center distances are distinct
            r_near_a = deduplicate_voxels(pts_perm_base, aabb=aabb_tie, depth=1, policy="nearest_center")
            r_near_swap = deduplicate_voxels(pts_swapped, aabb=aabb_tie, depth=1, policy="nearest_center")
            self.assertTrue(
                torch.allclose(
                    pts_perm_base[r_near_a.sorted_keep_indices],
                    pts_swapped[r_near_swap.sorted_keep_indices],
                )
            )

        # 5. Invalid inputs
        with self.assertRaises(ValueError):
            deduplicate_voxels(torch.empty((0, 3), dtype=torch.float32), depth=16)
        with self.assertRaises(ValueError):
            deduplicate_voxels(torch.zeros((4, 3), dtype=torch.float32), depth=16, policy="unknown")
        with self.assertRaises(ValueError):
            analyze_voxel_conflicts(torch.tensor([[0.0, float("nan"), 1.0]], dtype=torch.float32), depth=16)
        with self.assertRaises(ValueError):
            deduplicate_voxels(torch.zeros((2, 3), dtype=torch.float32), depth=21)

        # 6. CPU vs GPU exact consistency across depths
        if torch.cuda.is_available():
            gen = torch.Generator(device="cpu").manual_seed(33)
            pts_cpu = torch.rand((512, 3), generator=gen, dtype=torch.float32) * 10.0
            # Inject controlled duplicates
            pts_cpu[:64] = pts_cpu[64:128] + 1e-4
            pts_gpu = pts_cpu.cuda()
            for r in (2, 14, 16, 18):
                for pol in ("first", "nearest_center"):
                    rc = deduplicate_voxels(pts_cpu, depth=r, policy=pol)
                    rg = deduplicate_voxels(pts_gpu, depth=r, policy=pol)
                    self.assertTrue(torch.equal(rc.keep_indices, rg.keep_indices.cpu()))
                    self.assertTrue(torch.equal(rc.sorted_keep_indices, rg.sorted_keep_indices.cpu()))
                    self.assertTrue(torch.equal(rc.unique_morton_codes, rg.unique_morton_codes.cpu()))
                    self.assertTrue(torch.equal(rc.original_to_voxel_mapping, rg.original_to_voxel_mapping.cpu()))


if __name__ == "__main__":
    unittest.main()
