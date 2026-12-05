import unittest

import torch

from utils.smol_geometry import (
    SmolAABB,
    SmolGeometryConfig,
    compute_aabb,
    compute_quantization_error_stats,
    dequantize_xyz,
    quantize_xyz,
    validate_geometry_metadata,
)


def _available_devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


class TestSmolGeometry(unittest.TestCase):
    def test_manual_reference_example_r2(self):
        """Task 5: Exact hand-calculated verification on AABB=[0,0,0]..[8,4,2], R=2."""
        for dev in _available_devices():
            aabb = SmolAABB(
                xyz_min=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=dev),
                xyz_max=torch.tensor([8.0, 4.0, 2.0], dtype=torch.float32, device=dev),
                depth=2,
            )
            self.assertTrue(
                torch.allclose(
                    aabb.voxel_size,
                    torch.tensor([2.0, 1.0, 0.5], dtype=torch.float32, device=dev),
                )
            )

            xyz = torch.tensor(
                [
                    [3.2, 1.4, 0.9],   # interior -> [1,1,1], [3, 1.5, 0.75]
                    [8.0, 4.0, 2.0],   # max boundary -> [3,3,3], [7, 3.5, 1.75]
                    [0.0, 0.0, 0.0],   # min boundary -> [0,0,0], [1, 0.5, 0.25]
                    [2.0, 1.0, 0.5],   # exact interface -> [1,1,1], [3, 1.5, 0.75]
                ],
                dtype=torch.float32,
                device=dev,
            )
            xyz_orig = xyz.clone()

            q = quantize_xyz(xyz, aabb, depth=2)
            self.assertEqual(q.dtype, torch.int64)
            self.assertEqual(q.device, xyz.device)
            self.assertTrue(torch.equal(xyz, xyz_orig))

            expected_q = torch.tensor(
                [
                    [1, 1, 1],
                    [3, 3, 3],
                    [0, 0, 0],
                    [1, 1, 1],
                ],
                dtype=torch.int64,
                device=dev,
            )
            self.assertTrue(torch.equal(q, expected_q))

            xyz_hat = dequantize_xyz(q, aabb, depth=2)
            expected_hat = torch.tensor(
                [
                    [3.0, 1.5, 0.75],
                    [7.0, 3.5, 1.75],
                    [1.0, 0.5, 0.25],
                    [3.0, 1.5, 0.75],
                ],
                dtype=torch.float32,
                device=dev,
            )
            self.assertEqual(xyz_hat.dtype, torch.float32)
            self.assertTrue(torch.allclose(xyz_hat, expected_hat, atol=0.0, rtol=0.0))

    def test_config_and_metadata_validation(self):
        cfg16 = SmolGeometryConfig()
        self.assertEqual(cfg16.octree_depth, 16)
        self.assertEqual(cfg16.grid_resolution, 65536)
        self.assertEqual(cfg16.max_voxel_index, 65535)
        self.assertEqual(cfg16.morton_code_dim, 48)

        for r in (1, 2, 14, 15, 16, 17, 18):
            cfg = SmolGeometryConfig(octree_depth=r)
            self.assertEqual(cfg.grid_resolution, 1 << r)
            self.assertEqual(cfg.morton_code_dim, 3 * r)

        for bad_r in (0, -1, 21):
            with self.assertRaises(ValueError):
                SmolGeometryConfig(octree_depth=bad_r)

        aabb = SmolAABB(
            xyz_min=torch.tensor([-1.0, -2.0, -3.0], dtype=torch.float32),
            xyz_max=torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
            depth=16,
        )
        validate_geometry_metadata(aabb, depth=16, config=cfg16, expected_mlp_oct_in_dim=48)

        with self.assertRaises(ValueError):
            validate_geometry_metadata(aabb, depth=15)
        with self.assertRaises(ValueError):
            validate_geometry_metadata(aabb, config=SmolGeometryConfig(octree_depth=14))
        with self.assertRaises(ValueError):
            validate_geometry_metadata(aabb, expected_mlp_oct_in_dim=42)

    def test_anisotropic_bounds_immutability_and_serialization(self):
        for dev in _available_devices():
            xyz = torch.tensor(
                [
                    [-500.0, -10.0, -0.05],
                    [-100.0, -2.0, 0.05],
                    [-250.0, -5.0, 0.0],
                ],
                dtype=torch.float32,
                device=dev,
            )
            xyz_snapshot = xyz.clone()
            aabb = compute_aabb(xyz, depth=16, is_frozen=True)
            self.assertTrue(torch.equal(xyz, xyz_snapshot))

            # Anisotropic extents preserved (not expanded to cube)
            self.assertAlmostEqual(float(aabb.extent[0].item()), 400.0, places=5)
            self.assertAlmostEqual(float(aabb.extent[1].item()), 8.0, places=5)
            self.assertAlmostEqual(float(aabb.extent[2].item()), 0.1, places=5)

            # Bit-exact dict and binary serialization roundtrip
            aabb_from_dict = SmolAABB.from_dict(aabb.to_dict(), device=dev)
            aabb_from_bytes = SmolAABB.from_bytes(aabb.to_bytes(), device=dev)
            for restored in (aabb_from_dict, aabb_from_bytes):
                self.assertEqual(restored.depth, aabb.depth)
                self.assertEqual(restored.is_frozen, aabb.is_frozen)
                self.assertEqual(restored.dtype, aabb.dtype)
                self.assertEqual(restored.device, aabb.device)
                self.assertTrue(torch.equal(restored.xyz_min, aabb.xyz_min))
                self.assertTrue(torch.equal(restored.xyz_max, aabb.xyz_max))
                q1 = quantize_xyz(xyz, aabb)
                q2 = quantize_xyz(xyz, restored)
                self.assertTrue(torch.equal(q1, q2))
                self.assertTrue(torch.equal(dequantize_xyz(q1, aabb), dequantize_xyz(q2, restored)))

    def test_voxel_interfaces_negative_single_and_duplicates(self):
        for dev in _available_devices():
            # Single Gaussian (all 3 axes degenerate)
            single = torch.tensor([[-12.5, 3.25, 99.0]], dtype=torch.float32, device=dev)
            aabb_single = compute_aabb(single, depth=16)
            self.assertTrue(bool(aabb_single.degenerate_mask.all().item()))
            q_single = quantize_xyz(single, aabb_single)
            self.assertTrue(torch.equal(q_single, torch.zeros((1, 3), dtype=torch.int64, device=dev)))
            hat_single = dequantize_xyz(q_single, aabb_single)
            self.assertTrue(torch.allclose(hat_single, single, atol=0.0, rtol=0.0))

            # Duplicate coordinates must NOT be implicitly deduplicated
            dup = torch.tensor([[1.0, -2.0, 3.0], [1.0, -2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32, device=dev)
            aabb_dup = compute_aabb(dup, depth=16)
            q_dup = quantize_xyz(dup, aabb_dup)
            self.assertEqual(tuple(q_dup.shape), (3, 3))
            self.assertTrue(torch.equal(q_dup[0], q_dup[1]))

            # 1-axis zero extent (z constant) + negative coords + voxel interfaces
            planar = torch.tensor(
                [
                    [-16.0, -8.0, 5.0],
                    [-12.0, -6.0, 5.0],
                    [-8.0, -4.0, 5.0],
                    [0.0, 0.0, 5.0],
                ],
                dtype=torch.float32,
                device=dev,
            )
            aabb_planar = compute_aabb(planar, depth=2)
            self.assertEqual(aabb_planar.degenerate_mask.tolist(), [False, False, True])
            q_planar = quantize_xyz(planar, aabb_planar)
            expected_planar_q = torch.tensor(
                [
                    [0, 0, 0],
                    [1, 1, 0],
                    [2, 2, 0],
                    [3, 3, 0],
                ],
                dtype=torch.int64,
                device=dev,
            )
            self.assertTrue(torch.equal(q_planar, expected_planar_q))
            hat_planar = dequantize_xyz(q_planar, aabb_planar)
            self.assertTrue(torch.all(hat_planar[:, 2] == 5.0))

    def test_invalid_inputs_and_oob_policies(self):
        with self.assertRaises(ValueError):
            compute_aabb(torch.empty((0, 3), dtype=torch.float32))

        for bad_val in (float("nan"), float("inf"), float("-inf")):
            pts = torch.tensor([[0.0, 0.0, 0.0], [bad_val, 1.0, 2.0]], dtype=torch.float32)
            with self.assertRaises(ValueError):
                compute_aabb(pts)

        aabb = SmolAABB(
            xyz_min=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
            xyz_max=torch.tensor([4.0, 4.0, 4.0], dtype=torch.float32),
            depth=16,
        )
        oob_pts = torch.tensor([[1.0, 2.0, 3.0], [4.1, 2.0, 3.0]], dtype=torch.float32)
        with self.assertRaises(ValueError):
            quantize_xyz(oob_pts, aabb)

        q_clamped = quantize_xyz(oob_pts, aabb, out_of_bounds="clamp")
        self.assertEqual(int(q_clamped[1, 0].item()), 65535)

        # Disallow int16 index_dtype because R=16 max index 65535 overflows int16
        with self.assertRaises(ValueError):
            quantize_xyz(torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32), aabb, index_dtype=torch.int16)

        # Invalid q values in dequantize_xyz
        with self.assertRaises(ValueError):
            dequantize_xyz(torch.tensor([[-1, 0, 0]], dtype=torch.int64), aabb)
        with self.assertRaises(ValueError):
            dequantize_xyz(torch.tensor([[65536, 0, 0]], dtype=torch.int64), aabb)
        with self.assertRaises(ValueError):
            dequantize_xyz(torch.tensor([[0, 0, 0]], dtype=torch.int16), aabb)
        with self.assertRaises(ValueError):
            dequantize_xyz(torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float32), aabb)

        # Non-zero q on degenerate axis rejected
        deg_aabb = SmolAABB(
            xyz_min=torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32),
            xyz_max=torch.tensor([4.0, 1.0, 6.0], dtype=torch.float32),
            depth=2,
        )
        with self.assertRaises(ValueError):
            dequantize_xyz(torch.tensor([[1, 1, 1]], dtype=torch.int64), deg_aabb)

        # Inverted AABB rejected
        with self.assertRaises(ValueError):
            SmolAABB(
                xyz_min=torch.tensor([2.0, 0.0, 0.0], dtype=torch.float32),
                xyz_max=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
                depth=2,
            )

    def test_depths_r1_r2_r16_r18_error_bounds_and_idempotency(self):
        gen = torch.Generator(device="cpu").manual_seed(2026)
        for r in (1, 2, 16, 18):
            aabb = SmolAABB(
                xyz_min=torch.tensor([-120.0, -15.0, -2.5], dtype=torch.float32),
                xyz_max=torch.tensor([80.0, 25.0, 7.5], dtype=torch.float32),
                depth=r,
            )
            # Random points inside AABB
            u = torch.rand((2048, 3), generator=gen, dtype=torch.float32)
            xyz = aabb.xyz_min + u * (aabb.xyz_max - aabb.xyz_min)
            # Include exact min, max, and midpoints
            xyz = torch.cat([xyz, aabb.xyz_min.unsqueeze(0), aabb.xyz_max.unsqueeze(0)], dim=0)

            q = quantize_xyz(xyz, aabb)
            self.assertEqual(int(q.min().item()), 0)
            self.assertLessEqual(int(q.max().item()), (1 << r) - 1)
            self.assertTrue(torch.all(q[-1] == (1 << r) - 1))

            xyz_hat = dequantize_xyz(q, aabb)
            stats = compute_quantization_error_stats(xyz, xyz_hat, aabb, numerical_tol=1e-4)
            self.assertTrue(
                stats["within_bound"],
                f"Depth R={r} exceeded half-voxel bound: {stats}",
            )

            # Random legal integer voxel indices roundtrip in float64 & well-conditioned float32
            q_rand = torch.randint(0, 1 << r, (2048, 3), generator=gen, dtype=torch.int64)
            q_rand = torch.cat(
                [
                    q_rand,
                    torch.zeros((1, 3), dtype=torch.int64),
                    torch.full((1, 3), (1 << r) - 1, dtype=torch.int64),
                ],
                dim=0,
            )
            hat_f64 = dequantize_xyz(q_rand, aabb, output_dtype=torch.float64)
            q_rt_f64 = quantize_xyz(hat_f64, aabb, out_of_bounds="clamp")
            self.assertTrue(torch.equal(q_rt_f64, q_rand))

            hat_f32 = dequantize_xyz(q_rand, aabb, output_dtype=torch.float32)
            q_rt_f32 = quantize_xyz(hat_f32, aabb, out_of_bounds="clamp")
            self.assertTrue(torch.equal(q_rt_f32, q_rand))

    def test_float32_vs_float64_precision_limit_on_high_offset(self):
        """Explicitly verify where float32 output fails idempotency while float64 succeeds."""
        # At ~1000.0, float32 ULP is 2^(-14) ~= 6.1035e-5, which exceeds R=18 voxel_size (1/262144 ~= 3.81e-6)
        aabb_f32 = SmolAABB(
            xyz_min=torch.tensor([1000.0, 1000.0, 1000.0], dtype=torch.float32),
            xyz_max=torch.tensor([1001.0, 1001.0, 1001.0], dtype=torch.float32),
            depth=18,
        )
        q_seq = torch.arange(0, 256, dtype=torch.int64).unsqueeze(1).repeat(1, 3)

        hat_f32 = dequantize_xyz(q_seq, aabb_f32, output_dtype=torch.float32)
        q_back_f32 = quantize_xyz(hat_f32, aabb_f32, out_of_bounds="clamp")
        # Many distinct voxels collapse to the same float32 representation
        self.assertFalse(torch.equal(q_back_f32, q_seq))

        hat_f64 = dequantize_xyz(q_seq, aabb_f32, output_dtype=torch.float64)
        q_back_f64 = quantize_xyz(hat_f64, aabb_f32, out_of_bounds="clamp")
        self.assertTrue(torch.equal(q_back_f64, q_seq))

    def test_cpu_gpu_consistency(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")

        gen = torch.Generator(device="cpu").manual_seed(42)
        xyz_cpu = torch.randn((4096, 3), generator=gen, dtype=torch.float32) * torch.tensor([50.0, 5.0, 0.5])
        xyz_gpu = xyz_cpu.cuda()

        for r in (1, 2, 16, 18):
            aabb_cpu = compute_aabb(xyz_cpu, depth=r)
            aabb_gpu = compute_aabb(xyz_gpu, depth=r)
            self.assertTrue(torch.equal(aabb_cpu.xyz_min, aabb_gpu.xyz_min.cpu()))
            self.assertTrue(torch.equal(aabb_cpu.xyz_max, aabb_gpu.xyz_max.cpu()))

            q_cpu = quantize_xyz(xyz_cpu, aabb_cpu)
            q_gpu = quantize_xyz(xyz_gpu, aabb_gpu)
            self.assertTrue(torch.equal(q_cpu, q_gpu.cpu()))

            hat_cpu = dequantize_xyz(q_cpu, aabb_cpu)
            hat_gpu = dequantize_xyz(q_gpu, aabb_gpu)
            self.assertTrue(torch.allclose(hat_cpu, hat_gpu.cpu(), atol=1e-6, rtol=0.0))


if __name__ == "__main__":
    unittest.main()
