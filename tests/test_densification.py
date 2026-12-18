"""Unit and integration tests for gradient-based densification."""

from __future__ import annotations

import os
import sys
import unittest

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.general_utils import build_rotation
from utils.adc import (
    quaternion_to_rotation_matrix,
    sample_new_centers_from_covariance,
)


class TestDensificationSampling(unittest.TestCase):
    """Tests A-F covering covariance sampling, rotation, seeding, and inheritance."""

    def test_a_isotropic_covariance_sampling(self) -> None:
        n_samples = 60000
        xyz_parent = torch.tensor([[1.2, -0.5, 2.4]], dtype=torch.float32).repeat(n_samples, 1)
        scale = torch.tensor([[0.3, 0.3, 0.3]], dtype=torch.float32).repeat(n_samples, 1)
        rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(n_samples, 1)

        gen = torch.Generator(device="cpu").manual_seed(101)
        xyz_new, offset = sample_new_centers_from_covariance(xyz_parent, scale, rot, generator=gen)

        empirical_mean = xyz_new.mean(dim=0)
        empirical_cov = torch.cov(offset.T)
        expected_cov = torch.diag(torch.tensor([0.09, 0.09, 0.09], dtype=torch.float32))

        self.assertTrue(torch.allclose(empirical_mean, xyz_parent[0], atol=0.01))
        self.assertTrue(torch.allclose(empirical_cov, expected_cov, atol=0.008))

    def test_b_anisotropic_covariance_and_scale_distinction(self) -> None:
        n_samples = 60000
        xyz_parent = torch.zeros((n_samples, 3), dtype=torch.float32)
        predicted_scale = torch.tensor([[0.1, 0.4, 0.9]], dtype=torch.float32).repeat(n_samples, 1)
        rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(n_samples, 1)

        gen = torch.Generator(device="cpu").manual_seed(202)
        _, offset = sample_new_centers_from_covariance(xyz_parent, predicted_scale, rot, generator=gen)

        empirical_cov = torch.cov(offset.T)
        expected_cov = torch.diag(torch.tensor([0.01, 0.16, 0.81], dtype=torch.float32))
        self.assertTrue(torch.allclose(empirical_cov, expected_cov, atol=0.015))
        # Ensure variance ratio along z vs x reflects predicted_scale^2 (0.81 / 0.01 = 81).
        self.assertGreater(empirical_cov[2, 2].item() / empirical_cov[0, 0].item(), 60.0)

    def test_c_rotated_covariance_and_quaternion_equivalence(self) -> None:
        n_samples = 60000
        xyz_parent = torch.tensor([[-0.4, 0.8, 1.5]], dtype=torch.float32).repeat(n_samples, 1)
        predicted_scale = torch.tensor([[0.15, 0.45, 0.85]], dtype=torch.float32).repeat(n_samples, 1)
        raw_q = torch.tensor([[0.7, -0.3, 0.5, 0.4]], dtype=torch.float32)

        rot_cpu = quaternion_to_rotation_matrix(raw_q)[0]
        eye = torch.eye(3, dtype=torch.float32)
        self.assertTrue(torch.allclose(rot_cpu.T @ rot_cpu, eye, atol=1e-5))
        self.assertAlmostEqual(float(torch.det(rot_cpu).item()), 1.0, places=5)

        if torch.cuda.is_available():
            q_cuda = raw_q.cuda()
            rot_adc_cuda = quaternion_to_rotation_matrix(q_cuda)[0]
            rot_ref_cuda = build_rotation(q_cuda)[0]
            self.assertTrue(torch.allclose(rot_adc_cuda, rot_ref_cuda, atol=1e-6))

        gen = torch.Generator(device="cpu").manual_seed(303)
        xyz_new, offset = sample_new_centers_from_covariance(
            xyz_parent,
            predicted_scale,
            raw_q.repeat(n_samples, 1),
            generator=gen,
        )

        empirical_cov = torch.cov(offset.T)
        diag_s2 = torch.diag(predicted_scale[0] ** 2)
        expected_cov = rot_cpu @ diag_s2 @ rot_cpu.T
        local_cov = rot_cpu.T @ empirical_cov @ rot_cpu

        self.assertTrue(torch.allclose(xyz_new.mean(dim=0), xyz_parent[0], atol=0.015))
        self.assertTrue(torch.allclose(empirical_cov, expected_cov, atol=0.018))
        self.assertTrue(torch.allclose(local_cov, diag_s2, atol=0.018))

    def test_d_reproducible_seed(self) -> None:
        xyz = torch.randn((16, 3), dtype=torch.float32)
        scale = torch.full((16, 3), 0.25, dtype=torch.float32)
        rot = torch.tensor([[1.0, 0.2, -0.1, 0.3]], dtype=torch.float32).repeat(16, 1)

        g1 = torch.Generator(device="cpu").manual_seed(777)
        g2 = torch.Generator(device="cpu").manual_seed(777)
        g3 = torch.Generator(device="cpu").manual_seed(778)

        x1, off1 = sample_new_centers_from_covariance(xyz, scale, rot, generator=g1)
        x2, off2 = sample_new_centers_from_covariance(xyz, scale, rot, generator=g2)
        x3, _ = sample_new_centers_from_covariance(xyz, scale, rot, generator=g3)

        self.assertTrue(torch.equal(x1, x2))
        self.assertTrue(torch.equal(off1, off2))
        self.assertFalse(torch.allclose(x1, x3))

    def test_e_and_f_empty_and_validation_edges(self) -> None:
        empty_xyz = torch.empty((0, 3), dtype=torch.float32)
        empty_scale = torch.empty((0, 3), dtype=torch.float32)
        empty_rot = torch.empty((0, 4), dtype=torch.float32)

        x_out, off_out = sample_new_centers_from_covariance(empty_xyz, empty_scale, empty_rot)
        self.assertEqual(tuple(x_out.shape), (0, 3))
        self.assertEqual(tuple(off_out.shape), (0, 3))
        self.assertEqual(tuple(quaternion_to_rotation_matrix(empty_rot).shape), (0, 3, 3))

        with self.assertRaises(ValueError):
            sample_new_centers_from_covariance(
                torch.zeros((2, 3)),
                torch.tensor([[0.1, 0.0, 0.2], [0.1, 0.1, 0.1]]),
                torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
            )


if __name__ == "__main__":
    unittest.main()
