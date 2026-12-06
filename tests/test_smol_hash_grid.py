import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from utils.encodings import GridEncoder, STE_binary
from utils.smol_geometry import compute_aabb
from utils.smol_hash_grid import (
    BINARY_HASH_MAGIC,
    DEFAULT_2D_RESOLUTIONS,
    DEFAULT_3D_RESOLUTIONS,
    SmolBinaryHashGrid,
    SmolHashBound,
    SmolHashGridConfig,
    compute_hash_bound,
    export_binary_hash,
    load_binary_hash,
    load_binary_hash_file,
    normalize_hash_coordinates,
    pack_binary_weights,
    save_binary_hash_file,
    unpack_binary_weights,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for _gridencoder Hash Grid tests.")
class TestSmolBinaryHashGrid(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda")
        self.cfg = SmolHashGridConfig()

    def _make_grid_and_bound(self, xyz: torch.Tensor, seed: int = 123) -> tuple:
        torch.manual_seed(seed)
        bound = compute_hash_bound(xyz, padding_ratio=0.1, degenerate_eps=1e-12, freeze=True)
        grid = SmolBinaryHashGrid(config=self.cfg, hash_bound=bound, device=self.device)
        return grid, bound

    # A. Output shape, actual parameter counts, and concatenation order vs raw GridEncoder
    def test_A_output_shape_and_exact_capacity(self) -> None:
        ref_pts = torch.tensor([[-2.0, -1.0, -3.0], [2.0, 3.0, 1.0]], dtype=torch.float32, device=self.device)
        grid, bound = self._make_grid_and_bound(ref_pts)

        summary = grid.parameter_summary()
        self.assertEqual(summary["output_dim"], 96)
        self.assertEqual(summary["entries_3d"], 95944)
        self.assertEqual(summary["entries_2d_per_plane"], 115208)
        self.assertEqual(summary["total_entries"], 441568)
        self.assertEqual(
            summary["subtable_params"],
            {"xyz": 383776, "xy": 460832, "xz": 460832, "yz": 460832},
        )
        self.assertEqual(summary["total_params"], 1766272)
        self.assertEqual(summary["latent_float32_bytes"], 1766272 * 4)
        self.assertEqual(summary["packed_bitstream_bytes"], 220784)
        self.assertEqual(summary["packed_padding_bits"], 0)

        for n in (0, 1, 7, 128, 4096):
            xyz = (torch.rand((n, 3), dtype=torch.float32, device=self.device) * 4.0) - 2.0
            out = grid(xyz)
            self.assertEqual(tuple(out.shape), (n, 96))
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(out.is_cuda)
            self.assertTrue(torch.isfinite(out).all())

        # Direct comparison against 4 standalone HAC GridEncoder modules
        xyz_test = torch.rand((64, 3), dtype=torch.float32, device=self.device) * 3.0 - 1.5
        enc_xyz = GridEncoder(3, 4, DEFAULT_3D_RESOLUTIONS, 13, ste_binary=True).to(self.device)
        enc_xy = GridEncoder(2, 4, DEFAULT_2D_RESOLUTIONS, 15, ste_binary=True).to(self.device)
        enc_xz = GridEncoder(2, 4, DEFAULT_2D_RESOLUTIONS, 15, ste_binary=True).to(self.device)
        enc_yz = GridEncoder(2, 4, DEFAULT_2D_RESOLUTIONS, 15, ste_binary=True).to(self.device)
        with torch.no_grad():
            enc_xyz.params.copy_(grid.encoding_xyz.params)
            enc_xy.params.copy_(grid.encoding_xy.params)
            enc_xz.params.copy_(grid.encoding_xz.params)
            enc_yz.params.copy_(grid.encoding_yz.params)
            u, _ = normalize_hash_coordinates(xyz_test, bound, detach_coords=True)
            ux, uy, uz = torch.chunk(u, 3, dim=-1)
            expected = torch.cat(
                [
                    enc_xyz(u),
                    enc_xy(torch.cat([ux, uy], dim=-1)),
                    enc_xz(torch.cat([ux, uz], dim=-1)),
                    enc_yz(torch.cat([uy, uz], dim=-1)),
                ],
                dim=-1,
            )
            actual = grid(xyz_test)
            self.assertEqual(float((actual - expected).abs().max().item()), 0.0)

    # B. Input consistency
    def test_B_input_consistency(self) -> None:
        xyz = torch.randn((512, 3), dtype=torch.float32, device=self.device) * 5.0
        grid1, bound = self._make_grid_and_bound(xyz, seed=99)
        grid2 = SmolBinaryHashGrid(config=self.cfg, hash_bound=bound, device=self.device)
        grid2.load_state_dict(grid1.state_dict())

        with torch.no_grad():
            out1_a = grid1(xyz)
            out1_b = grid1(xyz)
            out2 = grid2(xyz)

        self.assertEqual(float((out1_a - out1_b).abs().max().item()), 0.0)
        self.assertEqual(float((out1_a - out2).abs().max().item()), 0.0)

    # C. Permutation equivariance
    def test_C_permutation_equivariance(self) -> None:
        xyz = torch.randn((257, 3), dtype=torch.float32, device=self.device) * 3.0
        grid, _ = self._make_grid_and_bound(xyz, seed=7)
        perm = torch.randperm(xyz.shape[0], device=self.device)

        with torch.no_grad():
            out_orig = grid(xyz)
            out_perm = grid(xyz[perm])

        self.assertEqual(float((out_perm - out_orig[perm]).abs().max().item()), 0.0)

    # D. Binary weights domain vs non-binary interpolated features
    def test_D_binary_weights_and_interpolated_features(self) -> None:
        xyz = torch.rand((256, 3), dtype=torch.float32, device=self.device) * 2.0 - 1.0
        grid, _ = self._make_grid_and_bound(xyz, seed=11)

        with torch.no_grad():
            # Inject exact zeros, sub-unit positives/negatives, and >1 / <-1 values
            for idx, enc in enumerate(
                (grid.encoding_xyz, grid.encoding_xy, grid.encoding_xz, grid.encoding_yz)
            ):
                p = enc.params.data
                p.uniform_(-1.5, 1.5)
                p[0, :] = 0.0
                p[1, :] = 0.25 + 0.1 * idx
                p[2, :] = -0.25 - 0.1 * idx
                p[3, :] = 2.0
                p[4, :] = -2.0

        binaries = grid.get_binary_params(flat=False)
        for name, b in binaries.items():
            uniq = torch.unique(b).cpu().tolist()
            self.assertEqual(sorted(uniq), [-1.0, 1.0], msg=f"Subtable {name} not strictly binary.")
            # Verify 0.0 maps to +1.0 per STE_binary (input >= 0) -> +1.0
            self.assertTrue(torch.all(b[0] == 1.0).item())
            self.assertTrue(torch.all(b[1] == 1.0).item())
            self.assertTrue(torch.all(b[2] == -1.0).item())
            self.assertTrue(torch.all(b[3] == 1.0).item())
            self.assertTrue(torch.all(b[4] == -1.0).item())

        with torch.no_grad():
            feats = grid(xyz)
        # Interpolated features must contain continuous values strictly inside (-1, 1)
        non_binary = ((feats != -1.0) & (feats != 1.0)).sum().item()
        self.assertGreater(non_binary, 0)
        self.assertTrue(torch.all((feats >= -1.0 - 1e-6) & (feats <= 1.0 + 1e-6)).item())

    # E. Gradient flow through STE_binary to latent parameters
    def test_E_binary_ste_gradient_flow(self) -> None:
        xyz = torch.rand((128, 3), dtype=torch.float32, device=self.device) * 2.0 - 1.0
        grid, _ = self._make_grid_and_bound(xyz, seed=21)

        with torch.no_grad():
            # Set specific rows outside [-1, 1] and inside [-1, 1] on encoding_xyz
            grid.encoding_xyz.params.data.uniform_(-0.5, 0.5)
            # Row 100 in level 0 (or pick a large out-of-range block)
            oob_mask_init = torch.zeros_like(grid.encoding_xyz.params.data, dtype=torch.bool)
            oob_mask_init[-100:] = True
            grid.encoding_xyz.params.data[oob_mask_init] = 1.75

        optimizer = torch.optim.Adam(grid.parameters(), lr=1e-2)
        before_params = {k: v.detach().clone() for k, v in grid.get_latent_params(flat=False).items()}

        out = grid(xyz)
        loss = (out ** 2).mean()
        loss.backward()

        for name, param in grid.get_latent_params(flat=False).items():
            self.assertIsNotNone(param.grad, msg=f"Missing grad on {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), msg=f"Non-finite grad on {name}")
            self.assertGreater(param.grad.abs().sum().item(), 0.0, msg=f"Zero grad on {name}")

        # STE_binary masks out gradients where |latent| > 1
        self.assertEqual(
            float(grid.encoding_xyz.params.grad[-100:].abs().max().item()),
            0.0,
        )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        for name, param in grid.get_latent_params(flat=False).items():
            diff = (param.detach() - before_params[name]).abs().max().item()
            self.assertGreater(diff, 0.0, msg=f"Latent parameter {name} did not update.")

    # F. Coordinate gradient behavior (detach_coords=True default vs False diagnostic)
    def test_F_coordinate_gradient_behavior(self) -> None:
        xyz_base = torch.tensor(
            [[0.1, 0.2, 0.3], [-0.4, 0.5, -0.2], [5.0, 0.0, 0.0]],
            dtype=torch.float32,
            device=self.device,
        )
        bound = SmolHashBound(
            bound_min=torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32, device=self.device),
            bound_max=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=self.device),
            is_frozen=True,
        )
        grid = SmolBinaryHashGrid(config=self.cfg, hash_bound=bound, device=self.device)
        with torch.no_grad():
            for _, enc in grid._subtables():
                enc.params.data.uniform_(-0.5, 0.5)

        # Default detach_coords=True: xyz.grad must stay None, Hash weights still get gradients
        xyz_det = xyz_base.clone().detach().requires_grad_(True)
        out_det, stats_det = grid(xyz_det, detach_coords=True, return_stats=True)
        self.assertTrue(stats_det["detached"])
        self.assertEqual(stats_det["oob_point_count"], 1)
        out_det.sum().backward()
        self.assertIsNone(xyz_det.grad)
        self.assertGreater(grid.encoding_xyz.params.grad.abs().sum().item(), 0.0)
        grid.zero_grad(set_to_none=True)

        # Diagnostic detach_coords=False: in-bound points get finite non-zero xyz.grad; clamped OOB axis gets 0
        xyz_nodet = xyz_base.clone().detach().requires_grad_(True)
        out_nodet = grid(xyz_nodet, detach_coords=False)
        (out_nodet ** 2).sum().backward()
        self.assertIsNotNone(xyz_nodet.grad)
        self.assertTrue(torch.isfinite(xyz_nodet.grad).all())
        self.assertGreater(xyz_nodet.grad[:2].abs().sum().item(), 0.0)
        # Point index 2 has x=5.0 > bound_max[0]=1.0, clamped along x -> grad[2, 0] == 0
        self.assertEqual(float(xyz_nodet.grad[2, 0].item()), 0.0)

    # G. 1-bit packing (including non-multiple-of-8), disk export/load, subprocess cold start, corruption rejection
    def test_G_export_load_bitpack_and_subprocess_roundtrip(self) -> None:
        # 1. Non-multiple-of-8 bit packing lengths
        for length in (1, 3, 7, 8, 9, 13, 25, 64):
            arr = np.where((np.arange(length) * 7 + 3) % 2 == 0, 1.0, -1.0).astype(np.float32)
            packed, total, pad_bits = pack_binary_weights(arr, bitorder="little")
            self.assertEqual(total, length)
            self.assertEqual(pad_bits, (8 - (length % 8)) % 8)
            self.assertEqual(len(packed), (length + 7) // 8)
            restored = unpack_binary_weights(packed, total, pad_bits, bitorder="little")
            np.testing.assert_array_equal(restored, arr)

            if pad_bits > 0:
                corrupted = bytearray(packed)
                corrupted[-1] |= 0x80  # set highest padding bit (unused in little bitorder)
                with self.assertRaises(ValueError):
                    unpack_binary_weights(bytes(corrupted), total, pad_bits, bitorder="little")

        # 2. Full 96-dim grid export/load + independent subprocess cold-start verification
        xyz = torch.randn((300, 3), dtype=torch.float32, device=self.device) * 4.0
        grid, _ = self._make_grid_and_bound(xyz, seed=55)
        with torch.no_grad():
            for _, enc in grid._subtables():
                enc.params.data.uniform_(-1.0, 1.0)
            orig_bin = grid.get_binary_params(flat=True).detach().clone()
            orig_feat = grid(xyz).detach().clone()

        with tempfile.TemporaryDirectory() as tmpdir:
            hash_path = os.path.join(tmpdir, "test.smolhash")
            xyz_path = os.path.join(tmpdir, "xyz.pt")
            feat_path = os.path.join(tmpdir, "feat.pt")
            torch.save(xyz.cpu(), xyz_path)
            torch.save(orig_feat.cpu(), feat_path)

            file_summary = save_binary_hash_file(hash_path, grid)
            disk_bytes = os.path.getsize(hash_path)
            self.assertEqual(file_summary["packed_bitstream_bytes"], 220784)
            self.assertLess(disk_bytes, 221200)
            self.assertLess(disk_bytes, 1766272)  # strictly smaller than 1 byte/weight

            loaded_grid, meta = load_binary_hash_file(hash_path, device=self.device)
            self.assertEqual(meta["total_params"], 1766272)
            self.assertEqual(meta["num_packed_bytes"], 220784)
            with torch.no_grad():
                loaded_bin = loaded_grid.get_binary_params(flat=True)
                loaded_feat = loaded_grid(xyz)
            self.assertEqual(float((loaded_bin - orig_bin).abs().max().item()), 0.0)
            self.assertEqual(float((loaded_feat - orig_feat).abs().max().item()), 0.0)

            # Subprocess cold start without any checkpoint
            script = (
                "import torch; "
                "from utils.smol_hash_grid import load_binary_hash_file; "
                f"xyz = torch.load({xyz_path!r}).cuda(); "
                f"ref = torch.load({feat_path!r}).cuda(); "
                f"g, m = load_binary_hash_file({hash_path!r}, device='cuda'); "
                "out = g(xyz); "
                "diff = float((out - ref).abs().max().item()); "
                "assert diff == 0.0, f'diff={diff}'; "
                "print('SUBPROC_OK', m['total_file_bytes'])"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("SUBPROC_OK", proc.stdout)

            # Corruption checks
            with open(hash_path, "rb") as rf:
                raw = rf.read()
            self.assertTrue(raw.startswith(BINARY_HASH_MAGIC))
            # Bad magic
            with self.assertRaises(ValueError):
                load_binary_hash(b"BADMAGIC" + raw[8:], device=self.device)
            # Flipped payload byte (CRC32 mismatch)
            bad_crc = bytearray(raw)
            bad_crc[-10] ^= 0xFF
            with self.assertRaises(ValueError):
                load_binary_hash(bytes(bad_crc), device=self.device)
            # Truncated
            with self.assertRaises(ValueError):
                load_binary_hash(raw[:-1], device=self.device)
            # Trailing garbage
            with self.assertRaises(ValueError):
                load_binary_hash(raw + b"\x00", device=self.device)

    # H. Boundary, degenerate axes, OOB clamping, independent bound, and invalid input rejection
    def test_H_boundaries_degenerate_axes_and_invalid_inputs(self) -> None:
        # 1. Degenerate planar cloud with large offset (x = 100.0 fixed)
        planar_xyz = torch.tensor(
            [[100.0, -2.0, 0.5], [100.0, 4.0, 0.5], [100.0, 1.0, 0.5]],
            dtype=torch.float32,
            device=self.device,
        )
        bound = compute_hash_bound(planar_xyz, padding_ratio=0.1, degenerate_eps=1e-12, freeze=True)
        self.assertTrue(torch.all(bound.bound_max > bound.bound_min).item())
        grid = SmolBinaryHashGrid(config=self.cfg, hash_bound=bound, device=self.device)
        out_planar = grid(planar_xyz)
        self.assertTrue(torch.isfinite(out_planar).all())

        # 2. Exact u=0 and u=1 boundary queries + OOB points
        exact_bounds = torch.stack([bound.bound_min, bound.bound_max], dim=0)
        oob_pts = torch.stack([bound.bound_min - 5.0, bound.bound_max + 5.0], dim=0)
        out_exact = grid(exact_bounds)
        out_oob, stats = grid(oob_pts, return_stats=True)
        self.assertEqual(stats["oob_point_count"], 2)
        self.assertEqual(stats["oob_below_count"], 1)
        self.assertEqual(stats["oob_above_count"], 1)
        # OOB points clamp cleanly to exact [0, 1] boundary features
        self.assertEqual(float((out_oob - out_exact).abs().max().item()), 0.0)

        # 3. Hash bound can also be built from SmolAABB and never shifts during forward
        aabb = compute_aabb(torch.randn((32, 3), dtype=torch.float32, device=self.device))
        hb_from_aabb = compute_hash_bound(aabb, padding_ratio=0.1)
        self.assertTrue(torch.all(hb_from_aabb.bound_min < aabb.xyz_min).item())
        self.assertTrue(torch.all(hb_from_aabb.bound_max > aabb.xyz_max).item())
        grid.set_hash_bound(hb_from_aabb)
        subset_xyz = aabb.xyz_min.unsqueeze(0) + 0.01
        _ = grid(subset_xyz)
        self.assertEqual(float((grid.get_hash_bound().bound_min - hb_from_aabb.bound_min).abs().max().item()), 0.0)

        # 4. Invalid inputs
        grid_unbound = SmolBinaryHashGrid(config=self.cfg, device=self.device)
        with self.assertRaises(RuntimeError):
            _ = grid_unbound(planar_xyz)
        with self.assertRaises(ValueError):
            _ = compute_hash_bound(torch.empty((0, 3), dtype=torch.float32, device=self.device))
        with self.assertRaises(ValueError):
            _ = grid(torch.tensor([[float("nan"), 0.0, 0.0]], dtype=torch.float32, device=self.device))
        with self.assertRaises(ValueError):
            _ = grid(torch.zeros((4, 2), dtype=torch.float32, device=self.device))
        with self.assertRaises(ValueError):
            _ = grid(torch.zeros((4, 3), dtype=torch.float32, device="cpu"))

    # I. Chunked vs full forward and backward equivalence
    def test_I_chunked_query_equivalence(self) -> None:
        xyz = torch.randn((333, 3), dtype=torch.float32, device=self.device) * 2.5
        grid, _ = self._make_grid_and_bound(xyz, seed=31)
        with torch.no_grad():
            for _, enc in grid._subtables():
                enc.params.data.uniform_(-0.6, 0.6)

        out_full = grid(xyz)
        out_full.sum().backward()
        grads_full = {k: p.grad.detach().clone() for k, p in grid.get_latent_params(flat=False).items()}
        grid.zero_grad(set_to_none=True)

        out_chunk = grid(xyz, chunk_size=64)
        self.assertEqual(float((out_chunk - out_full).abs().max().item()), 0.0)
        out_chunk.sum().backward()
        for k, p in grid.get_latent_params(flat=False).items():
            gdiff = float((p.grad - grads_full[k]).abs().max().item())
            self.assertLess(gdiff, 1e-5, msg=f"Chunk backward grad mismatch on {k}: {gdiff}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
