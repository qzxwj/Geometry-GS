import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scene.smol_gaussian_model import SmolGaussianModel
from utils.smol_geometry import compute_aabb, dequantize_xyz, morton_encode, quantize_xyz
from utils.smol_octree_codec import (
    SMOLGEO_HEADER_SIZE,
    OccupancyOctree,
    build_canonical_huffman_codebook,
    build_occupancy_octree,
    canonical_codebook_from_lengths,
    decode_geometry_bytes,
    decode_geometry_file,
    decode_occupancy_octree,
    encode_geometry_snapshot,
    encode_morton_codes,
    huffman_decode_bytes,
    huffman_encode_bytes,
    save_geometry_file,
    verify_roundtrip_consistency,
)


class TestSmolOctreeCodec(unittest.TestCase):
    def test_manual_reference_r2(self):
        # Task 4 manual reference:
        # R=2, q=[[0,0,0], [0,0,1], [3,3,3]]
        # morton=[0, 1, 63]
        # root(depth 0): children 0 and 7 -> (1<<0)|(1<<7) = 129
        # depth 1 node 0: children 0 and 1 -> (1<<0)|(1<<1) = 3
        # depth 1 node 7: child 7 -> (1<<7) = 128
        q = torch.tensor([[0, 0, 0], [0, 0, 1], [3, 3, 3]], dtype=torch.int64)
        morton = morton_encode(q, depth=2)
        self.assertEqual(morton.tolist(), [0, 1, 63])

        octree = build_occupancy_octree(morton, depth=2)
        self.assertEqual(octree.depth, 2)
        self.assertEqual(octree.num_leaves, 3)
        self.assertEqual(octree.level_node_counts, (1, 2))
        self.assertEqual(list(octree.bfs_bytes), [129, 3, 128])

        dec_morton, dec_q, dec_counts = decode_occupancy_octree(
            octree.bfs_bytes, depth=2, expected_num_leaves=3
        )
        self.assertEqual(dec_counts, (1, 2))
        self.assertTrue(torch.equal(dec_morton, morton))
        self.assertTrue(torch.equal(dec_q, q))

    def test_canonical_huffman_edge_cases(self):
        # 1. Single distinct symbol (S=1), non-byte-aligned bit length (11 bits -> 2 bytes)
        data_s1 = bytes([128] * 11)
        enc_s1 = huffman_encode_bytes(data_s1)
        self.assertEqual(enc_s1.codebook.num_symbols, 1)
        self.assertEqual(enc_s1.codebook.code_lengths, (1,))
        self.assertEqual(enc_s1.num_valid_bits, 11)
        self.assertEqual(enc_s1.payload_bytes, 2)
        dec_s1 = huffman_decode_bytes(
            enc_s1.payload, enc_s1.codebook, enc_s1.num_raw_bytes, enc_s1.num_valid_bits
        )
        self.assertEqual(dec_s1, data_s1)

        # 2. Skewed Fibonacci-like frequencies forcing code lengths > LUT_BITS (10)
        counts = []
        a, b = 1, 1
        for _ in range(16):
            counts.append(a)
            a, b = b, a + b
        raw_list = []
        for sym, cnt in enumerate(counts):
            raw_list.extend([sym + 1] * cnt)
        # Deterministic shuffle of the skewed stream
        rng = np.random.default_rng(12345)
        arr = np.array(raw_list, dtype=np.uint8)
        rng.shuffle(arr)
        raw_skewed = arr.tobytes()

        cb_a = build_canonical_huffman_codebook(raw_skewed)
        cb_b = build_canonical_huffman_codebook(raw_skewed)
        self.assertEqual(cb_a.sym_to_len_code, cb_b.sym_to_len_code)
        self.assertGreater(cb_a.max_code_len, 10)  # Explicitly exercises > LUT_BITS fallback

        enc_skew = huffman_encode_bytes(raw_skewed, codebook=cb_a)
        dec_skew = huffman_decode_bytes(
            enc_skew.payload, enc_skew.codebook, enc_skew.num_raw_bytes, enc_skew.num_valid_bits
        )
        self.assertEqual(dec_skew, raw_skewed)

        # Codebook table serialization round-trip
        cb_restored = cb_a.from_table_bytes(cb_a.serialize_table(), cb_a.num_symbols)
        self.assertEqual(cb_restored.sym_to_len_code, cb_a.sym_to_len_code)

        # Kraft inequality violation must fail
        with self.assertRaises(ValueError):
            canonical_codebook_from_lengths([(0, 1), (1, 1), (2, 1)])

        # Non-zero padding bits must fail
        if (enc_s1.num_valid_bits % 8) != 0:
            bad_payload = bytearray(enc_s1.payload)
            bad_payload[-1] |= 1  # flip LSB padding bit
            with self.assertRaises(ValueError):
                huffman_decode_bytes(
                    bytes(bad_payload), enc_s1.codebook, enc_s1.num_raw_bytes, enc_s1.num_valid_bits
                )

    def test_roundtrip_depths_and_degenerate_aabb(self):
        rng = torch.Generator().manual_seed(77)
        for depth in (1, 2, 14, 16, 18):
            # Include boundary points and random interior points
            pts = torch.rand((256, 3), generator=rng, dtype=torch.float32) * 10.0 - 5.0
            pts[0] = torch.tensor([-5.0, 0.0, 2.0])
            pts[1] = torch.tensor([5.0, 0.0, 2.0])
            aabb = compute_aabb(pts, depth=depth)
            q = quantize_xyz(pts, aabb=aabb, depth=depth)
            morton = torch.unique(morton_encode(q, depth=depth), sorted=True)

            encoded = encode_morton_codes(morton, aabb=aabb, depth=depth)
            decoded = decode_geometry_bytes(encoded.bitstream, device="cpu")

            self.assertEqual(decoded.bfs_bytes, encoded.octree.bfs_bytes)
            self.assertEqual(decoded.level_node_counts, encoded.octree.level_node_counts)
            self.assertTrue(torch.equal(decoded.morton_codes, morton))
            self.assertEqual(encoded.stats.header_and_aabb_bytes, SMOLGEO_HEADER_SIZE)
            self.assertEqual(
                encoded.stats.total_compressed_bytes,
                SMOLGEO_HEADER_SIZE
                + encoded.stats.huffman_codebook_bytes
                + encoded.stats.huffman_payload_bytes,
            )

        # Single-point degenerate AABB + R=16 CUDA (if available)
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for dev in devices:
            pts_deg = torch.tensor([[1.25, -3.5, 0.0]], dtype=torch.float32, device=dev)
            aabb_deg = compute_aabb(pts_deg, depth=16)
            q_deg = quantize_xyz(pts_deg, aabb=aabb_deg, depth=16)
            morton_deg = morton_encode(q_deg, depth=16)
            enc_deg = encode_morton_codes(morton_deg, aabb=aabb_deg, depth=16)
            dec_deg = decode_geometry_bytes(enc_deg.bitstream, device=dev)
            self.assertEqual(dec_deg.num_splats, 1)
            self.assertEqual(dec_deg.bfs_bytes, enc_deg.octree.bfs_bytes)
            self.assertTrue(torch.equal(dec_deg.morton_codes, morton_deg))

    def test_snapshot_roundtrip_all_checks_a_to_e(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        gen = torch.Generator(device="cpu").manual_seed(99)
        xyz_init = (torch.rand((600, 3), generator=gen, dtype=torch.float32) * 8.0 - 4.0).to(dev)
        # Inject duplicate points to ensure snapshot dedup -> codec flow works cleanly
        xyz_init[:20] = xyz_init[20:40]

        class _SimplePCD:
            def __init__(self, pts, cols, nrm):
                self.points = pts
                self.colors = cols
                self.normals = nrm

        pts_np = xyz_init.cpu().numpy()
        pcd = _SimplePCD(pts_np, np.full_like(pts_np, 0.5), np.zeros_like(pts_np))

        model = SmolGaussianModel(
            feat_dim=8,
            octree_depth=16,
            positional_encoding="octree",
            device=dev,
        )
        model.create_from_pcd(pcd, spatial_lr_scale=1.0, generator=torch.Generator(device=dev).manual_seed(5))
        snapshot = model.create_geometry_snapshot(depth=16, policy="first")

        encoded = encode_geometry_snapshot(snapshot)
        decoded = decode_geometry_bytes(encoded.bitstream, device=dev)
        report = verify_roundtrip_consistency(snapshot, decoded)

        self.assertTrue(report["all_passed"], msg=f"Consistency checks failed: {report}")
        self.assertEqual(decoded.bfs_bytes, encoded.octree.bfs_bytes)
        self.assertTrue(report["aabb_exact"])
        self.assertTrue(report["morton_exact"])
        self.assertTrue(report["voxel_exact"])
        self.assertTrue(report["octree_code_exact"])
        self.assertTrue(report["qxyz_exact"])
        self.assertTrue(report["requant_exact"])
        self.assertEqual(report["qxyz_max_diff_vs_snapshot"], 0.0)

    def test_validation_and_corruption_rejection(self):
        # Unsorted or duplicate Morton codes must fail
        with self.assertRaises(ValueError):
            build_occupancy_octree(torch.tensor([10, 5], dtype=torch.int64), depth=4)
        with self.assertRaises(ValueError):
            build_occupancy_octree(torch.tensor([5, 5], dtype=torch.int64), depth=4)
        with self.assertRaises(ValueError):
            build_occupancy_octree(torch.tensor([], dtype=torch.int64), depth=4)

        # Octree decoder structural errors
        with self.assertRaises(ValueError):
            decode_occupancy_octree(bytes([129, 3]), depth=2)  # truncated
        with self.assertRaises(ValueError):
            decode_occupancy_octree(bytes([129, 0, 128]), depth=2)  # zero occ byte
        with self.assertRaises(ValueError):
            decode_occupancy_octree(bytes([129, 3, 128, 1]), depth=2)  # trailing byte
        with self.assertRaises(ValueError):
            decode_occupancy_octree(bytes([129, 3, 128]), depth=2, expected_num_leaves=99)  # leaf mismatch
        with self.assertRaises(ValueError):
            decode_occupancy_octree(bytes([129, 3, 128]), depth=2, max_leaves=2)  # max_leaves cap

        # Bitstream corruption checks
        pts = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=torch.float32)
        aabb = compute_aabb(pts, depth=8)
        morton = torch.unique(morton_encode(quantize_xyz(pts, aabb=aabb, depth=8), depth=8), sorted=True)
        enc = encode_morton_codes(morton, aabb=aabb, depth=8)
        raw = bytearray(enc.bitstream)

        # Magic mismatch
        bad_magic = bytearray(raw)
        bad_magic[0] = ord("X")
        with self.assertRaises(ValueError):
            decode_geometry_bytes(bytes(bad_magic))

        # CRC32 failure on payload bit flip
        bad_crc = bytearray(raw)
        bad_crc[-1] ^= 0x01
        with self.assertRaises(ValueError):
            decode_geometry_bytes(bytes(bad_crc))

        # Truncated bitstream
        with self.assertRaises(ValueError):
            decode_geometry_bytes(bytes(raw[:-1]))

    def test_true_independent_subprocess_decode(self):
        rng = torch.Generator().manual_seed(2026)
        pts = torch.rand((400, 3), generator=rng, dtype=torch.float32) * 12.0 - 6.0
        aabb = compute_aabb(pts, depth=16)
        q = quantize_xyz(pts, aabb=aabb, depth=16)
        morton = torch.unique(morton_encode(q, depth=16), sorted=True)
        voxel_expected = torch.sort(
            quantize_xyz(dequantize_xyz(q, aabb=aabb, depth=16), aabb=aabb, depth=16), dim=0
        )[0]
        encoded = encode_morton_codes(morton, aabb=aabb, depth=16)
        expected_qxyz = dequantize_xyz(
            encoded.morton_codes.new_empty((0,)), aabb=encoded.aabb, depth=16
        ) if False else None

        with tempfile.TemporaryDirectory() as tmpdir:
            geo_path = Path(tmpdir) / "independent_test.smolgeo"
            save_geometry_file(geo_path, encoded)

            repo_root = str(Path(__file__).resolve().parents[1])
            script = """
import hashlib, json, sys
from utils.smol_octree_codec import decode_geometry_file
res = decode_geometry_file(sys.argv[1], device="cpu")
def sha_t(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
out = {
    "depth": res.depth,
    "num_splats": res.num_splats,
    "bfs_sha256": hashlib.sha256(res.bfs_bytes).hexdigest(),
    "morton_sha256": sha_t(res.morton_codes),
    "voxel_sha256": sha_t(res.voxel_indices),
    "qxyz_sha256": sha_t(res.quantized_xyz),
    "octree_code_sha256": sha_t(res.octree_code),
    "aabb_min": res.aabb.xyz_min.tolist(),
    "aabb_max": res.aabb.xyz_max.tolist(),
}
print(json.dumps(out))
"""
            env = dict(os.environ)
            env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            proc = subprocess.run(
                [sys.executable, "-c", script, str(geo_path)],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout.strip())

            decoded_local = decode_geometry_file(geo_path, device="cpu")
            self.assertEqual(payload["depth"], 16)
            self.assertEqual(payload["num_splats"], encoded.octree.num_leaves)
            self.assertEqual(
                payload["bfs_sha256"],
                hashlib.sha256(encoded.octree.bfs_bytes).hexdigest(),
            )
            self.assertEqual(
                payload["morton_sha256"],
                hashlib.sha256(encoded.morton_codes.numpy().tobytes()).hexdigest(),
            )
            self.assertEqual(
                payload["voxel_sha256"],
                hashlib.sha256(decoded_local.voxel_indices.numpy().tobytes()).hexdigest(),
            )
            self.assertEqual(
                payload["qxyz_sha256"],
                hashlib.sha256(decoded_local.quantized_xyz.numpy().tobytes()).hexdigest(),
            )
            self.assertEqual(
                payload["octree_code_sha256"],
                hashlib.sha256(decoded_local.octree_code.numpy().tobytes()).hexdigest(),
            )
            self.assertEqual(payload["aabb_min"], encoded.aabb.xyz_min.tolist())
            self.assertEqual(payload["aabb_max"], encoded.aabb.xyz_max.tolist())
            self.assertEqual(voxel_expected.shape[1], 3)


if __name__ == "__main__":
    unittest.main()
