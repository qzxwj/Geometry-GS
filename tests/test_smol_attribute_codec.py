import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scene.smol_gaussian_model import SmolGaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.smol_attribute_codec import (
    DEFAULT_MAX_CDF_BYTES,
    MAX_ABS_SYMBOL,
    MAX_SYMBOL_SPAN,
    SMOLAC_MAGIC,
    _GLOBAL_HEADER_STRUCT,
    build_gaussian_cdf_block,
    canonicalize_continuous_attributes,
    decode_attributes,
    decode_model_attributes_bundle,
    encode_attributes,
    encode_model_attributes_bundle,
    float_cdf_to_int16_cdf,
    plan_arithmetic_blocks,
    save_attribute_bundle_dir,
)
from utils.smol_dedup import build_geometry_compression_snapshot
from utils.smol_octree_codec import encode_geometry_snapshot
from utils.smol_quantization import dequantization, hard_quantization


def _make_synthetic_model(num_pts: int = 128, seed: int = 23) -> SmolGaussianModel:
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0], size=(num_pts, 3)).astype(np.float32)
    cols = rng.uniform(0.05, 0.95, size=(num_pts, 3)).astype(np.float32)
    norms = np.zeros_like(pts, dtype=np.float32)
    pcd = BasicPointCloud(points=pts, colors=cols, normals=norms)

    torch.manual_seed(seed)
    model = SmolGaussianModel(feat_dim=8, positional_encoding="octree", device="cuda")
    model.create_from_pcd(pcd, spatial_lr_scale=1.0)
    with torch.no_grad():
        model._feature.copy_(
            torch.randn((num_pts, 8), dtype=torch.float32, device="cuda") * 1.5
        )
        model._scaling_controller.copy_(
            torch.empty((num_pts, 3), dtype=torch.float32, device="cuda").uniform_(-8.0, 1.5)
        )
    model.attach_entropy_context(init_hash_bound=True, register_in_optimizer=False)
    return model


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Smol arithmetic codec tests")
class TestSmolAttributeCodec(unittest.TestCase):
    def _assert_roundtrip(
        self,
        raw: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        step: torch.Tensor,
        cuda_chunk_size: int = 10_000,
        max_cdf_bytes: int = DEFAULT_MAX_CDF_BYTES,
    ) -> tuple:
        syms, hat = None, None
        hat, syms = hard_quantization(raw, step, max_abs_symbol=MAX_ABS_SYMBOL, check_bounds=True)
        payload, enc_stats = encode_attributes(
            symbols=syms,
            mean=mean,
            std=std,
            step=step,
            max_cdf_bytes=max_cdf_bytes,
            max_span=MAX_SYMBOL_SPAN,
            cuda_chunk_size=cuda_chunk_size,
            return_int_cdf_hashes=True,
        )
        dec_syms, dec_hat, dec_stats = decode_attributes(
            payload=payload,
            mean=mean,
            std=std,
            step=step,
            expected_shape=tuple(raw.shape),
            max_cdf_bytes=max_cdf_bytes,
            return_int_cdf_hashes=True,
        )
        self.assertEqual(dec_syms.dtype, torch.int32)
        self.assertTrue(torch.equal(dec_syms, syms))
        self.assertTrue(torch.equal(dec_hat, hat))
        self.assertEqual(enc_stats.int_cdf_hashes, dec_stats.int_cdf_hashes)
        self.assertEqual(enc_stats.num_blocks, dec_stats.num_blocks)
        self.assertEqual(enc_stats.num_cuda_chunks, dec_stats.num_cuda_chunks)
        return payload, enc_stats, dec_stats

    def test_synthetic_edge_cases_1_through_10(self) -> None:
        dev = torch.device("cuda")
        torch.manual_seed(101)

        # 1. All-zero attributes
        raw0 = torch.zeros((64, 8), dtype=torch.float32, device=dev)
        mean0 = torch.zeros_like(raw0)
        std0 = torch.ones_like(raw0)
        step0 = torch.full((64, 1), 0.5, dtype=torch.float32, device=dev)
        self._assert_roundtrip(raw0, mean0, std0, step0)

        # 2. All-positive attributes
        raw_pos = torch.rand((64, 8), dtype=torch.float32, device=dev) * 10.0 + 0.25
        mean_pos = torch.full_like(raw_pos, 4.0)
        std_pos = torch.full_like(raw_pos, 2.0)
        step_pos = torch.full((64, 1), 0.25, dtype=torch.float32, device=dev)
        self._assert_roundtrip(raw_pos, mean_pos, std_pos, step_pos)

        # 3. Mixed positive & negative attributes
        raw_mix = torch.randn((128, 8), dtype=torch.float32, device=dev) * 6.0
        mean_mix = torch.randn((128, 8), dtype=torch.float32, device=dev) * 2.0
        std_mix = torch.rand((128, 8), dtype=torch.float32, device=dev) * 3.0 + 0.1
        step_mix = torch.rand((128, 1), dtype=torch.float32, device=dev) * 0.8 + 0.05
        self._assert_roundtrip(raw_mix, mean_mix, std_mix, step_mix)

        # 4. Single constant integer symbol (K = 1, single positive & single negative)
        for const_sym in (0, 7, -13):
            raw_c = torch.full((37, 8), float(const_sym) * 0.5, dtype=torch.float32, device=dev)
            _, enc_c, _ = self._assert_roundtrip(
                raw_c,
                torch.zeros_like(raw_c),
                torch.ones_like(raw_c),
                torch.full((37, 1), 0.5, dtype=torch.float32, device=dev),
            )
            self.assertEqual(enc_c.max_block_span, 0)
            self.assertEqual(enc_c.k_min_global, const_sym)
            self.assertEqual(enc_c.k_max_global, const_sym)

        # 5. Extreme integer symbols: large spread forcing block splits + alternating huge values
        raw_ext = torch.tensor(
            [
                [-200_000.0, 200_000.0, 0.0, 12.0, -55.0, 8_000_000.0, -8_000_000.0, 1.0],
                [5.0, -5.0, 100.0, -100.0, 0.0, 0.0, 42.0, -42.0],
            ],
            dtype=torch.float32,
            device=dev,
        )
        step_ext = torch.ones((2, 1), dtype=torch.float32, device=dev)
        _, enc_ext, _ = self._assert_roundtrip(
            raw_ext,
            torch.zeros_like(raw_ext),
            torch.full_like(raw_ext, 10.0),
            step_ext,
        )
        self.assertGreater(enc_ext.num_blocks, 1)
        self.assertLessEqual(enc_ext.max_block_span, MAX_SYMBOL_SPAN)

        # Near-limit rejection when |k| > 2^23 - 1
        with self.assertRaises(ValueError):
            plan_arithmetic_blocks(
                torch.tensor([MAX_ABS_SYMBOL + 1], dtype=torch.int32, device=dev)
            )

        # 6 & 7. Very small / large std and diverse steps
        for std_val in (1e-6, 1e-3, 1.0, 100.0):
            for step_val in (1e-4, 0.1, 0.5, 5.0):
                raw_s = torch.randn((32, 3), dtype=torch.float32, device=dev) * (step_val * 5.0)
                self._assert_roundtrip(
                    raw_s,
                    torch.zeros_like(raw_s),
                    torch.full_like(raw_s, std_val),
                    torch.full((32, 1), step_val, dtype=torch.float32, device=dev),
                )

        # 8, 9, 10. Multi-dim [N, 8]/[N, 3], chunk_size variants (1, 7, 16, 10000),
        # small max_cdf_bytes adaptive splitting, and incomplete tail chunk (13*8=104, 17*3=51)
        for rows, cols in ((13, 8), (17, 3), (503, 8)):
            raw_n = torch.randn((rows, cols), dtype=torch.float32, device=dev) * 4.0
            mean_n = torch.randn((rows, cols), dtype=torch.float32, device=dev)
            std_n = torch.rand((rows, cols), dtype=torch.float32, device=dev) * 2.0 + 0.05
            step_n = torch.rand((rows, 1), dtype=torch.float32, device=dev) * 0.5 + 0.1
            for csz in (1, 7, 16, 10_000):
                self._assert_roundtrip(
                    raw_n,
                    mean_n,
                    std_n,
                    step_n,
                    cuda_chunk_size=csz,
                    max_cdf_bytes=64 * 1024,
                )

        # Empty N=0 edge case
        empty_raw = torch.empty((0, 8), dtype=torch.float32, device=dev)
        self._assert_roundtrip(empty_raw, empty_raw, empty_raw, torch.empty((0, 1), dtype=torch.float32, device=dev))

    def test_corrupted_truncated_and_forged_streams_rejected(self) -> None:
        dev = torch.device("cuda")
        torch.manual_seed(202)
        raw = torch.randn((32, 8), dtype=torch.float32, device=dev) * 2.0
        mean = torch.zeros_like(raw)
        std = torch.ones_like(raw)
        step = torch.full((32, 1), 0.5, dtype=torch.float32, device=dev)
        _, syms = hard_quantization(raw, step)
        payload, _ = encode_attributes(syms, mean, std, step, cuda_chunk_size=64)

        # 1) Truncated stream
        with self.assertRaises(ValueError):
            decode_attributes(payload[:-1], mean, std, step, (32, 8))
        with self.assertRaises(ValueError):
            decode_attributes(payload[:12], mean, std, step, (32, 8))

        # 2) Bad magic
        bad_magic = b"BADMAGIC" + payload[8:]
        with self.assertRaises(ValueError):
            decode_attributes(bad_magic, mean, std, step, (32, 8))

        # 3) Bit-flip corrupts CRC32
        flipped = bytearray(payload)
        flipped[-3] ^= 0x55
        with self.assertRaises(ValueError):
            decode_attributes(bytes(flipped), mean, std, step, (32, 8))

        # 4) Forged valid CRC32 with negative chunk cnt (must be rejected BEFORE CUDA)
        import zlib
        hdr_size = _GLOBAL_HEADER_STRUCT.size
        hdr_vals = list(_GLOBAL_HEADER_STRUCT.unpack(payload[:hdr_size]))
        body = bytearray(payload[hdr_size:])
        # First block header is 36 bytes, immediately followed by cnt[0] (<i4)
        struct.pack_into("<i", body, 36, -5)
        hdr_no_crc = _GLOBAL_HEADER_STRUCT.pack(
            SMOLAC_MAGIC, hdr_vals[1], hdr_vals[2], hdr_vals[3], hdr_vals[4], hdr_vals[5], hdr_vals[6], 0
        )
        new_crc = zlib.crc32(hdr_no_crc[:-4] + bytes(body)) & 0xFFFFFFFF
        forged_neg_cnt = hdr_no_crc[:-4] + struct.pack("<I", new_crc) + bytes(body)
        with self.assertRaises(ValueError):
            decode_attributes(forged_neg_cnt, mean, std, step, (32, 8))

        # 5) Forged valid CRC32 with expected_shape mismatch
        with self.assertRaises(ValueError):
            decode_attributes(payload, mean[:16], std[:16], step[:16], (16, 8))

    def test_float_and_int16_cdf_properties_and_monotonicity(self) -> None:
        dev = torch.device("cuda")
        mean = torch.tensor([-50.0, 0.0, 50.0, 0.125], dtype=torch.float32, device=dev)
        std = torch.tensor([1e-6, 1.0, 0.05, 50.0], dtype=torch.float32, device=dev)
        step = torch.tensor([0.5, 0.5, 0.1, 1.0], dtype=torch.float32, device=dev)

        lower = build_gaussian_cdf_block(mean, std, step, k_min=-120, k_max=120)
        self.assertTrue(torch.equal(lower[:, 0], torch.zeros_like(lower[:, 0])))
        self.assertTrue(torch.equal(lower[:, -1], torch.ones_like(lower[:, -1])))
        self.assertTrue(bool((lower[:, 1:] >= lower[:, :-1]).all().item()))

        int_cdf = float_cdf_to_int16_cdf(lower)
        self.assertEqual(int_cdf.dtype, torch.int32)
        self.assertTrue(bool((int_cdf[:, 0] == 0).all().item()))
        self.assertTrue(bool((int_cdf[:, -1] == 65536).all().item()))
        self.assertTrue(bool(((int_cdf[:, 1:] - int_cdf[:, :-1]) >= 1).all().item()))

    def test_canonical_order_and_fp32_fp16_bundle_roundtrip(self) -> None:
        model = _make_synthetic_model(num_pts=160, seed=41)
        canon_a = canonicalize_continuous_attributes(
            model._xyz, model._feature, model._scaling_controller
        )
        # Shuffle model rows and verify canonical order produces identical bitstreams
        perm_rand = torch.randperm(model.num_gaussians, device="cuda")
        canon_b = canonicalize_continuous_attributes(
            model._xyz[perm_rand],
            model._feature[perm_rand],
            model._scaling_controller[perm_rand],
        )
        self.assertTrue(torch.equal(canon_a.xyz, canon_b.xyz))
        self.assertTrue(torch.equal(canon_a.feature, canon_b.feature))
        self.assertTrue(torch.equal(canon_a.scaling_controller_raw, canon_b.scaling_controller_raw))

        for mlp_dtype in ("float32", "float16"):
            enc_bundle = encode_model_attributes_bundle(
                canonical_xyz=canon_a.xyz,
                canonical_feature=canon_a.feature,
                canonical_log_scaling=canon_a.scaling_controller_raw,
                entropy_context=model.entropy_context,
                order_mode=canon_a.order_mode,
                mlp_dtype=mlp_dtype,
                context_batch_size=64,
                cuda_chunk_size=128,
                return_int_cdf_hashes=True,
            )
            dec_bundle = decode_model_attributes_bundle(
                canonical_xyz=canon_a.xyz,
                hash_bytes=enc_bundle["hash_bytes"],
                mlp_h_bytes=enc_bundle["mlp_h_bytes"],
                feature_bytes=enc_bundle["feature_bytes"],
                scaling_bytes=enc_bundle["scaling_bytes"],
                codec_meta=enc_bundle["meta_bytes"],
                device="cuda",
                return_int_cdf_hashes=True,
            )

            self.assertTrue(torch.equal(enc_bundle["feature_symbols"], dec_bundle["feature_symbols"]))
            self.assertTrue(torch.equal(enc_bundle["scaling_symbols"], dec_bundle["scaling_symbols"]))
            self.assertEqual(
                enc_bundle["feature_stats"].int_cdf_hashes,
                dec_bundle["feature_decode_stats"].int_cdf_hashes,
            )
            self.assertEqual(
                enc_bundle["scaling_stats"].int_cdf_hashes,
                dec_bundle["scaling_decode_stats"].int_cdf_hashes,
            )
            self.assertEqual(
                float((enc_bundle["quantized_feature"] - dec_bundle["quantized_feature"]).abs().max().item()),
                0.0,
            )
            self.assertEqual(
                float(
                    (
                        enc_bundle["effective_scaling_controller"]
                        - dec_bundle["effective_scaling_controller"]
                    )
                    .abs()
                    .max()
                    .item()
                ),
                0.0,
            )

    def test_independent_subprocess_decode_with_morton_geometry(self) -> None:
        model = _make_synthetic_model(num_pts=192, seed=55)
        snap = build_geometry_compression_snapshot(model, depth=16, policy="first")
        geo_enc = encode_geometry_snapshot(snap)

        enc_bundle = encode_model_attributes_bundle(
            canonical_xyz=snap.quantized_xyz,
            canonical_feature=snap.abstract_feature,
            canonical_log_scaling=snap.scaling_controller_raw,
            entropy_context=model.entropy_context,
            order_mode="morton_ascending",
            mlp_dtype="float32",
            context_batch_size=64,
            cuda_chunk_size=128,
            return_int_cdf_hashes=True,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            save_attribute_bundle_dir(
                out_dir=tmpdir,
                bundle=enc_bundle,
                geometry_bytes=geo_enc.bitstream,
            )
            out_pt = os.path.join(tmpdir, "decoded.pt")
            cmd = [
                sys.executable,
                "-m",
                "utils.smol_attribute_codec",
                "--bundle-dir",
                tmpdir,
                "--out-pt",
                out_pt,
                "--device",
                "cuda",
                "--return-int-cdf-hashes",
            ]
            proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"Subprocess failed:\n{proc.stderr}")
            self.assertIn("num_gaussians", proc.stdout)

            decoded = torch.load(out_pt, map_location="cpu")
            self.assertTrue(
                torch.equal(decoded["feature_symbols"], enc_bundle["feature_symbols"].cpu())
            )
            self.assertTrue(
                torch.equal(decoded["scaling_symbols"], enc_bundle["scaling_symbols"].cpu())
            )
            self.assertEqual(
                float((decoded["quantized_feature"] - enc_bundle["quantized_feature"].cpu()).abs().max().item()),
                0.0,
            )
            self.assertEqual(
                float(
                    (
                        decoded["effective_scaling_controller"]
                        - enc_bundle["effective_scaling_controller"].cpu()
                    )
                    .abs()
                    .max()
                    .item()
                ),
                0.0,
            )
            self.assertEqual(
                decoded["feature_decode_stats"]["int_cdf_hashes"],
                enc_bundle["feature_stats"].int_cdf_hashes,
            )
            self.assertEqual(
                decoded["scaling_decode_stats"]["int_cdf_hashes"],
                enc_bundle["scaling_stats"].int_cdf_hashes,
            )


if __name__ == "__main__":
    unittest.main()
