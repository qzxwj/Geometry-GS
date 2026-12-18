"""Regression tests for Geometry-GS release configuration, aliases, and CLI entry points."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts import eval_geometry_gs, eval_smol_nozip, run_mipnerf360_geometry_gs
from utils.rd_experiment_manager import (
    SUPPORTED_METHODS,
    build_train_command,
    load_rd_protocol,
    resolve_experiment_config,
)


class TestGeometryGSRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = load_rd_protocol()

    def test_protocol_registers_geometry_gs_and_keeps_baselines(self) -> None:
        self.assertIn("geometry_gs", SUPPORTED_METHODS)
        self.assertIn("geometry_gs", self.bundle["methods"])
        self.assertIn("smol_gs", self.bundle["methods"])
        self.assertIn("geometry_gs_step1", self.bundle["methods"])
        self.assertIn("hac_plus", self.bundle["methods"])
        self.assertEqual(
            list(self.bundle["methods"]["geometry_gs"]["rate_points"].keys()),
            ["geometry_base", "geometry_compact", "geometry_hq", "geometry_1gmm_d1"],
        )

    def test_geometry_gs_emits_all_five_innovations_and_unified_threshold(self) -> None:
        cmds = {}
        for scene in ("kitchen", "room", "bicycle"):
            rcfg = resolve_experiment_config(
                bundle=self.bundle,
                method="geometry_gs",
                dataset_name="mipnerf360",
                scene_name=scene,
                rate_point="geometry_base",
                seed=0,
            )
            cmd = build_train_command(rcfg, exp_dir=f"/tmp/exp_geom_{scene}")
            cmds[scene] = cmd

            # Representation alias
            self.assertEqual(cmd[cmd.index("--representation") + 1], "geometry_gs")

            # Innovation 1: explicit physical log-scale decoupling
            self.assertIn("--no_smol_use_mlp_scaling", cmd)
            self.assertEqual(cmd[cmd.index("--smol_scale_param_mode") + 1], "unordered_log")
            self.assertAlmostEqual(float(cmd[cmd.index("--smol_q_base_scaling") + 1]), 0.04)

            # Innovation 2: explicit static rotation + O24 Rodrigues coding
            self.assertIn("--smol_use_explicit_rotation", cmd)
            self.assertEqual(cmd[cmd.index("--smol_rotation_canon_domain") + 1], "o24")
            self.assertAlmostEqual(float(cmd[cmd.index("--smol_q_base_rotation") + 1]), 0.08)
            self.assertEqual(int(cmd[cmd.index("--smol_rate_loss_ref_channels") + 1]), 11)

            # Innovation 3: single-layer surface compactness along rays
            self.assertEqual(cmd[cmd.index("--smol_opacity_reg_penalty") + 1], "exp_cap")
            self.assertAlmostEqual(float(cmd[cmd.index("--smol_opacity_reg_cap_tau") + 1]), 0.20)
            self.assertAlmostEqual(float(cmd[cmd.index("--smol_depth_var_lambda") + 1]), 0.002)
            self.assertEqual(int(cmd[cmd.index("--smol_depth_var_start_step") + 1]), 15000)
            self.assertEqual(int(cmd[cmd.index("--smol_depth_var_end_step") + 1]), 30000)

            # Innovation 4: 3-level causal hierarchical GMKC entropy context model
            self.assertEqual(
                cmd[cmd.index("--smol_entropy_context_mode") + 1], "hier_qkv_geom"
            )

            # Innovation 5: unified exact CUDA D_L1 compaction pruning + rate budget reallocation
            self.assertEqual(cmd[cmd.index("--smol_stage3_prune_mode") + 1], "d_l1_abs")
            self.assertAlmostEqual(float(cmd[cmd.index("--smol_stage3_d1_threshold") + 1]), 9e-8, places=15)
            self.assertAlmostEqual(float(cmd[cmd.index("--smol_lambda_q") + 1]), 5e-4, places=12)
            self.assertNotIn("--smol_compaction_min_opacity", cmd)

        # Verify outdoor vs indoor only differ in image dir / scale safety clamp, NOT pruning threshold
        self.assertEqual(cmds["kitchen"][cmds["kitchen"].index("--images") + 1], "images_2")
        self.assertEqual(cmds["bicycle"][cmds["bicycle"].index("--images") + 1], "images_4")
        self.assertEqual(
            cmds["kitchen"][cmds["kitchen"].index("--smol_stage3_d1_threshold") + 1],
            cmds["bicycle"][cmds["bicycle"].index("--smol_stage3_d1_threshold") + 1],
        )

    def test_geometry_gs_rate_point_overrides(self) -> None:
        rcfg_compact = resolve_experiment_config(
            bundle=self.bundle,
            method="geometry_gs",
            dataset_name="mipnerf360",
            scene_name="room",
            rate_point="geometry_compact",
        )
        cmd_compact = build_train_command(rcfg_compact, exp_dir="/tmp/exp_geom_compact")
        self.assertAlmostEqual(float(cmd_compact[cmd_compact.index("--smol_lambda_q") + 1]), 2e-3, places=12)
        self.assertEqual(
            cmd_compact[cmd_compact.index("--smol_entropy_context_mode") + 1], "hier_qkv_geom"
        )

        rcfg_1gmm = resolve_experiment_config(
            bundle=self.bundle,
            method="geometry_gs",
            dataset_name="mipnerf360",
            scene_name="room",
            rate_point="geometry_1gmm_d1",
        )
        cmd_1gmm = build_train_command(rcfg_1gmm, exp_dir="/tmp/exp_geom_1gmm")
        self.assertEqual(
            cmd_1gmm[cmd_1gmm.index("--smol_entropy_context_mode") + 1], "hier_qkv_geom"
        )
        self.assertEqual(cmd_1gmm[cmd_1gmm.index("--smol_stage3_prune_mode") + 1], "d_l1_abs")

    def test_train_py_accepts_geometry_gs_representation_alias(self) -> None:
        train_path = os.path.join(REPO_ROOT, "train.py")
        with open(train_path, "r", encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn('if representation in ("geometry_gs", "geometry-gs"):', source)
        self.assertIn('if representation != "smol":', source)

        # Verify every CLI flag emitted by build_train_command for geometry_gs parses cleanly
        # with train.py's actual ArgumentParser.
        from argparse import ArgumentParser
        from arguments import ModelParams, OptimizationParams, PipelineParams

        start = source.index('if __name__ == "__main__":')
        end = source.index("args = parser.parse_args(sys.argv[1:])", start)
        block = source[start:end]
        lines = block.splitlines()[1:]
        trimmed = "\n".join(line[4:] if line.startswith("    ") else line for line in lines)
        ns = {
            "ArgumentParser": ArgumentParser,
            "ModelParams": ModelParams,
            "OptimizationParams": OptimizationParams,
            "PipelineParams": PipelineParams,
        }
        exec(trimmed, ns)
        parser = ns["parser"]

        for rate_point in ("geometry_base", "geometry_compact", "geometry_hq", "geometry_1gmm_d1"):
            rcfg = resolve_experiment_config(
                bundle=self.bundle,
                method="geometry_gs",
                dataset_name="mipnerf360",
                scene_name="room",
                rate_point=rate_point,
                seed=0,
            )
            cmd = build_train_command(rcfg, exp_dir="/tmp/exp_geom_parse")
            parsed = parser.parse_args(cmd[2:])
            self.assertEqual(parsed.representation, "geometry_gs")
            self.assertFalse(parsed.smol_use_mlp_scaling)
            self.assertTrue(parsed.smol_use_explicit_rotation)
            self.assertEqual(parsed.smol_rotation_canon_domain, "o24")
            self.assertEqual(parsed.smol_stage3_prune_mode, "d_l1_abs")
            self.assertAlmostEqual(parsed.smol_opacity_reg_cap_tau, 0.20)
            self.assertAlmostEqual(parsed.smol_depth_var_lambda, 0.002)

    def test_eval_geometry_gs_delegates_to_eval_smol_nozip(self) -> None:
        self.assertIs(eval_geometry_gs.main, eval_smol_nozip.main)
        self.assertIs(eval_geometry_gs.evaluate_ckpt_nozip, eval_smol_nozip.evaluate_ckpt_nozip)

        proc = subprocess.run(
            [sys.executable, os.path.join(REPO_ROOT, "scripts/eval_geometry_gs.py"), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--ckpt-path", proc.stdout)
        self.assertIn("--mlp-dtype", proc.stdout)

    def test_run_mipnerf360_geometry_gs_parser_defaults(self) -> None:
        args = run_mipnerf360_geometry_gs.build_parser().parse_args([])
        self.assertEqual(args.rate_point, "geometry_base")
        self.assertEqual(args.seed, 0)
        self.assertIn("kitchen", args.scenes)
        self.assertIn("room", args.scenes)
        self.assertIn("bicycle", args.scenes)

    def test_export_training_curve_csv_records_loss_psnr_and_gaussians(self) -> None:
        import csv
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "stage_log.jsonl"
            out_csv = Path(td) / "training_curve.csv"
            samples = [
                {
                    "global_step": 50,
                    "current_stage": "WARMUP",
                    "total_loss": 0.25,
                    "recon_loss": 0.25,
                    "l1_loss": 0.20,
                    "ssim_loss": 0.45,
                    "train_psnr": 14.5,
                    "test_psnr": None,
                    "num_gaussians": 100000,
                    "num_added": 0,
                    "num_pruned": 0,
                    "iter_time_ms": 35.0,
                },
                {
                    "global_step": 2500,
                    "current_stage": "DENSIFICATION",
                    "total_loss": 0.05,
                    "recon_loss": 0.048,
                    "l1_loss": 0.03,
                    "ssim_loss": 0.12,
                    "weighted_opacity_loss": 0.002,
                    "train_psnr": 27.1,
                    "test_psnr": 26.8,
                    "num_gaussians": 320000,
                    "num_added": 12000,
                    "num_pruned": 500,
                    "iter_time_ms": 50.0,
                },
            ]
            with open(log_path, "w", encoding="utf-8") as fh:
                for s in samples:
                    fh.write(json.dumps(s) + "\n")
            rows = run_mipnerf360_geometry_gs.export_training_curve_csv(
                log_path, out_csv, total_train_time_sec=1234.5
            )
            self.assertEqual(len(rows), 2)
            with open(out_csv, "r", encoding="utf-8", newline="") as fh:
                parsed = list(csv.DictReader(fh))
            self.assertEqual(len(parsed), 2)
            self.assertEqual(parsed[0]["iteration"], "50")
            self.assertEqual(parsed[0]["num_gaussians"], "100000")
            self.assertEqual(parsed[0]["test_psnr"], "")
            self.assertEqual(parsed[0]["total_train_time_sec"], "1234.5")
            self.assertEqual(parsed[1]["iteration"], "2500")
            self.assertEqual(parsed[1]["test_psnr"], "26.8")
            self.assertEqual(parsed[1]["num_gaussians"], "320000")
            self.assertEqual(parsed[1]["total_train_time_sec"], "1234.5")


if __name__ == "__main__":
    unittest.main()
