"""Regression tests for Geometry-GS release configuration and CLI entry points."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts import run_mipnerf360_geometry_gs
from utils.rd_experiment_manager import (
    SUPPORTED_METHODS,
    build_train_command,
    load_rd_protocol,
    resolve_experiment_config,
)


class TestGeometryGSRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = load_rd_protocol()

    def test_protocol_registers_geometry_gs(self) -> None:
        self.assertEqual(SUPPORTED_METHODS, ("geometry_gs",))
        self.assertEqual(list(self.bundle["methods"].keys()), ["geometry_gs"])
        self.assertEqual(
            list(self.bundle["methods"]["geometry_gs"]["rate_points"].keys()),
            ["geometry_base", "geometry_compact", "geometry_hq"],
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
            self.assertIn("--no_use_mlp_scaling", cmd)
            self.assertEqual(cmd[cmd.index("--scale_param_mode") + 1], "unordered_log")
            self.assertAlmostEqual(float(cmd[cmd.index("--q_base_scaling") + 1]), 0.04)

            # Innovation 2: explicit static rotation + O24 Rodrigues coding
            self.assertIn("--use_explicit_rotation", cmd)
            self.assertEqual(cmd[cmd.index("--rotation_canon_domain") + 1], "o24")
            self.assertAlmostEqual(float(cmd[cmd.index("--q_base_rotation") + 1]), 0.08)
            self.assertEqual(int(cmd[cmd.index("--rate_loss_ref_channels") + 1]), 11)

            # Innovation 3: single-layer surface compactness along rays
            self.assertEqual(cmd[cmd.index("--opacity_reg_penalty") + 1], "exp_cap")
            self.assertAlmostEqual(float(cmd[cmd.index("--opacity_reg_cap_tau") + 1]), 0.20)
            self.assertAlmostEqual(float(cmd[cmd.index("--depth_var_lambda") + 1]), 0.002)
            self.assertEqual(int(cmd[cmd.index("--depth_var_start_step") + 1]), 15000)
            self.assertEqual(int(cmd[cmd.index("--depth_var_end_step") + 1]), 30000)
            self.assertEqual(int(cmd[cmd.index("--depth_var_interval") + 1]), 4)

            # Innovation 4: 3-level causal hierarchical GMKC entropy context model + SCU K=4
            self.assertEqual(
                cmd[cmd.index("--entropy_context_mode") + 1], "hier_geom"
            )
            self.assertEqual(int(cmd[cmd.index("--pos_hidden_dim") + 1]), 16)
            self.assertEqual(int(cmd[cmd.index("--cross_k") + 1]), 8)
            self.assertEqual(cmd[cmd.index("--cross_attn_mode") + 1], "maha_kernel")
            self.assertIn("--hier_feature_context", cmd)
            self.assertIn("--hier_local_rot_frame", cmd)
            self.assertEqual(int(cmd[cmd.index("--topology_refresh_interval") + 1]), 500)
            self.assertEqual(int(cmd[cmd.index("--entropy_update_interval") + 1]), 4)
            self.assertEqual(int(cmd[cmd.index("--entropy_dense_warmup_steps") + 1]), 200)
            self.assertEqual(cmd[cmd.index("--scu_cached_rot_mode") + 1], "local_d2")

            # Innovation 5: unified exact CUDA D_L1 pruning (Stage 2 + Stage 3) + rate budget reallocation
            self.assertEqual(int(cmd[cmd.index("--stage2_d1_start_step") + 1]), 2000)
            self.assertEqual(int(cmd[cmd.index("--stage2_d1_interval") + 1]), 1500)
            self.assertEqual(int(cmd[cmd.index("--stage2_d1_stop_step") + 1]), 12500)
            self.assertAlmostEqual(float(cmd[cmd.index("--stage2_d1_threshold") + 1]), 2e-8, places=15)
            self.assertEqual(cmd[cmd.index("--stage3_prune_mode") + 1], "d_l1_abs")
            self.assertAlmostEqual(float(cmd[cmd.index("--stage3_d1_threshold") + 1]), 6.5e-8, places=15)
            self.assertAlmostEqual(float(cmd[cmd.index("--lambda_q") + 1]), 5e-4, places=12)
            self.assertNotIn("--compaction_min_opacity", cmd)

        # Verify outdoor vs indoor only differ in image dir / scale safety clamp, NOT pruning threshold
        self.assertEqual(cmds["kitchen"][cmds["kitchen"].index("--images") + 1], "images_2")
        self.assertEqual(cmds["bicycle"][cmds["bicycle"].index("--images") + 1], "images_4")
        self.assertEqual(
            cmds["kitchen"][cmds["kitchen"].index("--stage3_d1_threshold") + 1],
            cmds["bicycle"][cmds["bicycle"].index("--stage3_d1_threshold") + 1],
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
        self.assertAlmostEqual(float(cmd_compact[cmd_compact.index("--lambda_q") + 1]), 2e-3, places=12)
        self.assertEqual(
            cmd_compact[cmd_compact.index("--entropy_context_mode") + 1], "hier_geom"
        )

    def test_train_py_accepts_geometry_gs_representation(self) -> None:
        train_path = os.path.join(REPO_ROOT, "train.py")
        with open(train_path, "r", encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn('if representation not in ("geometry_gs", "geometry-gs"):', source)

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

        for rate_point in ("geometry_base", "geometry_compact", "geometry_hq"):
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
            self.assertFalse(parsed.use_mlp_scaling)
            self.assertTrue(parsed.use_explicit_rotation)
            self.assertEqual(parsed.rotation_canon_domain, "o24")
            self.assertEqual(parsed.stage3_prune_mode, "d_l1_abs")
            self.assertAlmostEqual(parsed.opacity_reg_cap_tau, 0.20)
            self.assertAlmostEqual(parsed.depth_var_lambda, 0.002)
            self.assertEqual(parsed.entropy_context_mode, "hier_geom")
            self.assertEqual(parsed.pos_hidden_dim, 16)
            self.assertEqual(parsed.cross_k, 8)
            self.assertEqual(parsed.cross_attn_mode, "maha_kernel")
            self.assertTrue(parsed.hier_feature_context)
            self.assertTrue(parsed.hier_local_rot_frame)
            self.assertEqual(parsed.topology_refresh_interval, 500)
            self.assertEqual(parsed.entropy_update_interval, 4)
            self.assertEqual(parsed.entropy_dense_warmup_steps, 200)
            self.assertEqual(parsed.scu_cached_rot_mode, "local_d2")

    def test_eval_geometry_gs_cli_help(self) -> None:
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
