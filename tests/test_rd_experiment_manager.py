"""Unit tests for Step 7.2 unified RD protocol configs, provenance, and CLI builders."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import OptimizationParams
from utils.rd_experiment_manager import (
    build_train_command,
    generate_exp_id,
    load_rd_protocol,
    normalize_run_metrics,
    package_hac_bitstreams_for_fair_size,
    prepare_experiment_dir,
    resolve_experiment_config,
    summarize_experiments,
)
from utils.smol_stage_entry import _trainer_config


class TestRDExperimentManager(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = load_rd_protocol()

    def test_load_protocol_contains_expected_datasets_and_methods(self) -> None:
        self.assertEqual(self.bundle["protocol"]["protocol_version"], "1.0")
        self.assertEqual(
            set(self.bundle["datasets"].keys()),
            {"tandt", "deep_blending", "mipnerf360", "nerf_synthetic", "bungeenerf"},
        )
        self.assertEqual(
            list(self.bundle["methods"]["hac_plus"]["rate_points"].keys()),
            ["lmbda_0.004", "lmbda_0.003", "lmbda_0.002", "lmbda_0.001", "lmbda_0.0005"],
        )
        self.assertEqual(
            list(self.bundle["methods"]["smol_gs"]["rate_points"].keys()),
            ["smol_small", "smol_base", "smol_large", "lq_4e-3", "lq_2e-3", "lq_1e-3", "lq_1e-4"],
        )

    def test_hac_plus_command_building_and_mask_lr_cap(self) -> None:
        # MipNeRF360 at lmbda=0.004: 0.0005 * 4 = 0.002 -> capped at 0.0015
        rcfg_mip = resolve_experiment_config(
            self.bundle, "hac_plus", "mipnerf360", "bicycle", "lmbda_0.004"
        )
        self.assertAlmostEqual(rcfg_mip["method_config"]["dataset_params"]["mask_lr_final"], 0.0015)
        cmd_mip = build_train_command(rcfg_mip, exp_dir="/tmp/exp_mip")
        self.assertIn("--representation", cmd_mip)
        self.assertEqual(cmd_mip[cmd_mip.index("--representation") + 1], "hac")
        self.assertEqual(cmd_mip[cmd_mip.index("--mask_lr_final") + 1], "0.0015")

        # BungeeNeRF uses lod=30 and voxel_size=0.0
        rcfg_bun = resolve_experiment_config(
            self.bundle, "hac_plus", "bungeenerf", "amsterdam", "lmbda_0.001"
        )
        cmd_bun = build_train_command(rcfg_bun, exp_dir="/tmp/exp_bun")
        self.assertEqual(cmd_bun[cmd_bun.index("--lod") + 1], "30")
        self.assertEqual(cmd_bun[cmd_bun.index("--voxel_size") + 1], "0.0")

        # Synthetic-NeRF uses white_background=True
        rcfg_syn = resolve_experiment_config(
            self.bundle, "hac_plus", "nerf_synthetic", "lego", "lmbda_0.001"
        )
        cmd_syn = build_train_command(rcfg_syn, exp_dir="/tmp/exp_syn")
        self.assertIn("--white_background", cmd_syn)

    def test_smol_gs_command_building_tracks_a_and_b_and_trainer_lambda_o(self) -> None:
        rcfg_small = resolve_experiment_config(
            self.bundle, "smol_gs", "tandt", "truck", "smol_small"
        )
        cmd_small = build_train_command(rcfg_small, exp_dir="/tmp/exp_smol_small")
        self.assertEqual(cmd_small[cmd_small.index("--representation") + 1], "smol")
        self.assertEqual(float(cmd_small[cmd_small.index("--smol_lambda_opacity") + 1]), 4e-7)
        self.assertEqual(float(cmd_small[cmd_small.index("--smol_lambda_q") + 1]), 5e-4)
        self.assertEqual(cmd_small[cmd_small.index("--smol_opacity_reg_mode") + 1], "full")
        self.assertIn("--smol_opacity_use_checkpoint", cmd_small)
        self.assertEqual(int(cmd_small[cmd_small.index("--smol_opacity_chunk_size") + 1]), 262144)
        self.assertEqual(float(cmd_small[cmd_small.index("--smol_grad_clip_norm") + 1]), 2.0)
        self.assertNotIn("--smol_mlp_grad_clip_norm", cmd_small)
        self.assertIn("--smol_skip_nonfinite_grad", cmd_small)
        self.assertNotIn("--smol_grad_spike_skip_norm", cmd_small)
        self.assertEqual(float(cmd_small[cmd_small.index("--smol_log_scale_max") + 1]), 5.0)
        self.assertEqual(float(cmd_small[cmd_small.index("--smol_log_scale_max_aspect") + 1]), 8.0)
        self.assertIn("--smol_scale_xyz_lr_by_extent", cmd_small)
        self.assertAlmostEqual(float(cmd_small[cmd_small.index("--densify_grad_threshold") + 1]), 0.0002)
        self.assertIn("--smol_no_export_zip", cmd_small)

        rcfg_branch = resolve_experiment_config(
            self.bundle,
            "smol_gs",
            "mipnerf360",
            "room",
            "lq_2e-3",
            start_checkpoint="/tmp/ckpt20k.pth",
            resolution_mode="standard_3dgs",
        )
        cmd_branch = build_train_command(rcfg_branch, exp_dir="/tmp/exp_smol_branch")
        self.assertEqual(cmd_branch[cmd_branch.index("--images") + 1], "images_2")
        self.assertEqual(cmd_branch[cmd_branch.index("-r") + 1], "1")
        self.assertEqual(cmd_branch[cmd_branch.index("--start_checkpoint") + 1], "/tmp/ckpt20k.pth")
        self.assertEqual(float(cmd_branch[cmd_branch.index("--smol_lambda_q") + 1]), 2e-3)

        # Verify _trainer_config propagates custom lambda_opacity into schedule & opacity_reg
        p_opt = argparse.ArgumentParser()
        op_grp = OptimizationParams(p_opt)
        opt = op_grp.extract(p_opt.parse_args([]))
        dataset = argparse.Namespace(white_background=False)
        tcfg = _trainer_config(
            opt=opt,
            dataset=dataset,
            seed=0,
            opacity_chunk_size=1024,
            opacity_use_checkpoint=False,
            num_train_cameras=10,
            scene_radius=1.0,
            lambda_q=2e-3,
            lambda_opacity=1e-7,
        )
        self.assertAlmostEqual(tcfg.schedule.lambda_opacity, 1e-7, places=15)
        self.assertAlmostEqual(tcfg.opacity_reg.lambda_opacity, 1e-7, places=15)
        self.assertAlmostEqual(tcfg.schedule.lambda_q, 2e-3, places=12)

    def test_smol_gs_solidified_base_flags(self) -> None:
        # Indoor scene resolves indoor profile (mo=0.022, scale_max=3.0, aspect=6.0)
        rcfg_in = resolve_experiment_config(
            self.bundle, "smol_gs", "mipnerf360", "room", "smol_base"
        )
        self.assertEqual(rcfg_in["scene_config"]["scene_profile"], "indoor")
        cmd = build_train_command(rcfg_in, exp_dir="/tmp/exp_smol_base_in")
        self.assertEqual(int(cmd[cmd.index("--smol_compaction_prune_interval") + 1]), 500)
        self.assertEqual(cmd[cmd.index("--smol_opacity_avg_mode") + 1], "visible")
        self.assertAlmostEqual(float(cmd[cmd.index("--smol_compaction_min_opacity") + 1]), 0.022)
        self.assertEqual(cmd[cmd.index("--smol_rate_loss_norm_mode") + 1], "per_element")
        self.assertEqual(int(cmd[cmd.index("--smol_feature_nll_start_step") + 1]), 22000)
        self.assertAlmostEqual(float(cmd[cmd.index("--smol_q_base_feature") + 1]), 0.11)
        self.assertAlmostEqual(float(cmd[cmd.index("--smol_q_base_scaling") + 1]), 0.025)
        self.assertEqual(cmd[cmd.index("--smol_aabb_update_mode") + 1], "frozen")
        self.assertEqual(cmd[cmd.index("--smol_aabb_oob_policy") + 1], "clamp")
        self.assertIn("--smol_octree_input_centered", cmd)
        self.assertAlmostEqual(float(cmd[cmd.index("--smol_mlp_oct_bias_init") + 1]), 0.1)
        self.assertEqual(cmd[cmd.index("--smol_mlp_oct_activation") + 1], "leaky_relu")
        self.assertAlmostEqual(float(cmd[cmd.index("--smol_mlp_oct_leaky_slope") + 1]), 0.01)
        self.assertIn("--smol_scale_xyz_lr_by_extent", cmd)
        self.assertAlmostEqual(float(cmd[cmd.index("--densify_grad_threshold") + 1]), 0.0002)
        self.assertAlmostEqual(float(cmd[cmd.index("--smol_log_scale_max") + 1]), 3.0)
        self.assertAlmostEqual(float(cmd[cmd.index("--smol_log_scale_max_aspect") + 1]), 6.0)
        self.assertIn("--smol_no_export_zip", cmd)

        # Outdoor scene resolves outdoor profile (mo=0.028, scale_max=5.0, aspect=8.0)
        rcfg_out = resolve_experiment_config(
            self.bundle, "smol_gs", "mipnerf360", "flowers", "smol_base"
        )
        self.assertEqual(rcfg_out["scene_config"]["scene_profile"], "outdoor")
        cmd_out = build_train_command(rcfg_out, exp_dir="/tmp/exp_smol_base_out")
        self.assertAlmostEqual(float(cmd_out[cmd_out.index("--smol_compaction_min_opacity") + 1]), 0.028)
        self.assertAlmostEqual(float(cmd_out[cmd_out.index("--smol_log_scale_max") + 1]), 5.0)
        self.assertAlmostEqual(float(cmd_out[cmd_out.index("--smol_log_scale_max_aspect") + 1]), 8.0)
        self.assertIn("--smol_scale_xyz_lr_by_extent", cmd_out)

        # Non-profiled dataset keeps default mo=0.028, scale_max=5.0, aspect=8.0
        rcfg_tnt = resolve_experiment_config(
            self.bundle, "smol_gs", "tandt", "truck", "smol_base"
        )
        self.assertIsNone(rcfg_tnt["scene_config"]["scene_profile"])
        cmd_tnt = build_train_command(rcfg_tnt, exp_dir="/tmp/exp_smol_tnt")
        self.assertAlmostEqual(float(cmd_tnt[cmd_tnt.index("--smol_compaction_min_opacity") + 1]), 0.028)
        self.assertAlmostEqual(float(cmd_tnt[cmd_tnt.index("--smol_log_scale_max") + 1]), 5.0)
        self.assertAlmostEqual(float(cmd_tnt[cmd_tnt.index("--smol_log_scale_max_aspect") + 1]), 8.0)

    def test_normalize_run_metrics_nozip_smol_gs(self) -> None:
        ts = datetime.datetime(2026, 12, 10, 3, 0, 0, tzinfo=datetime.timezone.utc)
        cfg = resolve_experiment_config(self.bundle, "smol_gs", "mipnerf360", "bonsai", "smol_base")
        exp_id = generate_exp_id(cfg, timestamp=ts)
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = build_train_command(cfg, os.path.join(tmpdir, exp_id))
            paths = prepare_experiment_dir(tmpdir, exp_id, cfg, cmd, mode="dry_run")
            nozip_path = os.path.join(paths["metrics"], "nozip_rd_eval.json")
            with open(nozip_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "num_gaussians": 472756,
                        "size_accounting": {"total_bitstream_bytes": 4852810},
                        "metrics": {
                            "psnr_f32": 32.952,
                            "psnr_u8": 32.940,
                            "ssim_f32": 0.943,
                            "ssim_u8": 0.942,
                            "lpips_vgg_norm_true_f32": 0.266,
                            "lpips_vgg_norm_true_u8": 0.258,
                            "inria_lpips_vgg_f32": 0.213,
                            "inria_lpips_vgg_u8": 0.209,
                            "rendering_fps": 92.5,
                        },
                    },
                    handle,
                )
            row = normalize_run_metrics(paths["exp_dir"], method="smol_gs")
            self.assertIsNone(row["zip_path"])
            self.assertEqual(row["size_bytes_bitstream"], 4852810)
            self.assertAlmostEqual(row["size_mb_decimal"], 4.85281)
            self.assertAlmostEqual(row["psnr_f32"], 32.952)
            self.assertAlmostEqual(row["inria_lpips_f32"], 0.213)
            self.assertAlmostEqual(row["lpips_f32"], 0.266)

    def test_unique_exp_id_provenance_packaging_and_summarize(self) -> None:
        ts = datetime.datetime(2026, 12, 6, 12, 0, 0, tzinfo=datetime.timezone.utc)
        c1 = resolve_experiment_config(self.bundle, "smol_gs", "tandt", "truck", "smol_base")
        c2 = resolve_experiment_config(self.bundle, "smol_gs", "tandt", "truck", "smol_small")
        id1 = generate_exp_id(c1, timestamp=ts)
        id2 = generate_exp_id(c2, timestamp=ts)
        self.assertNotEqual(id1, id2)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Dry-run Smol-GS dir + synthetic rd_summary.json
            cmd1 = build_train_command(c1, os.path.join(tmpdir, id1))
            paths1 = prepare_experiment_dir(tmpdir, id1, c1, cmd1, mode="dry_run")
            self.assertTrue(os.path.isfile(paths1["resolved_config_json"]))
            self.assertTrue(os.path.isfile(paths1["registry_file"]))
            with open(paths1["resolved_config_json"], "r", encoding="utf-8") as handle:
                resolved_doc = json.load(handle)
            self.assertIn("git_head", resolved_doc["provenance"])
            self.assertEqual(resolved_doc["exp_id"], id1)

            with open(os.path.join(paths1["exp_dir"], "rd_summary.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "num_gaussians": 1000,
                        "zip_path": os.path.join(paths1["exp_dir"], "smol_model_float16.zip"),
                        "size_breakdown": {
                            "final_zip": {"bytes": 250000},
                            "components_uncompressed": {"uncompressed_package_total": {"bytes": 300000}},
                        },
                        "isolated_eval": {
                            "psnr": 27.1,
                            "ssim": 0.91,
                            "lpips": 0.12,
                            "rendering_fps": 120.0,
                            "png_uint8_metrics": {"psnr": 27.08, "ssim": 0.909, "lpips": 0.121},
                        },
                    },
                    handle,
                )
            m1 = normalize_run_metrics(paths1["exp_dir"], method="smol_gs")
            self.assertEqual(m1["size_bytes_final_zip"], 250000)
            self.assertAlmostEqual(m1["psnr_png_u8"], 27.08)

            # 2. Synthetic HAC++ dir + fair zip packaging + normalize
            c_hac = resolve_experiment_config(self.bundle, "hac_plus", "tandt", "truck", "lmbda_0.004")
            id_hac = generate_exp_id(c_hac, timestamp=ts)
            cmd_hac = build_train_command(c_hac, os.path.join(tmpdir, id_hac))
            paths_hac = prepare_experiment_dir(tmpdir, id_hac, c_hac, cmd_hac, mode="dry_run")
            exp_hac = paths_hac["exp_dir"]
            os.makedirs(os.path.join(exp_hac, "bitstreams"), exist_ok=True)
            os.makedirs(os.path.join(exp_hac, "point_cloud", "iteration_30000"), exist_ok=True)
            with open(os.path.join(exp_hac, "bitstreams", "feat_0.b"), "wb") as f:
                f.write(b"\x01\x02" * 1024)
            with open(os.path.join(exp_hac, "point_cloud", "iteration_30000", "checkpoint.pth"), "wb") as f:
                f.write(b"\x03\x04" * 512)
            with open(os.path.join(exp_hac, "results.json"), "w", encoding="utf-8") as f:
                json.dump({"ours_30000": {"PSNR": 25.5, "SSIM": 0.88, "LPIPS": 0.15}}, f)
            with open(os.path.join(exp_hac, "outputs.log"), "w", encoding="utf-8") as f:
                f.write("2026-12-06 - INFO: Test FPS: 95.5\n")

            m_hac = normalize_run_metrics(exp_hac, method="hac_plus")
            self.assertTrue(os.path.isfile(m_hac["zip_path"]))
            with zipfile.ZipFile(m_hac["zip_path"], "r") as zf:
                self.assertIn("bitstreams/feat_0.b", zf.namelist())
                self.assertIn("mlp_checkpoint.pth", zf.namelist())

            out_csv = os.path.join(tmpdir, "rd_summary.csv")
            out_json = os.path.join(tmpdir, "rd_summary.json")
            rows = summarize_experiments(tmpdir, out_csv=out_csv, out_json=out_json)
            self.assertEqual(len(rows), 2)
            self.assertTrue(os.path.isfile(out_csv))
            self.assertTrue(os.path.isfile(out_json))

    def test_mipnerf360_default_outdoor_indoor_resolution_modes(self) -> None:
        outdoor_scenes = ("bicycle", "garden", "stump", "flowers", "treehill")
        indoor_scenes = ("room", "counter", "kitchen", "bonsai")

        for method, rate_point in (("smol_gs", "smol_base"), ("hac_plus", "lmbda_0.004")):
            for scene in outdoor_scenes:
                rcfg_def = resolve_experiment_config(self.bundle, method, "mipnerf360", scene, rate_point)
                self.assertEqual(rcfg_def["scene_config"]["images"], "images_4")
                self.assertEqual(rcfg_def["scene_config"]["resolution"], 1)
                cmd_def = build_train_command(rcfg_def, exp_dir=f"/tmp/exp_{method}_{scene}")
                self.assertEqual(cmd_def[cmd_def.index("--images") + 1], "images_4")
                self.assertEqual(cmd_def[cmd_def.index("-r") + 1], "1")

                rcfg_std = resolve_experiment_config(
                    self.bundle, method, "mipnerf360", scene, rate_point, resolution_mode="standard_3dgs"
                )
                self.assertEqual(rcfg_std["scene_config"]["images"], "images_4")
                self.assertEqual(rcfg_std["scene_config"]["resolution"], 1)

                rcfg_cap = resolve_experiment_config(
                    self.bundle, method, "mipnerf360", scene, rate_point, resolution_mode="hac_1600cap"
                )
                self.assertEqual(rcfg_cap["scene_config"]["images"], "images")
                self.assertEqual(rcfg_cap["scene_config"]["resolution"], -1)

            for scene in indoor_scenes:
                rcfg_def = resolve_experiment_config(self.bundle, method, "mipnerf360", scene, rate_point)
                self.assertEqual(rcfg_def["scene_config"]["images"], "images_2")
                self.assertEqual(rcfg_def["scene_config"]["resolution"], 1)
                cmd_def = build_train_command(rcfg_def, exp_dir=f"/tmp/exp_{method}_{scene}")
                self.assertEqual(cmd_def[cmd_def.index("--images") + 1], "images_2")
                self.assertEqual(cmd_def[cmd_def.index("-r") + 1], "1")

                rcfg_std = resolve_experiment_config(
                    self.bundle, method, "mipnerf360", scene, rate_point, resolution_mode="standard_3dgs"
                )
                self.assertEqual(rcfg_std["scene_config"]["images"], "images_2")
                self.assertEqual(rcfg_std["scene_config"]["resolution"], 1)

                rcfg_cap = resolve_experiment_config(
                    self.bundle, method, "mipnerf360", scene, rate_point, resolution_mode="hac_1600cap"
                )
                self.assertEqual(rcfg_cap["scene_config"]["images"], "images")
                self.assertEqual(rcfg_cap["scene_config"]["resolution"], -1)

        # Non-mipnerf360 datasets remain unaffected.
        rcfg_tnt = resolve_experiment_config(self.bundle, "smol_gs", "tandt", "truck", "smol_base")
        self.assertEqual(rcfg_tnt["scene_config"]["images"], "images")
        self.assertEqual(rcfg_tnt["scene_config"]["resolution"], 1)
        rcfg_db = resolve_experiment_config(self.bundle, "hac_plus", "deep_blending", "drjohnson", "lmbda_0.004")
        self.assertEqual(rcfg_db["scene_config"]["images"], "images")
        self.assertEqual(rcfg_db["scene_config"]["resolution"], 1)


if __name__ == "__main__":
    unittest.main()
