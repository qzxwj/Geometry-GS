"""Unit tests for Phase 2 opt-in ablation hooks (Exp A, Exp B, Exp C)."""

from __future__ import annotations

from dataclasses import replace as dataclass_replace
import unittest

import torch

from scene.smol_attribute_decoder import SmolAttributeDecoder
from scene.smol_gaussian_model import SmolGaussianModel
from utils.smol_adc import SmolPruningConfig, select_pruning_candidates
from utils.smol_coordinate_compression import (
    SmolCoordinateCompressionConfig,
    SmolCoordinateCompressionHooks,
)
from utils.smol_entropy_model import SmolEntropyContextConfig, SmolProbabilityMLPConfig
from utils.smol_feature_compression import (
    SmolFeatureCompressionConfig,
    SmolFeatureCompressionHooks,
)
from utils.smol_package_codec import deserialize_decoder_mlps, serialize_decoder_mlps
from utils.smol_quantization import SmolQuantizationConfig, compute_gaussian_nll_rate_loss
from utils.smol_scheduler import SmolStageScheduleConfig, SmolStageScheduler, SmolStageTrainer, SmolTrainerConfig


class _DummyOptArgs:
    smol_xyz_lr_init = 0.0002
    smol_xyz_lr_final = 1e-5
    smol_xyz_lr_max_steps = 30_000
    smol_feature_lr_init = 0.0075
    smol_feature_lr_final = 0.0075
    smol_feature_lr_max_steps = 30_000
    smol_scaling_ctrl_lr_init = 0.01
    smol_scaling_ctrl_lr_final = 0.002
    smol_scaling_ctrl_lr_max_steps = 30_000
    smol_mlp_opacity_lr_init = 0.002
    smol_mlp_opacity_lr_final = 2e-5
    smol_mlp_color_lr_init = 0.008
    smol_mlp_color_lr_final = 5e-5
    smol_mlp_rotation_lr_init = 0.004
    smol_mlp_rotation_lr_final = 0.004
    smol_mlp_scaling_lr_init = 0.004
    smol_mlp_scaling_lr_final = 0.004
    smol_mlp_oct_lr_init = 0.008
    smol_mlp_oct_lr_final = 0.008
    smol_mlp_lr_max_steps = 30_000


def _make_dummy_model(num_pts: int = 8, device: str = "cpu", **kwargs) -> SmolGaussianModel:
    model = SmolGaussianModel(positional_encoding="octree", device=device, **kwargs)
    xyz = torch.linspace(-1.0, 1.0, num_pts * 3, device=device).view(num_pts, 3)
    feat = torch.randn(num_pts, 8, device=device) * 0.1
    scale = torch.zeros(num_pts, 3, device=device)
    model._xyz = torch.nn.Parameter(xyz, requires_grad=True)
    model._feature = torch.nn.Parameter(feat, requires_grad=True)
    model._scaling_controller = torch.nn.Parameter(scale, requires_grad=True)
    model.init_adc_state(num_pts)
    model.training_setup(_DummyOptArgs())
    return model


class TestPhase2AblationHooks(unittest.TestCase):
    def test_exp_a_window_steps_opacity_pruning(self) -> None:
        model = _make_dummy_model(num_pts=4, device="cpu")
        model.observation_steps.fill_(1000)
        model.consecutive_invisible_steps.zero_()
        # Point 0: observed 2 times with sum 1.0 -> visible mean 0.5, window mean 1.0/500 = 0.002 (<0.005)
        model.opacity_count[0, 0] = 2
        model.opacity_accum[0, 0] = 1.0
        # Point 1: unobserved (count=0, accum=0.0) -> visible skips (<5), window mean 0.0 (<0.005)
        model.opacity_count[1, 0] = 0
        model.opacity_accum[1, 0] = 0.0
        # Point 2: observed 10 times with sum 5.0 -> visible mean 0.5, window mean 0.01 (>=0.005)
        model.opacity_count[2, 0] = 10
        model.opacity_accum[2, 0] = 5.0
        # Point 3: observed 10 times with sum 0.02 -> visible mean 0.002, window mean 0.00004 (<0.005)
        model.opacity_count[3, 0] = 10
        model.opacity_accum[3, 0] = 0.02

        vis_sel = select_pruning_candidates(
            model,
            config=SmolPruningConfig(opacity_threshold=0.005, min_opacity_observations=5, opacity_avg_mode="visible"),
        )
        self.assertEqual(vis_sel["prune_mask"].tolist(), [False, False, False, True])

        win_sel = select_pruning_candidates(
            model,
            config=SmolPruningConfig(opacity_threshold=0.005, min_opacity_observations=5, opacity_avg_mode="window_steps"),
            window_steps=500,
        )
        self.assertEqual(win_sel["prune_mask"].tolist(), [True, True, False, True])
        self.assertAlmostEqual(float(win_sel["average_opacity"][0].item()), 0.002, places=6)
        self.assertAlmostEqual(float(win_sel["average_opacity"][1].item()), 0.0, places=6)

    def test_exp_a_compaction_prune_interval(self) -> None:
        default_cfg = SmolStageScheduleConfig()
        self.assertNotIn("compaction_prune_interval", default_cfg.to_dict())

        cfg = SmolStageScheduleConfig(compaction_prune_interval=500)
        self.assertEqual(cfg.to_dict()["compaction_prune_interval"], 500)
        self.assertEqual(SmolStageScheduleConfig.from_dict(cfg.to_dict()).compaction_prune_interval, 500)

        sched = SmolStageScheduler(cfg)
        stage2_prunes = []
        stage3_prunes = []
        for step in range(cfg.compaction_end):
            dec = sched.get_stage_info(step)
            ev = sched.evaluate_adc_events(dec, step + 1)
            if ev["should_prune"]:
                if step < cfg.densification_end:
                    stage2_prunes.append(step + 1)
                else:
                    stage3_prunes.append(step + 1)
        # Stage 2 still prunes every 100 steps (600..15000)
        self.assertEqual(stage2_prunes[:3], [600, 700, 800])
        self.assertEqual(stage2_prunes[-1], 15000)
        # Stage 3 prunes strictly every 500 steps
        self.assertEqual(stage3_prunes, [15500, 16000, 16500, 17000, 17500, 18000, 18500, 19000, 19500, 20000])

    def test_exp_b_per_element_nll_norm(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for SmolBinaryHashGrid")
        dev = "cuda"
        f = torch.randn(16, 8, device=dev)
        s = torch.randn(16, 3, device=dev)
        mlp_cfg = SmolProbabilityMLPConfig(feat_dim=8)
        ctx = SmolEntropyContextConfig(mlp_config=mlp_cfg)
        from utils.smol_entropy_model import SmolEntropyContextModel

        model = SmolEntropyContextModel(config=ctx, device=dev)
        xyz = torch.linspace(-1.0, 1.0, 16 * 3, device=dev).view(16, 3)
        model.init_hash_bound_from_xyz(xyz)
        ep = model.predict_entropy_parameters(xyz, mode="train")

        out_splat = compute_gaussian_nll_rate_loss(f, s, ep, rate_loss_norm_mode="per_splat")
        out_elem = compute_gaussian_nll_rate_loss(f, s, ep, rate_loss_norm_mode="per_element")

        self.assertEqual(out_splat["unit"], "bits/splat")
        self.assertEqual(out_elem["unit"], "bits/element")
        self.assertAlmostEqual(
            float(out_elem["rate_loss"].item()),
            float(out_splat["rate_loss"].item()) / 11.0,
            places=5,
        )
        self.assertAlmostEqual(
            float((out_elem["rate_f"] + out_elem["rate_s"]).item()),
            float(out_elem["rate_loss"].item()),
            places=6,
        )

    def test_exp_b_nll_warmup_and_config_roundtrip(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for SmolBinaryHashGrid")
        cfg = SmolCoordinateCompressionConfig(
            quant_config=SmolQuantizationConfig(rate_loss_norm_mode="per_element"),
            entropy_context_config=SmolEntropyContextConfig(
                mlp_config=SmolProbabilityMLPConfig(q_base_feature=0.08, q_base_scaling=0.01),
                lr_start_step=22000,
            ),
            feature_nll_start_step=22000,
        )
        rt = SmolCoordinateCompressionConfig.from_dict(cfg.to_dict())
        self.assertEqual(rt.quant_config.rate_loss_norm_mode, "per_element")
        self.assertEqual(rt.feature_nll_start_step, 22000)
        self.assertAlmostEqual(rt.entropy_context_config.mlp_config.q_base_feature, 0.08, places=6)
        self.assertAlmostEqual(rt.entropy_context_config.mlp_config.q_base_scaling, 0.01, places=6)

        model = _make_dummy_model(num_pts=12, device="cuda")
        hooks = SmolCoordinateCompressionHooks(cfg)
        hooks.on_enter_feature_compression(model, 20000)
        old_bound = model.entropy_context.get_hash_bound().to_dict()

        # Warmup step (20500 < 22000): fixed Q_base noise, zero weighted_rate_loss, zero grads on hash/mlp_h
        batch_w = hooks.prepare_feature_compression_step(model, global_step=20500)
        rate_w = hooks.compute_feature_rate_loss(
            model, render_pkg={}, global_step=20500, lambda_q=5e-4, compression_batch=batch_w
        )
        self.assertTrue(batch_w.lower_bound_stats.get("nll_warmup", False))
        self.assertEqual(float(rate_w["weighted_rate_loss"].item()), 0.0)
        dummy_loss = (batch_w.quantized_feature.pow(2).sum() + batch_w.effective_scaling_controller.sum()) + rate_w["weighted_rate_loss"]
        dummy_loss.backward()
        self.assertIsNotNone(model._feature.grad)
        self.assertIsNotNone(model._scaling_controller.grad)
        self.assertTrue(all(p.grad is None or float(p.grad.abs().sum().item()) == 0.0 for p in model.entropy_context.parameters()))
        model.optimizer.zero_grad(set_to_none=True)

        # Shift xyz slightly and hit NLL activation step 22000
        with torch.no_grad():
            model._xyz.mul_(1.2)
        batch_nll = hooks.prepare_feature_compression_step(model, global_step=22000)
        new_bound = model.entropy_context.get_hash_bound().to_dict()
        self.assertNotEqual(old_bound, new_bound)
        self.assertEqual(batch_nll.unit, "bits/element")
        rate_nll = hooks.compute_feature_rate_loss(
            model, render_pkg={}, global_step=22000, lambda_q=5e-4, compression_batch=batch_nll
        )
        self.assertGreater(float(rate_nll["weighted_rate_loss"].item()), 0.0)
        rate_nll["weighted_rate_loss"].backward()
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.entropy_context.parameters()))

        # Ensure FeatureCompressionHooks state_dict preserves fields
        f_hooks = SmolFeatureCompressionHooks(
            SmolFeatureCompressionConfig(
                quant_config=SmolQuantizationConfig(rate_loss_norm_mode="per_element"),
                feature_nll_start_step=22000,
            )
        )
        f_hooks2 = SmolFeatureCompressionHooks()
        f_hooks2.load_state_dict(f_hooks.state_dict())
        self.assertEqual(f_hooks2.config.quant_config.rate_loss_norm_mode, "per_element")
        self.assertEqual(f_hooks2.config.feature_nll_start_step, 22000)

    def test_exp_c_decoder_oct_options_and_serialization(self) -> None:
        # Default get_config must keep exact 12 keys for backward compatibility
        default_dec = SmolAttributeDecoder()
        self.assertEqual(len(default_dec.get_config()), 12)
        self.assertNotIn("octree_input_centered", default_dec.get_config())
        self.assertNotIn("mlp_oct_activation", default_dec.get_config())

        # Option 1 & Option 2 options
        dec = SmolAttributeDecoder(
            octree_input_centered=True,
            mlp_oct_bias_init=0.1,
            mlp_oct_activation="leaky_relu",
            mlp_oct_leaky_slope=0.05,
        )
        cfg = dec.get_config()
        self.assertTrue(cfg["octree_input_centered"])
        self.assertEqual(cfg["mlp_oct_activation"], "leaky_relu")
        self.assertAlmostEqual(cfg["mlp_oct_leaky_slope"], 0.05, places=6)

        linears = [m for m in dec.mlp_oct if isinstance(m, torch.nn.Linear)]
        for hidden_linear in linears[:-1]:
            self.assertTrue(torch.allclose(hidden_linear.bias, torch.full_like(hidden_linear.bias, 0.1)))

        # Non-zero gradient on negative pre-activations with LeakyReLU
        with torch.no_grad():
            linears[0].weight.fill_(-1.0)
            linears[0].bias.fill_(-1.0)
        code = torch.ones(4, dec.octree_code_dim)
        out = dec.encode_octree_code(code, validate_binary=True)
        out.sum().backward()
        self.assertGreater(float(linears[0].weight.grad.abs().sum().item()), 0.0)

        # Zero-bias centered check: {0, 1} -> {-1, +1}
        dec_c = SmolAttributeDecoder(octree_input_centered=True, mlp_oct_activation="relu")
        with torch.no_grad():
            c_lin = [m for m in dec_c.mlp_oct if isinstance(m, torch.nn.Linear)]
            for lyr in c_lin:
                lyr.weight.fill_(1.0)
                lyr.bias.zero_()
        # All-zero binary code maps to all -1 -> linear1 outputs -48 -> ReLU zeros it -> out == 0
        # All-one binary code maps to all +1 -> linear1 outputs +48 -> positive
        zero_emb = dec_c.encode_octree_code(torch.zeros(2, dec_c.octree_code_dim))
        one_emb = dec_c.encode_octree_code(torch.ones(2, dec_c.octree_code_dim))
        self.assertEqual(float(zero_emb.abs().max().item()), 0.0)
        self.assertGreater(float(one_emb.min().item()), 0.0)

        # serialize_decoder_mlps -> deserialize_decoder_mlps parity
        blob = serialize_decoder_mlps(dec, mlp_dtype="float32")
        dec2, _ = deserialize_decoder_mlps(blob, device="cpu")
        self.assertEqual(dec2.get_config(), dec.get_config())
        with torch.no_grad():
            self.assertTrue(
                torch.equal(
                    dec.encode_octree_code(code),
                    dec2.encode_octree_code(code),
                )
            )

        # SmolGaussianModel capture/restore parity
        m = _make_dummy_model(
            num_pts=6,
            device="cpu",
            octree_input_centered=True,
            mlp_oct_bias_init=0.1,
            mlp_oct_activation="leaky_relu",
            mlp_oct_leaky_slope=0.05,
        )
        cap = m.capture(iteration=10)
        m2 = SmolGaussianModel(positional_encoding="octree", device="cpu")
        m2.restore(cap)
        self.assertEqual(m2.attribute_decoder.get_config(), m.attribute_decoder.get_config())
        self.assertTrue(m2.octree_input_centered)
        self.assertEqual(m2.mlp_oct_activation, "leaky_relu")
        self.assertAlmostEqual(m2.mlp_oct_leaky_slope, 0.05, places=6)

    def test_phase3_restore_overrides_and_lr_rebuild(self) -> None:
        from types import SimpleNamespace

        model = _make_dummy_model(num_pts=8, device="cpu")
        trainer = SmolStageTrainer(
            model=model,
            train_cameras=[SimpleNamespace(uid=0)],
            pipe=SimpleNamespace(),
            config=SmolTrainerConfig(),
        )
        trainer.global_step = 15000
        model.current_iteration = 15000
        payload = trainer.capture_checkpoint()

        # Simulate rebuilding trainer on resume with updated lambda_opacity, lambda_q, and mlp_oct LR
        model2 = _make_dummy_model(num_pts=8, device="cpu")
        trainer2 = SmolStageTrainer(
            model=model2,
            train_cameras=[SimpleNamespace(uid=0)],
            pipe=SimpleNamespace(),
            config=SmolTrainerConfig(),
        )
        trainer2.restore_checkpoint(
            payload,
            override_lambda_q=1e-3,
            override_lambda_opacity=6e-7,
        )
        self.assertAlmostEqual(trainer2.scheduler.config.lambda_opacity, 6e-7, places=12)
        self.assertAlmostEqual(trainer2.config.schedule.lambda_opacity, 6e-7, places=12)
        self.assertAlmostEqual(trainer2.config.opacity_reg.lambda_opacity, 6e-7, places=12)
        self.assertAlmostEqual(trainer2.scheduler.config.lambda_q, 1e-3, places=12)

        with self.assertRaises(ValueError):
            trainer2.restore_checkpoint(payload, override_lambda_opacity=-1e-7)

        # Verify base LR rebuild preserves any non-base schedulers (e.g. hash / mlp_h)
        model2._lr_configs["hash"] = {"lr_init": 1e-2, "lr_final": 1e-4, "max_steps": 10000, "clock": "local", "start_step": 20000}
        model2._lr_schedulers["hash"] = model2._build_lr_scheduler(model2._lr_configs["hash"])
        model2.optimizer.add_param_group({"params": [torch.nn.Parameter(torch.zeros(2))], "lr": 1e-2, "name": "hash"})

        opt_override = _DummyOptArgs()
        opt_override.smol_mlp_oct_lr_final = 5e-4
        new_cfgs = model2._build_lr_configs(opt_override)
        for gname, gcfg in new_cfgs.items():
            model2._lr_configs[gname] = dict(gcfg)
            model2._lr_schedulers[gname] = model2._build_lr_scheduler(gcfg)

        self.assertIn("hash", model2._lr_schedulers)
        lrs_20k = model2.update_learning_rate(20000)
        # 0.008 * (5e-4 / 0.008)**(20000/30000) = 0.008 * 0.0625**(2/3) = 0.00125992
        self.assertAlmostEqual(lrs_20k["mlp_oct"], 0.008 * (5e-4 / 0.008) ** (2.0 / 3.0), places=7)
        lrs_30k = model2.update_learning_rate(30000)
        self.assertAlmostEqual(lrs_30k["mlp_oct"], 5e-4, places=7)
        lrs_35k = model2.update_learning_rate(35000)
        self.assertAlmostEqual(lrs_35k["mlp_oct"], 5e-4, places=7)

    def test_phase4_compaction_min_opacity_override(self) -> None:
        with self.assertRaises(ValueError):
            SmolTrainerConfig(compaction_opacity_threshold=-0.01)

        base_prune = SmolPruningConfig(
            opacity_threshold=0.005,
            min_opacity_observations=5,
            opacity_avg_mode="visible",
        )
        t_cfg = SmolTrainerConfig(prune=base_prune, compaction_opacity_threshold=0.025)

        model = _make_dummy_model(num_pts=3, device="cpu")
        model.observation_steps.fill_(500)
        model.consecutive_invisible_steps.zero_()
        # Point 0: visible mean 0.015 (50 obs * 0.015) -> kept in Stage 2 (0.005), pruned in Stage 3 (0.025)
        model.opacity_count[0, 0] = 50
        model.opacity_accum[0, 0] = 50 * 0.015
        # Point 1: low-visibility outer-ring splat (count=5 out of 500, mean=0.08) -> kept in BOTH Stages
        model.opacity_count[1, 0] = 5
        model.opacity_accum[1, 0] = 5 * 0.08
        # Point 2: very transparent (count=50, mean=0.002) -> pruned in BOTH Stages
        model.opacity_count[2, 0] = 50
        model.opacity_accum[2, 0] = 50 * 0.002

        s2_sel = select_pruning_candidates(model, config=t_cfg.prune)
        self.assertEqual(s2_sel["prune_mask"].tolist(), [False, False, True])

        s3_prune_cfg = dataclass_replace(t_cfg.prune, opacity_threshold=t_cfg.compaction_opacity_threshold)
        s3_sel = select_pruning_candidates(model, config=s3_prune_cfg)
        self.assertEqual(s3_sel["prune_mask"].tolist(), [True, False, True])


if __name__ == "__main__":
    unittest.main()
