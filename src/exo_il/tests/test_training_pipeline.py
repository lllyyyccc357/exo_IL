import json
import math
import tempfile
import unittest
from pathlib import Path
import _support
import numpy as np
import torch

from exo_il.contracts import ObservationSnapshot
from exo_il.control.decoder import AssistanceDecoder
from exo_il.data.synthetic import SyntheticTrial, SyntheticTrialGenerator
from exo_il.models.flow import ConditionalFlowMatchingHead
from exo_il.training.augmentations import (
    AugmentationConfig,
    PhysicsAugmentationPipeline,
    apply_mounting_rotation,
    apply_sensor_noise,
    apply_structured_imu_dropout,
    apply_time_speed_warp,
    apply_visual_delay_staleness,
)
from exo_il.training.benchmark import profile_all_models
from exo_il.training.dataset import (
    Stage1FastDataset,
    Stage2DistillDataset,
    Stage3FusionDataset,
)
from exo_il.training.distill import (
    OfflineTeacherFeatureCache,
    Stage2Config,
    Stage2DistillationTrainer,
    SyntheticMockTeacher,
    build_synthetic_mock_teacher_adapter,
)
from exo_il.training.train_fast import (
    Stage1Config,
    Stage1Trainer,
    out_of_fold_phase_predictions,
)
from exo_il.training.train_fusion import (
    Stage3Config,
    Stage3FusionTrainer,
    run_head_comparison,
)


def _sample_trials(names=("left_lead_stair", "right_lead_stair", "emergency_stop", "left_turn")):
    gen = SyntheticTrialGenerator(seed=7)
    return [gen.generate(n) for n in names]


class AugmentationTests(unittest.TestCase):
    def test_mounting_rotation_preserves_accel_and_gyro_norms_and_angle_range(self):
        rng = np.random.default_rng(42)
        imu = rng.normal(0.0, 2.0, size=(2, 64, 6)).astype(np.float32)
        imu[:, :, 2] += 9.81
        rot_imu, rots = apply_mounting_rotation(imu, rng=rng, min_deg=5.0, max_deg=15.0)

        # Norms of accel [:, :, :3] and gyro [:, :, 3:6] must be preserved identically
        np.testing.assert_allclose(
            np.linalg.norm(rot_imu[:, :, :3], axis=-1),
            np.linalg.norm(imu[:, :, :3], axis=-1),
            atol=1e-4,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            np.linalg.norm(rot_imu[:, :, 3:6], axis=-1),
            np.linalg.norm(imu[:, :, 3:6], axis=-1),
            atol=1e-4,
            rtol=1e-5,
        )
        # Check SO(3) orthogonality, det=+1, and rotation angle in [5, 15] deg
        for leg in range(2):
            r = rots[leg]
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-6)
            self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=6)
            cos_theta = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
            deg = math.degrees(math.acos(cos_theta))
            self.assertGreaterEqual(deg, 5.0 - 1e-4)
            self.assertLessEqual(deg, 15.0 + 1e-4)
            # Dot product between accel and gyro is invariant when same R is applied to both
            dot_before = np.sum(imu[leg, :, :3] * imu[leg, :, 3:6], axis=-1)
            dot_after = np.sum(rot_imu[leg, :, :3] * rot_imu[leg, :, 3:6], axis=-1)
            np.testing.assert_allclose(dot_after, dot_before, atol=1e-4, rtol=1e-5)

    def test_sensor_noise_respects_valid_mask(self):
        rng = np.random.default_rng(1)
        imu = np.ones((2, 32, 6), dtype=np.float32)
        valid = np.ones((2, 32), dtype=bool)
        valid[0, 5:10] = False
        noisy = apply_sensor_noise(imu, rng=rng, valid=valid, accel_std=0.1, gyro_std=0.05)
        np.testing.assert_array_equal(noisy[0, 5:10], imu[0, 5:10])
        self.assertGreater(np.abs(noisy[1] - imu[1]).max(), 0.0)

    def test_time_speed_warp_updates_imu_and_synchronized_labels(self):
        t = np.arange(32, dtype=np.float32)
        phase = np.stack([(t * 0.02) % 1.0, ((t * 0.02) + 0.5) % 1.0], axis=0)
        imu = np.zeros((2, 32, 6), dtype=np.float32)
        imu[:, :, 0] = np.sin(2 * np.pi * phase)
        imu[:, :, 2] = 9.81
        toe_off = (np.abs(((phase - 0.60 + 0.5) % 1.0) - 0.5) <= 0.05).astype(np.float32)
        motion = (t >= 16).astype(np.int64)
        valid = np.ones((2, 32), dtype=bool)

        warped = apply_time_speed_warp(
            imu, speed_scale=1.15, valid=valid, phase=phase, toe_off=toe_off, motion_class=motion
        )
        self.assertEqual(warped["imu"].shape, (2, 32, 6))
        self.assertEqual(warped["phase_unit"].shape, (2, 32, 2))
        # Unit norm preserved on phase_unit
        np.testing.assert_allclose(
            np.linalg.norm(warped["phase_unit"], axis=-1), np.ones((2, 32)), atol=1e-5
        )
        # Anchor at end: last timestep matches; earlier phase advances faster when speed > 1
        np.testing.assert_allclose(warped["phase"][:, -1], phase[:, -1], atol=1e-5)
        self.assertFalse(np.allclose(warped["phase"][:, 10], phase[:, 10]))
        self.assertEqual(warped["motion_class"].shape, (32,))

    def test_structured_imu_dropout_contiguous_20_to_100ms(self):
        rng = np.random.default_rng(5)
        imu = np.ones((2, 64, 6), dtype=np.float32)
        valid = np.ones((2, 64), dtype=bool)
        dropped, new_valid, age = apply_structured_imu_dropout(
            imu, valid, rng=rng, min_ms=20.0, max_ms=100.0, period_s=0.01, leg_mode="left"
        )
        false_idx = np.where(~new_valid[0])[0]
        self.assertGreaterEqual(len(false_idx), 2)
        self.assertLessEqual(len(false_idx), 10)
        # Contiguous span
        np.testing.assert_array_equal(false_idx, np.arange(false_idx[0], false_idx[-1] + 1))
        self.assertEqual(float(dropped[0, false_idx].abs().sum() if hasattr(dropped, "abs") else np.abs(dropped[0, false_idx]).sum()), 0.0)
        self.assertGreater(float(age[0, false_idx[-1]]), 0.0)
        self.assertTrue(new_valid[1].all())

    def test_visual_delay_staleness_causal(self):
        rng = np.random.default_rng(9)
        hist = np.arange(16, dtype=np.float32)[:, None, None, None] * np.ones((1, 3, 4, 4), dtype=np.float32)
        v_hist = np.ones((16,), dtype=bool)
        frame, is_valid, age_s = apply_visual_delay_staleness(
            hist, v_hist, rng=rng, max_delay_ms=100.0, dropout_prob=0.0, period_s=0.01
        )
        self.assertTrue(is_valid)
        self.assertGreaterEqual(age_s, 0.0)
        self.assertLessEqual(age_s, 0.10 + 1e-6)
        self.assertLessEqual(float(frame[0, 0, 0]), 15.0)

    def test_pipeline_end_to_end(self):
        pipe = PhysicsAugmentationPipeline(AugmentationConfig(rotation_prob=1.0, noise_prob=1.0, speed_prob=1.0, dropout_prob=1.0), seed=3)
        sample = {
            "imu": np.ones((2, 32, 6), dtype=np.float32),
            "imu_valid": np.ones((2, 32), dtype=bool),
            "phase": np.linspace(0.0, 0.3, 32, dtype=np.float32)[None].repeat(2, axis=0),
            "toe_off": np.zeros((2, 32), dtype=np.float32),
            "motion_class": np.ones((32,), dtype=np.int64),
        }
        out = pipe(sample)
        self.assertTrue(np.isfinite(out["imu"]).all())
        self.assertEqual(out["imu_age"].shape, (2, 32))

    def test_regression_12_time_speed_warp_invalid_and_nan_endpoints(self):
        # 4 frames; frame 1 is invalid with NaN on leg 0 and finite garbage on leg 1
        imu = np.ones((2, 4, 6), dtype=np.float32) * 2.0
        imu[0, 1, :] = np.nan
        imu[1, 1, :] = 1e6
        valid = np.ones((2, 4), dtype=bool)
        valid[:, 1] = False

        warped = apply_time_speed_warp(imu, speed_scale=0.85, valid=valid, anchor="end", period_s=0.01)
        w_imu = warped["imu"]
        w_valid = warped["imu_valid"]
        w_age = warped["imu_age"]

        # src_grid for T=4, speed=0.85, anchor=end is [0.45, 1.30, 2.15, 3.0]
        # Indices 0 and 1 interpolate with frame 1 (invalid) -> must be invalid and zero-filled!
        self.assertFalse(w_valid[0, 0])
        self.assertFalse(w_valid[0, 1])
        self.assertFalse(w_valid[1, 0])
        self.assertFalse(w_valid[1, 1])
        # Indices 2 and 3 only touch valid frames 2 and 3 -> must remain valid and uncontaminated!
        self.assertTrue(w_valid[0, 2] and w_valid[0, 3])
        self.assertTrue(w_valid[1, 2] and w_valid[1, 3])

        # Never produce NaN anywhere; invalid outputs are zero-filled; valid outputs equal 2.0
        self.assertTrue(np.isfinite(w_imu).all())
        np.testing.assert_array_equal(w_imu[:, :2, :], 0.0)
        np.testing.assert_allclose(w_imu[:, 2:, :], 2.0, atol=1e-5)

        # imu_age recomputed consistently from out_valid
        np.testing.assert_allclose(w_age[0], [0.01, 0.02, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(w_age[1], [0.01, 0.02, 0.0, 0.0], atol=1e-6)


class DatasetSeparationTests(unittest.TestCase):
    def test_strict_separation_of_controller_inputs_and_evaluation_labels(self):
        base_trial = SyntheticTrialGenerator(seed=7).generate("left_lead_stair")
        # Create a mutated copy where evaluation_labels are completely scrambled
        mutated_snaps = []
        for snap in base_trial.snapshots:
            mutated_snaps.append(
                ObservationSnapshot(
                    snap.t_now,
                    dict(snap.controller_inputs),
                    {"phase": [0.99, 0.01], "stair_motion": not snap.evaluation_labels["stair_motion"]},
                )
            )
        mutated_trial = SyntheticTrial(
            base_trial.name, tuple(mutated_snaps), base_trial.duration_ns, {"scenario": "pass_by", "is_stair": False}
        )

        ds1 = Stage1FastDataset([base_trial], stride=20)
        ds1_mut = Stage1FastDataset([mutated_trial], stride=20)
        for k, v in ds1[0]["controller_inputs"].items():
            torch.testing.assert_close(v, ds1_mut[0]["controller_inputs"][k])

        ds3 = Stage3FusionDataset([base_trial], stride=20)
        ds3_mut = Stage3FusionDataset([mutated_trial], stride=20)
        for k, v in ds3[0]["controller_inputs"].items():
            torch.testing.assert_close(v, ds3_mut[0]["controller_inputs"][k])


class Stage1TrainingTests(unittest.TestCase):
    def _run_stage1_on_device(self, device: str):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair", "left_turn"))
        ds = Stage1FastDataset(trials, window_len=32, stride=12)
        cfg = Stage1Config(epochs=3, lr=3e-3, micro_batch_size=16, grad_accum_steps=2, device=device, seed=7)
        trainer = Stage1Trainer(config=cfg)
        hist = trainer.fit(ds)
        self.assertEqual(len(hist), 3)
        self.assertTrue(all(math.isfinite(h["loss"]) for h in hist))
        self.assertLess(hist[-1]["loss"], hist[0]["loss"])
        return trainer, ds

    def test_stage1_cpu_train_and_checkpoint_roundtrip(self):
        trainer, ds = self._run_stage1_on_device("cpu")
        sample = ds[0]["controller_inputs"]
        trainer.model.eval()
        with torch.no_grad():
            before = trainer.model(
                sample["imu"][None], sample["imu_valid"][None], sample["imu_age"][None],
                sample["vision_image"][None], sample["vision_valid"][None],
            )
        with tempfile.TemporaryDirectory() as d:
            ckpt = trainer.save_checkpoint(Path(d) / "stage1.pt")
            restored = Stage1Trainer(config=Stage1Config(device="cpu", seed=99))
            restored.load_checkpoint(ckpt)
            restored.model.eval()
            with torch.no_grad():
                after = restored.model(
                    sample["imu"][None], sample["imu_valid"][None], sample["imu_age"][None],
                    sample["vision_image"][None], sample["vision_valid"][None],
                )
        for k in ("phase_unit", "toe_off_probability", "motion_logits", "vision_stair_prob"):
            torch.testing.assert_close(before[k], after[k])

    def test_stage1_cuda_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._run_stage1_on_device("cuda")

    def test_stage1_oof_phase_predictions(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair", "left_turn"))
        cfg = Stage1Config(epochs=1, micro_batch_size=16, grad_accum_steps=1, stride=25, device="cpu", seed=7)
        oof = out_of_fold_phase_predictions(trials, config=cfg, n_folds=3)
        self.assertEqual(len(set(oof["fold_ids"].tolist())), 3)
        self.assertEqual(oof["phase_unit"].shape[1:], (2, 2))
        norms = np.linalg.norm(oof["phase_unit"], axis=-1)
        np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-5)

    def test_regression_16_oof_grouped_split_and_duplicate_rejection(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair", "left_turn"))
        cfg = Stage1Config(epochs=1, micro_batch_size=16, grad_accum_steps=1, stride=40, device="cpu", seed=7)

        # Duplicate trial object must be rejected
        with self.assertRaises(ValueError):
            out_of_fold_phase_predictions([trials[0], trials[0], trials[1], trials[2]], config=cfg, n_folds=2)

        # Duplicate explicit trial_id must be rejected
        dup_t1 = SyntheticTrial(trials[0].name, trials[0].snapshots, trials[0].duration_ns, {**trials[0].labels, "trial_id": "T_DUP"})
        dup_t2 = SyntheticTrial(trials[1].name, trials[1].snapshots, trials[1].duration_ns, {**trials[1].labels, "trial_id": "T_DUP"})
        with self.assertRaises(ValueError):
            out_of_fold_phase_predictions([dup_t1, dup_t2, trials[2]], config=cfg, n_folds=2)

        # Grouped OOF by subject_id: two trials from S01 must never split across folds
        s01_a = SyntheticTrial(trials[0].name, trials[0].snapshots, trials[0].duration_ns, {**trials[0].labels, "subject_id": "S01", "trial_id": "T1"})
        s01_b = SyntheticTrial(trials[1].name, trials[1].snapshots, trials[1].duration_ns, {**trials[1].labels, "subject_id": "S01", "trial_id": "T2"})
        s02 = SyntheticTrial(trials[2].name, trials[2].snapshots, trials[2].duration_ns, {**trials[2].labels, "subject_id": "S02", "trial_id": "T3"})
        oof = out_of_fold_phase_predictions([s01_a, s01_b, s02], config=cfg, n_folds=2)

        self.assertIn("trial_ids", oof)
        self.assertIn("sample_ids", oof)
        self.assertIn("group_ids", oof)
        self.assertEqual(len(oof["trial_ids"]), len(oof["sample_ids"]))
        self.assertEqual(len(set(oof["sample_ids"])), len(oof["sample_ids"]))

        s01_folds = {int(f) for g, f in zip(oof["group_ids"], oof["fold_ids"]) if g == "subject:S01"}
        s02_folds = {int(f) for g, f in zip(oof["group_ids"], oof["fold_ids"]) if g == "subject:S02"}
        self.assertEqual(len(s01_folds), 1)
        self.assertEqual(len(s02_folds), 1)
        self.assertNotEqual(s01_folds, s02_folds)

    def test_regression_18_grad_accum_tail_group_and_eval_batch_invariance(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage1FastDataset(trials, window_len=32, stride=40)
        cfg = Stage1Config(epochs=1, lr=1e-3, micro_batch_size=4, grad_accum_steps=2, device="cpu", seed=7)
        trainer = Stage1Trainer(config=cfg)

        # 1. Tail-group gradient normalization: 3 identical microbatches with accum=2
        single_batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)))
        three_identical = [single_batch, single_batch, single_batch]
        step_grad_norms = []
        orig_step = trainer.optimizer.step

        def capture_step(*args, **kwargs):
            # Capture pre-step grad norm of a representative parameter without updating weights
            g = trainer.model.vision_stair_head.weight.grad
            step_grad_norms.append(float(g.norm().item()))
            return None

        trainer.optimizer.step = capture_step
        # Temporarily set huge clip norm so we observe raw unclipped accumulated grad norm
        trainer.config = Stage1Config(**{**cfg.__dict__, "grad_clip_norm": 1e6})
        trainer.train_epoch(three_identical)
        trainer.optimizer.step = orig_step
        self.assertEqual(len(step_grad_norms), 2)
        self.assertAlmostEqual(step_grad_norms[0], step_grad_norms[1], places=5)

        # 2. Batch-size-invariant evaluate()
        m_bs1 = trainer.evaluate(torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False))
        m_bs5 = trainer.evaluate(torch.utils.data.DataLoader(ds, batch_size=5, shuffle=False))
        m_all = trainer.evaluate(torch.utils.data.DataLoader(ds, batch_size=len(ds), shuffle=False))
        for k in ("loss", "fast_loss", "vision_loss"):
            self.assertAlmostEqual(m_bs1[k], m_bs5[k], places=5)
            self.assertAlmostEqual(m_bs1[k], m_all[k], places=5)

    def test_regression_r2_11_oof_overlapping_slice_rejection(self):
        base = SyntheticTrialGenerator(seed=7).generate("left_lead_stair")
        slice_a = SyntheticTrial(base.name, base.snapshots[:220], base.duration_ns, dict(base.labels))
        slice_b = SyntheticTrial(base.name, base.snapshots[50:], base.duration_ns, dict(base.labels))
        cfg = Stage1Config(epochs=1, micro_batch_size=16, grad_accum_steps=1, stride=40, device="cpu", seed=7)

        # Codex exact repro: overlapping slices without explicit shared ID must be rejected
        with self.assertRaises(ValueError):
            out_of_fold_phase_predictions([slice_a, slice_b], config=cfg, n_folds=2)

        # Even deep-copied snapshots (distinct object ids, identical content) must be rejected
        copied_snaps = tuple(
            ObservationSnapshot(
                s.t_now,
                {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in s.controller_inputs.items()},
                dict(s.evaluation_labels),
            )
            for s in base.snapshots[50:]
        )
        slice_b_copy = SyntheticTrial("different_name", copied_snaps, base.duration_ns, dict(base.labels))
        with self.assertRaises(ValueError):
            out_of_fold_phase_predictions([slice_a, slice_b_copy], config=cfg, n_folds=2)

    def test_regression_r2_13_stage1_grad_accum_exact_weighting(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage1FastDataset(trials, window_len=32, stride=40)
        b_merged = next(iter(torch.utils.data.DataLoader(ds, batch_size=3, shuffle=False)))
        # Create varying mask validity across samples (sample 0 has 1 valid leg, sample 1 has 2, sample 2 has 2)
        b_merged["targets"]["valid"][0, 0] = False
        b_merged["controller_inputs"]["vision_valid"][1] = False

        def _slice_batch(b, sl):
            return {
                "controller_inputs": {k: v[sl].clone() for k, v in b["controller_inputs"].items()},
                "targets": {k: v[sl].clone() for k, v in b["targets"].items()},
            }

        b2 = _slice_batch(b_merged, slice(0, 2))
        b1 = _slice_batch(b_merged, slice(2, 3))

        # (A) Real forward/backward: [b2, b1] with accum=2 must match merged [b_merged] with accum=1
        cfg1 = Stage1Config(epochs=1, lr=1e-3, grad_clip_norm=1e6, micro_batch_size=3, grad_accum_steps=1, device="cpu", seed=7)
        cfg2 = Stage1Config(epochs=1, lr=1e-3, grad_clip_norm=1e6, micro_batch_size=2, grad_accum_steps=2, device="cpu", seed=7)
        t_merged = Stage1Trainer(config=cfg1)
        t_accum = Stage1Trainer(config=cfg2)
        t_accum.model.load_state_dict(t_merged.model.state_dict())

        grads_merged, grads_accum = [], []

        def _hook(trainer, bucket):
            def _step(*args, **kwargs):
                bucket.append([p.grad.detach().clone() for p in trainer.model.parameters() if p.grad is not None])
                return None
            trainer.optimizer.step = _step

        _hook(t_merged, grads_merged)
        _hook(t_accum, grads_accum)
        t_merged.train_epoch([b_merged])
        t_accum.train_epoch([b2, b1])
        self.assertEqual(len(grads_merged), 1)
        self.assertEqual(len(grads_accum), 1)
        for gm, ga in zip(grads_merged[0], grads_accum[0]):
            torch.testing.assert_close(ga, gm, atol=1e-5, rtol=1e-4)

        # (B) Codex exact repro: sizes 2 and 1 with mean grads 0 and 2 -> exact merged grad 2/3
        t_syn = Stage1Trainer(config=cfg2)
        w = t_syn.model.vision_stair_head.bias
        captured = []
        t_syn.optimizer.step = lambda *a, **k: captured.append(float(w.grad.detach().item()))
        call_idx = {"i": 0}

        def fake_loss(batch):
            i = call_idx["i"]
            call_idx["i"] += 1
            slope = 0.0 if i == 0 else 2.0
            loss = w.sum() * slope
            return loss, {"loss": float(loss.detach().item()), "fast_loss": 0.0, "vision_loss": 0.0}

        t_syn._compute_batch_loss = fake_loss
        t_syn.train_epoch([b2, b1])
        self.assertEqual(len(captured), 1)
        self.assertAlmostEqual(captured[0], 2.0 / 3.0, places=6)

    def test_regression_r2_14_stage1_checkpoint_resume_shuffle_order(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage1FastDataset(trials, window_len=32, stride=60)
        cfg = Stage1Config(epochs=2, micro_batch_size=2, grad_accum_steps=1, device="cpu", seed=7)

        def _wrap_order_logger(trainer, log_list):
            orig = trainer._compute_batch_loss_weighted

            def wrapped(batch, *args, **kwargs):
                log_list.extend(list(batch["meta"]["sample_id"]))
                return orig(batch, *args, **kwargs)

            trainer._compute_batch_loss_weighted = wrapped

        cont = Stage1Trainer(config=cfg)
        cont_orders = []
        _wrap_order_logger(cont, cont_orders)
        cont.fit(ds, epochs=2)
        n = len(ds)
        cont_ep2 = cont_orders[n:]

        with tempfile.TemporaryDirectory() as d:
            part = Stage1Trainer(config=cfg)
            part.fit(ds, epochs=1)
            ckpt = part.save_checkpoint(Path(d) / "s1_ep1.pt")

            resumed = Stage1Trainer(config=Stage1Config(epochs=2, micro_batch_size=2, grad_accum_steps=1, device="cpu", seed=99))
            resumed.load_checkpoint(ckpt)
            resumed_ep2 = []
            _wrap_order_logger(resumed, resumed_ep2)
            resumed.fit(ds, epochs=1)

        self.assertEqual(len(cont_ep2), n)
        self.assertEqual(resumed_ep2, cont_ep2)


class Stage2DistillationTests(unittest.TestCase):
    def _run_stage2_on_device(self, device: str):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage2DistillDataset(trials, window_len=128, stride=16)
        with tempfile.TemporaryDirectory() as d:
            teacher = build_synthetic_mock_teacher_adapter(d, feature_dim=192, seed=7)
            self.assertTrue(getattr(teacher, "is_synthetic_mock", False))
            self.assertTrue(SyntheticMockTeacher.IS_SYNTHETIC_MOCK)
            cache_path = Path(d) / "teacher_cache.pt"
            cache = OfflineTeacherFeatureCache.build(teacher, ds, batch_size=16, device=device, save_path=cache_path)
            self.assertTrue(cache.metadata["synthetic_only"])
            loaded_cache = OfflineTeacherFeatureCache.load(cache_path)
            self.assertEqual(len(loaded_cache), len(ds))
            torch.testing.assert_close(cache.teacher_tokens, loaded_cache.teacher_tokens)

            cfg = Stage2Config(epochs=3, lr=3e-3, micro_batch_size=8, grad_accum_steps=2, device=device, seed=13)
            trainer = Stage2DistillationTrainer(teacher_feature_dim=192, config=cfg)
            hist = trainer.fit(ds, loaded_cache)
            self.assertEqual(len(hist), 3)
            self.assertTrue(all(math.isfinite(h["kd_loss"]) for h in hist))
            self.assertLess(hist[-1]["kd_loss"], hist[0]["kd_loss"])

            # Checkpoint round-trip
            ckpt = trainer.save_checkpoint(Path(d) / "stage2.pt")
            sample = ds[0]["controller_inputs"]
            trainer.model.eval()
            with torch.no_grad():
                before = trainer.model(sample["imu"][None].to(trainer.device), sample["imu_mask"][None].to(trainer.device))
            restored = Stage2DistillationTrainer(teacher_feature_dim=192, config=Stage2Config(device=device, seed=99))
            restored.load_checkpoint(ckpt)
            restored.model.eval()
            with torch.no_grad():
                after = restored.model(sample["imu"][None].to(restored.device), sample["imu_mask"][None].to(restored.device))
            torch.testing.assert_close(before["projected"], after["projected"])

    def test_stage2_cpu(self):
        self._run_stage2_on_device("cpu")

    def test_stage2_cuda_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._run_stage2_on_device("cuda")

    def test_regression_19_teacher_cache_key_and_fingerprint_validation(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage2DistillDataset(trials, window_len=128, stride=32, seed=13)
        swapped_ds = Stage2DistillDataset([trials[1], trials[0]], window_len=128, stride=32, seed=13)
        diff_seed_ds = Stage2DistillDataset(trials, window_len=128, stride=32, seed=99)

        with tempfile.TemporaryDirectory() as d:
            teacher = build_synthetic_mock_teacher_adapter(d, feature_dim=192, seed=7)
            cache = OfflineTeacherFeatureCache.build(teacher, ds, batch_size=16, device="cpu")
            self.assertEqual(cache.sample_keys, ds.sample_keys)
            self.assertIn("dataset_fingerprint", cache.metadata)
            self.assertIn("teacher_fingerprint", cache.metadata)

            trainer = Stage2DistillationTrainer(
                teacher_feature_dim=192,
                config=Stage2Config(epochs=1, micro_batch_size=4, grad_accum_steps=2, device="cpu", seed=13),
            )
            # Reordered dataset must raise ValueError in both fit() and direct _batch_loss()
            with self.assertRaises(ValueError):
                trainer.fit(swapped_ds, cache)
            swapped_batch = next(iter(torch.utils.data.DataLoader(swapped_ds, batch_size=4, shuffle=False)))
            with self.assertRaises(ValueError):
                trainer._batch_loss(swapped_batch, cache)

            # Different seed / augmentation config must also fail fingerprint validation in fit()
            with self.assertRaises(ValueError):
                trainer.fit(diff_seed_ds, cache)

            # Batch-size-invariant Stage 2 evaluate()
            m1 = trainer.evaluate(torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False), cache)
            m5 = trainer.evaluate(torch.utils.data.DataLoader(ds, batch_size=5, shuffle=False), cache)
            for k in ("kd_loss", "cosine_loss", "feature_loss", "task_loss"):
                self.assertAlmostEqual(m1[k], m5[k], places=5)

    def test_regression_r2_12_teacher_cache_full_content_fingerprint(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        # Test both implicit and explicit trial_id cases
        for explicit_ids in (False, True):
            t_list = [
                SyntheticTrial(
                    tr.name,
                    tr.snapshots,
                    tr.duration_ns,
                    ({**tr.labels, "trial_id": f"T{i}"} if explicit_ids else dict(tr.labels)),
                )
                for i, tr in enumerate(trials)
            ]
            ds = Stage2DistillDataset(t_list, window_len=128, stride=32, seed=13)
            # Codex exact repro: modify ONLY frame 100 of trial 0's IMU by +100 (first/mid/last untouched)
            mod_snaps = list(t_list[0].snapshots)
            orig_snap = mod_snaps[100]
            mod_ci = dict(orig_snap.controller_inputs)
            mod_ci["imu"] = np.asarray(mod_ci["imu"], dtype=np.float32).copy() + 100.0
            mod_snaps[100] = ObservationSnapshot(orig_snap.t_now, mod_ci, dict(orig_snap.evaluation_labels))
            mod_t0 = SyntheticTrial(t_list[0].name, tuple(mod_snaps), t_list[0].duration_ns, dict(t_list[0].labels))
            mod_ds = Stage2DistillDataset([mod_t0, t_list[1]], window_len=128, stride=32, seed=13)

            self.assertNotEqual(ds.fingerprint(), mod_ds.fingerprint())
            with tempfile.TemporaryDirectory() as d:
                teacher = build_synthetic_mock_teacher_adapter(d, feature_dim=192, seed=7)
                cache = OfflineTeacherFeatureCache.build(teacher, ds, batch_size=16, device="cpu")
                with self.assertRaises(ValueError):
                    cache.validate_dataset(mod_ds)

    def test_regression_r2_13_stage2_grad_accum_exact_weighting(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage2DistillDataset(trials, window_len=128, stride=64, seed=13)
        with tempfile.TemporaryDirectory() as d:
            teacher = build_synthetic_mock_teacher_adapter(d, feature_dim=192, seed=7)
            cache = OfflineTeacherFeatureCache.build(teacher, ds, batch_size=16, device="cpu")
            b_merged = next(iter(torch.utils.data.DataLoader(ds, batch_size=3, shuffle=False)))
            b_merged["targets"]["task_valid"][0] = False

            def _slice_batch(b, sl):
                return {
                    "controller_inputs": {k: v[sl].clone() for k, v in b["controller_inputs"].items()},
                    "targets": {k: v[sl].clone() for k, v in b["targets"].items()},
                    "sample_id": b["sample_id"][sl].clone(),
                    "sample_key": list(b["sample_key"][sl]),
                }

            b2 = _slice_batch(b_merged, slice(0, 2))
            b1 = _slice_batch(b_merged, slice(2, 3))

            cfg1 = Stage2Config(epochs=1, lr=1e-3, grad_clip_norm=1e6, micro_batch_size=3, grad_accum_steps=1, device="cpu", seed=13)
            cfg2 = Stage2Config(epochs=1, lr=1e-3, grad_clip_norm=1e6, micro_batch_size=2, grad_accum_steps=2, device="cpu", seed=13)
            t_merged = Stage2DistillationTrainer(teacher_feature_dim=192, config=cfg1)
            t_accum = Stage2DistillationTrainer(teacher_feature_dim=192, config=cfg2)
            t_accum.model.load_state_dict(t_merged.model.state_dict())

            grads_merged, grads_accum = [], []
            t_merged.optimizer.step = lambda *a, **k: grads_merged.append(
                [p.grad.detach().clone() for p in t_merged.model.parameters() if p.grad is not None]
            )
            t_accum.optimizer.step = lambda *a, **k: grads_accum.append(
                [p.grad.detach().clone() for p in t_accum.model.parameters() if p.grad is not None]
            )
            t_merged.train_epoch([b_merged], cache)
            t_accum.train_epoch([b2, b1], cache)
            for gm, ga in zip(grads_merged[0], grads_accum[0]):
                torch.testing.assert_close(ga, gm, atol=1e-5, rtol=1e-4)

            # Codex exact repro: sizes 2 and 1 with mean grads 0 and 2 -> exact merged grad 2/3
            t_syn = Stage2DistillationTrainer(teacher_feature_dim=192, config=cfg2)
            w = t_syn.model.task_head.bias
            captured = []
            t_syn.optimizer.step = lambda *a, **k: captured.append(float(w.grad.detach().item()))
            call_idx = {"i": 0}

            def fake_loss(batch, c):
                i = call_idx["i"]
                call_idx["i"] += 1
                return w.sum() * (0.0 if i == 0 else 2.0)

            t_syn._batch_loss = fake_loss
            t_syn.train_epoch([b2, b1], cache)
            self.assertEqual(len(captured), 1)
            self.assertAlmostEqual(captured[0], 2.0 / 3.0, places=6)

    def test_regression_r2_14_stage2_checkpoint_resume_shuffle_order(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage2DistillDataset(trials, window_len=128, stride=64, seed=13)
        cfg = Stage2Config(epochs=2, micro_batch_size=2, grad_accum_steps=1, device="cpu", seed=13)
        with tempfile.TemporaryDirectory() as d:
            teacher = build_synthetic_mock_teacher_adapter(d, feature_dim=192, seed=7)
            cache = OfflineTeacherFeatureCache.build(teacher, ds, batch_size=16, device="cpu")

            def _wrap(trainer, log_list):
                orig = trainer._batch_loss_weighted

                def wrapped(batch, *args, **kwargs):
                    log_list.extend(list(batch["sample_key"]))
                    return orig(batch, *args, **kwargs)

                trainer._batch_loss_weighted = wrapped

            cont = Stage2DistillationTrainer(teacher_feature_dim=192, config=cfg)
            cont_orders = []
            _wrap(cont, cont_orders)
            cont.fit(ds, cache, epochs=2)
            n = len(ds)
            cont_ep2 = cont_orders[n:]

            part = Stage2DistillationTrainer(teacher_feature_dim=192, config=cfg)
            part.fit(ds, cache, epochs=1)
            ckpt = part.save_checkpoint(Path(d) / "s2_ep1.pt")

            resumed = Stage2DistillationTrainer(
                teacher_feature_dim=192,
                config=Stage2Config(epochs=2, micro_batch_size=2, grad_accum_steps=1, device="cpu", seed=99),
            )
            resumed.load_checkpoint(ckpt)
            resumed_ep2 = []
            _wrap(resumed, resumed_ep2)
            resumed.fit(ds, cache, epochs=1)

        self.assertEqual(len(cont_ep2), n)
        self.assertEqual(resumed_ep2, cont_ep2)


class Stage3FusionTests(unittest.TestCase):
    def _run_stage3(self, head_type: str, device: str):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair", "emergency_stop"))
        ds = Stage3FusionDataset(trials, stride=25)
        cfg = Stage3Config(
            head_type=head_type,
            template_epochs=2,
            residual_epochs=2,
            lr=2e-3,
            residual_lr=2e-3,
            micro_batch_size=8,
            grad_accum_steps=1,
            residual_limit_nm=1.0,
            flow_steps=4,
            device=device,
            seed=23,
        )
        trainer = Stage3FusionTrainer(config=cfg)
        # Run Phase 1 only first, snapshot template params, then run Phase 2 and verify template stays frozen!
        loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
        p1 = trainer._train_phase(loader, epochs=2, residual_open=False, lr=cfg.lr)
        self.assertEqual(len(p1), 2)
        self.assertTrue(all(math.isfinite(r["loss"]) for r in p1))

        template_snap = [p.detach().clone() for m in trainer.model.template_modules() for p in m.parameters()]
        p2 = trainer._train_phase(loader, epochs=2, residual_open=True, lr=cfg.residual_lr)
        self.assertEqual(len(p2), 2)
        self.assertTrue(all(math.isfinite(r["loss"]) for r in p2))
        self.assertTrue(trainer.model.residual_open)
        for m in trainer.model.template_modules():
            self.assertTrue(all(not p.requires_grad for p in m.parameters()))
        for old_p, new_p in zip(
            template_snap, [p.detach() for m in trainer.model.template_modules() for p in m.parameters()]
        ):
            torch.testing.assert_close(old_p, new_p)

        metrics = trainer.evaluate(ds)
        self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
        self.assertLessEqual(metrics["max_abs_residual"], cfg.residual_limit_nm + 1e-6)

        with tempfile.TemporaryDirectory() as d:
            ckpt = trainer.save_checkpoint(Path(d) / f"stage3_{head_type}.pt")
            restored = Stage3FusionTrainer(config=cfg)
            restored.load_checkpoint(ckpt)
            self.assertEqual(restored.model.residual_open, trainer.model.residual_open)

    def test_stage3_regression_cpu(self):
        self._run_stage3("regression", "cpu")

    def test_stage3_flow_matching_cpu(self):
        self._run_stage3("flow_matching", "cpu")

    def test_stage3_cuda_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._run_stage3("regression", "cuda")
        self._run_stage3("flow_matching", "cuda")

    def test_stage3_preregistered_comparison_report_json(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair", "emergency_stop", "left_turn"))
        train_ds = Stage3FusionDataset(trials[:2], stride=30)
        val_ds = Stage3FusionDataset(trials[2:], stride=30)
        with tempfile.TemporaryDirectory() as d:
            report_path = Path(d) / "comparison.json"
            report = run_head_comparison(
                train_ds,
                val_ds,
                report_path=report_path,
                template_epochs=1,
                residual_epochs=1,
                micro_batch_size=8,
                device="cpu",
                flow_eval_steps=(2, 4, 8),
            )
            self.assertTrue(report_path.is_file())
            parsed = json.loads(report_path.read_text())
            self.assertEqual(parsed["schema_version"], "exo_il.stage3_head_comparison.v1")
            self.assertIn("dual_candidate_regression", parsed)
            self.assertIn("conditional_flow_matching", parsed)
            for key in ("steps_2", "steps_4", "steps_8"):
                self.assertIn(key, parsed["conditional_flow_matching"]["eval_by_euler_steps"])

    def test_regression_13_stage3_residual_decoder_roundtrip(self):
        trials = _sample_trials(("left_lead_stair",))
        for rho in (1.0, 2.0):
            ds = Stage3FusionDataset(trials, stride=40, residual_limit_nm=rho)
            cfg = Stage3Config(
                head_type="regression",
                template_epochs=0,
                residual_epochs=0,
                residual_limit_nm=rho,
                device="cpu",
                seed=23,
            )
            trainer = Stage3FusionTrainer(config=cfg)
            trainer.model.set_phase(residual_open=True)
            # Set known non-zero bias on residual_head so raw_r = atanh(0.5 / rho) => physical residual = 0.5 N m
            target_res_nm = 0.5
            raw_r = math.atanh(target_res_nm / rho)
            with torch.no_grad():
                trainer.model.residual_head[-1].weight.zero_()
                trainer.model.residual_head[-1].bias.fill_(raw_r)

            batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False)))
            ci, tg = trainer._move_batch(batch)
            trainer.model.eval()
            with torch.no_grad():
                out = trainer.model(ci)

            # Model's physical residual is exactly 0.5 N m, and candidates[..., 3] is raw_r
            torch.testing.assert_close(out["residual"], torch.full_like(out["residual"], target_res_nm), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out["candidates"][..., 3], torch.full_like(out["residual"], raw_r), atol=1e-5, rtol=1e-5)

            # AssistanceDecoder applies rho * tanh(r) ONCE -> exact match with out["residual"]!
            dec = AssistanceDecoder(residual_limit_nm=rho)
            cand_np = out["candidates"][0, 0, 0].cpu().numpy().copy()
            cand_zero_tpl = cand_np.copy()
            cand_zero_tpl[:, 1] = 0.0  # zero template amplitude to isolate residual term
            decoded_res = dec.decode([0.2, 0.7], cand_zero_tpl, [1.0, 1.0])
            np.testing.assert_allclose(decoded_res, [target_res_nm, target_res_nm], atol=1e-5)

            # Dataset target channel 3 also round-trips cleanly through AssistanceDecoder
            tg_cand = tg["candidates"][0, 0, 0].cpu().numpy().copy()
            tg_cand_zero_tpl = tg_cand.copy()
            tg_cand_zero_tpl[:, 1] = 0.0
            decoded_tg_res = dec.decode([0.2, 0.7], tg_cand_zero_tpl, [1.0, 1.0])
            expected_tg_res = rho * np.tanh(tg_cand[:, 3])
            np.testing.assert_allclose(decoded_tg_res, expected_tg_res, atol=1e-6)

    def test_regression_14_cfm_train_sample_distribution_match(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage3FusionDataset(trials, stride=40)
        cfg = Stage3Config(
            head_type="flow_matching",
            template_epochs=1,
            residual_epochs=0,
            micro_batch_size=4,
            grad_accum_steps=1,
            flow_steps=4,
            device="cpu",
            seed=23,
        )
        trainer = Stage3FusionTrainer(config=cfg)
        batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)))
        ci, tg = trainer._move_batch(batch)

        train_inputs, sample_inputs = [], []
        mode = {"phase": "train"}

        def hook(_mod, args):
            x_in = args[0].detach().cpu()
            if mode["phase"] == "train":
                train_inputs.append(x_in)
            else:
                sample_inputs.append(x_in)

        h = trainer.model.flow_head.register_forward_pre_hook(hook)
        try:
            mode["phase"] = "train"
            loss = trainer._compute_loss(ci, tg, residual_open=False)
            self.assertTrue(torch.isfinite(loss))
            mode["phase"] = "sample"
            with torch.no_grad():
                trainer.model(ci, flow_steps=4)
        finally:
            h.remove()

        self.assertTrue(len(train_inputs) > 0 and len(sample_inputs) > 0)
        # Exact same 24-D template latent state space (no closed residual channel, no zeroed coords!)
        self.assertEqual(train_inputs[0].shape[-1], 24)
        self.assertEqual(sample_inputs[0].shape[-1], 24)
        # Every single coordinate in training input is active (nonzero variance / nonzero abs sum)
        self.assertTrue((train_inputs[0].abs().sum(dim=0) > 0).all())
        self.assertTrue((sample_inputs[0].abs().sum(dim=0) > 0).all())

        # Direct ConditionalFlowMatchingHead active_mask support
        head = ConditionalFlowMatchingHead(condition_dim=16, action_dim=8, steps=4)
        cond = torch.randn(2, 16)
        mask = torch.tensor([[True, True, True, True, False, False, False, False]] * 2)
        sampled = head.sample(cond, active_mask=mask)
        self.assertEqual(float(sampled[:, 4:].abs().sum().item()), 0.0)

    def test_regression_15_cfm_candidates_always_valid_for_decoder(self):
        trials = _sample_trials(("left_lead_stair",))
        ds = Stage3FusionDataset(trials, stride=50)
        batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False)))
        dec = AssistanceDecoder(residual_limit_nm=1.0)

        for seed in (0, 1, 7, 23, 42):
            cfg = Stage3Config(head_type="flow_matching", flow_steps=4, device="cpu", seed=seed)
            trainer = Stage3FusionTrainer(config=cfg)
            ci, _ = trainer._move_batch(batch)
            trainer.model.eval()
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            with torch.no_grad():
                out = trainer.model(ci, flow_steps=4, generator=gen)
            cands = out["candidates"].cpu().numpy()
            self.assertTrue(np.isfinite(cands).all())
            self.assertTrue(np.all((cands[..., 0] >= 0.0) & (cands[..., 0] <= 1.0)))
            self.assertTrue(np.all(cands[..., 1] >= 0.0))
            for b in range(cands.shape[0]):
                for lead_opt in range(2):
                    for knot in range(4):
                        tau = dec.decode([0.1, 0.6], cands[b, lead_opt, knot], [1.0, 1.0])
                        self.assertTrue(np.isfinite(tau).all())

    def test_regression_17_checkpoint_faithful_config_phase_optimizer_rng(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage3FusionDataset(trials, stride=40, residual_limit_nm=2.0)
        cfg = Stage3Config(
            head_type="regression",
            template_epochs=1,
            residual_epochs=2,
            lr=1e-3,
            residual_lr=2e-3,
            micro_batch_size=4,
            grad_accum_steps=1,
            residual_limit_nm=2.0,
            device="cpu",
            seed=23,
        )
        trainer = Stage3FusionTrainer(config=cfg)
        loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)
        # Complete template phase (1 epoch) and 1 of 2 residual epochs
        trainer._train_phase(loader, epochs=1, residual_open=False, lr=cfg.lr)
        trainer._train_phase(loader, epochs=1, residual_open=True, lr=cfg.residual_lr)

        batch = next(iter(loader))
        ci, _ = trainer._move_batch(batch)
        trainer.model.eval()
        with torch.no_grad():
            before = trainer.model(ci)
        template_snap = [p.detach().clone() for m in trainer.model.template_modules() for p in m.parameters()]

        with tempfile.TemporaryDirectory() as d:
            ckpt = trainer.save_checkpoint(Path(d) / "stage3_rho2.pt")
            # Load into a default-config (rho=1.0) trainer!
            restored = Stage3FusionTrainer(config=Stage3Config(device="cpu", seed=99))
            restored.load_checkpoint(ckpt)

            # Config, rho, phase freeze state, optimizer, and inference output must match identically
            self.assertEqual(restored.model.residual_limit_nm, 2.0)
            self.assertEqual(restored.config.residual_limit_nm, 2.0)
            self.assertTrue(restored.model.residual_open)
            self.assertIsNotNone(restored.optimizer)
            for m in restored.model.template_modules():
                self.assertTrue(all(not p.requires_grad for p in m.parameters()))
            self.assertTrue(all(p.requires_grad for p in restored.model.residual_head.parameters()))

            restored.model.eval()
            with torch.no_grad():
                after = restored.model(ci)
            torch.testing.assert_close(before["residual"], after["residual"])
            torch.testing.assert_close(before["candidates"], after["candidates"])

            # fit() must resume ONLY the remaining 1 residual epoch and never re-run template phase!
            resumed_hist = restored.fit(ds)
            self.assertEqual(len(resumed_hist), 1)
            self.assertEqual(resumed_hist[0]["phase"], "residual")
            for old_p, new_p in zip(
                template_snap, [p.detach() for m in restored.model.template_modules() for p in m.parameters()]
            ):
                torch.testing.assert_close(old_p, new_p)

    def test_regression_18_stage3_eval_batch_size_invariance(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage3FusionDataset(trials, stride=40)
        cfg_bs1 = Stage3Config(head_type="regression", micro_batch_size=1, device="cpu", seed=23)
        trainer = Stage3FusionTrainer(config=cfg_bs1)
        m1 = trainer.evaluate(ds)
        trainer.config = Stage3Config(head_type="regression", micro_batch_size=5, device="cpu", seed=23)
        m5 = trainer.evaluate(ds)
        trainer.config = Stage3Config(head_type="regression", micro_batch_size=len(ds), device="cpu", seed=23)
        mall = trainer.evaluate(ds)
        for k in ("fusion_loss", "template_mse", "residual_mse", "max_abs_residual", "p_prepare_bce", "p_applicable_bce"):
            self.assertAlmostEqual(m1[k], m5[k], places=5)
            self.assertAlmostEqual(m1[k], mall[k], places=5)

    def test_regression_r2_13_stage3_grad_accum_exact_weighting(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage3FusionDataset(trials, stride=40)
        b_merged = next(iter(torch.utils.data.DataLoader(ds, batch_size=3, shuffle=False)))
        b_merged["targets"]["candidate_valid"][0, 1] = False

        def _slice_batch(b, sl):
            return {
                "controller_inputs": {k: v[sl].clone() for k, v in b["controller_inputs"].items()},
                "targets": {k: v[sl].clone() for k, v in b["targets"].items()},
            }

        b2 = _slice_batch(b_merged, slice(0, 2))
        b1 = _slice_batch(b_merged, slice(2, 3))

        # (A) Real forward/backward for both Phase 1 (template) and Phase 2 (residual)
        for residual_open in (False, True):
            cfg1 = Stage3Config(
                head_type="regression", grad_clip_norm=1e6, micro_batch_size=3, grad_accum_steps=1, device="cpu", seed=23
            )
            cfg2 = Stage3Config(
                head_type="regression", grad_clip_norm=1e6, micro_batch_size=2, grad_accum_steps=2, device="cpu", seed=23
            )
            t_merged = Stage3FusionTrainer(config=cfg1)
            t_accum = Stage3FusionTrainer(config=cfg2)
            t_accum.model.load_state_dict(t_merged.model.state_dict())

            t_merged.model.set_phase(residual_open=residual_open)
            t_accum.model.set_phase(residual_open=residual_open)
            t_merged.optimizer = torch.optim.AdamW([p for p in t_merged.model.parameters() if p.requires_grad], lr=1e-3)
            t_accum.optimizer = torch.optim.AdamW([p for p in t_accum.model.parameters() if p.requires_grad], lr=1e-3)
            t_merged._optimizer_phase = "residual" if residual_open else "template"
            t_accum._optimizer_phase = t_merged._optimizer_phase

            grads_merged, grads_accum = [], []
            t_merged.optimizer.step = lambda *a, **k: grads_merged.append(
                [p.grad.detach().clone() for p in t_merged.model.parameters() if p.grad is not None]
            )
            t_accum.optimizer.step = lambda *a, **k: grads_accum.append(
                [p.grad.detach().clone() for p in t_accum.model.parameters() if p.grad is not None]
            )
            t_merged._train_phase([b_merged], epochs=1, residual_open=residual_open, lr=1e-3)
            t_accum._train_phase([b2, b1], epochs=1, residual_open=residual_open, lr=1e-3)
            self.assertEqual(len(grads_merged), 1)
            self.assertEqual(len(grads_accum), 1)
            for gm, ga in zip(grads_merged[0], grads_accum[0]):
                torch.testing.assert_close(ga, gm, atol=1e-5, rtol=1e-4)

        # (B) Codex exact repro: sizes 2 and 1 with mean grads 0 and 2 -> exact merged grad 2/3
        cfg2 = Stage3Config(head_type="regression", grad_clip_norm=1e6, micro_batch_size=2, grad_accum_steps=2, device="cpu", seed=23)
        t_syn = Stage3FusionTrainer(config=cfg2)
        t_syn.model.set_phase(residual_open=True)
        w = t_syn.model.residual_head[-1].bias
        t_syn.optimizer = torch.optim.AdamW([p for p in t_syn.model.parameters() if p.requires_grad], lr=1e-3)
        t_syn._optimizer_phase = "residual"
        captured = []
        t_syn.optimizer.step = lambda *a, **k: captured.append(float(w.grad[0].detach().item()))
        call_idx = {"i": 0}

        def fake_loss(ci, tg, residual_open):
            i = call_idx["i"]
            call_idx["i"] += 1
            return w[0] * (0.0 if i == 0 else 2.0)

        t_syn._compute_loss = fake_loss
        t_syn._train_phase([b2, b1], epochs=1, residual_open=True, lr=1e-3)
        self.assertEqual(len(captured), 1)
        self.assertAlmostEqual(captured[0], 2.0 / 3.0, places=6)

    def test_regression_r2_14_stage3_checkpoint_resume_shuffle_order(self):
        trials = _sample_trials(("left_lead_stair", "right_lead_stair"))
        ds = Stage3FusionDataset(trials, stride=50)
        cfg_cont = Stage3Config(
            head_type="regression", template_epochs=2, residual_epochs=0, micro_batch_size=2, grad_accum_steps=1, device="cpu", seed=23
        )
        cfg_ep1 = Stage3Config(
            head_type="regression", template_epochs=1, residual_epochs=0, micro_batch_size=2, grad_accum_steps=1, device="cpu", seed=23
        )

        def _wrap(trainer, log_list):
            orig = trainer._move_batch

            def wrapped(batch):
                log_list.extend(list(batch["meta"]["sample_id"]))
                return orig(batch)

            trainer._move_batch = wrapped

        cont = Stage3FusionTrainer(config=cfg_cont)
        cont_orders = []
        _wrap(cont, cont_orders)
        cont.fit(ds)
        n = len(ds)
        cont_ep2 = cont_orders[n:]

        with tempfile.TemporaryDirectory() as d:
            part = Stage3FusionTrainer(config=cfg_ep1)
            part.fit(ds)
            ckpt = part.save_checkpoint(Path(d) / "s3_ep1.pt")

            resumed = Stage3FusionTrainer(config=Stage3Config(head_type="regression", device="cpu", seed=99))
            resumed.load_checkpoint(ckpt)
            resumed.config = cfg_cont
            resumed_ep2 = []
            _wrap(resumed, resumed_ep2)
            resumed.fit(ds)

        self.assertEqual(len(cont_ep2), n)
        self.assertEqual(resumed_ep2, cont_ep2)

    def test_regression_r2_15_stage3_checkpoint_restores_flow_steps(self):
        trials = _sample_trials(("left_lead_stair",))
        ds = Stage3FusionDataset(trials, stride=50)
        batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False)))

        orig = Stage3FusionTrainer(
            config=Stage3Config(head_type="flow_matching", flow_steps=2, device="cpu", seed=23)
        )
        ci, _ = orig._move_batch(batch)
        orig.model.eval()
        g1 = torch.Generator(device="cpu").manual_seed(1234)
        with torch.no_grad():
            before = orig.model(ci, generator=g1)

        with tempfile.TemporaryDirectory() as d:
            ckpt = orig.save_checkpoint(Path(d) / "stage3_flow_s2.pt")
            restored = Stage3FusionTrainer(
                config=Stage3Config(head_type="flow_matching", flow_steps=8, device="cpu", seed=99)
            )
            restored.load_checkpoint(ckpt)

        self.assertEqual(restored.config.flow_steps, 2)
        self.assertEqual(restored.model.flow_head.steps, 2)
        restored.model.eval()
        g2 = torch.Generator(device="cpu").manual_seed(1234)
        with torch.no_grad():
            after = restored.model(ci, generator=g2)

        delta = float((before["candidates"] - after["candidates"]).abs().max().item())
        self.assertEqual(delta, 0.0)


class BenchmarkTests(unittest.TestCase):
    def _check_report(self, report: dict):
        expected = {
            "FastGaitTCN",
            "TinyIMUStudent",
            "LightweightVisionEncoder",
            "CausalMultimodalFusion",
            "DualCandidateRegressionHead",
            "ConditionalFlowMatchingHead_steps2",
            "ConditionalFlowMatchingHead_steps4",
            "ConditionalFlowMatchingHead_steps8",
        }
        self.assertEqual(set(report["modules"].keys()), expected)
        for name, entry in report["modules"].items():
            self.assertGreater(entry["param_count"], 0, name)
            self.assertGreater(entry["p50_ms"], 0.0, name)
            self.assertLessEqual(entry["p50_ms"], entry["p95_ms"] + 1e-9, name)
            self.assertLessEqual(entry["p95_ms"], entry["p99_ms"] + 1e-9, name)
            self.assertGreaterEqual(entry["peak_cuda_mem_mb"], 0.0, name)

    def test_benchmark_cpu(self):
        report = profile_all_models(device="cpu", warmup=2, iters=5, flow_steps=(2, 4, 8))
        self._check_report(report)

    def test_benchmark_cuda_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        report = profile_all_models(device="cuda", warmup=3, iters=10, flow_steps=(2, 4, 8))
        self._check_report(report)


if __name__ == "__main__":
    unittest.main()
