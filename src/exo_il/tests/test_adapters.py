"""Comprehensive Milestone 2 unit tests for edge adapters, safety protocol,
synchronized trial logging, ROS 2 dual-rate bridge, Rokid benchmark, and RPi5 scripts.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

import _support  # noqa: F401  (ensures repo-root unittest discovery works without PYTHONPATH)
from exo_il.adapters import (
    CMD_FLAG_ESTOP,
    CMD_FLAG_HANDHELD_ENABLE,
    CMD_FLAG_RESET_FAULT,
    CMD_FRAME_SIZE,
    EDGE_ENABLE_RISING,
    EDGE_ESTOP_RISING,
    EDGE_WITHDRAW_RISING,
    HANDHELD_ENABLE,
    HANDHELD_ESTOP,
    HANDHELD_WITHDRAW,
    TEL_FLAG_FAULT_LATCHED,
    TEL_FLAG_IMU_VALID,
    TEL_FRAME_SIZE,
    ExoILDualRateNode,
    McuCommandFrame,
    McuCommandValidator,
    McuMode,
    McuTelemetryFrame,
    MockRokidGlassesClient,
    ProtocolError,
    RokidBenchConfig,
    SynchronizedTrialLogger,
    TrialLogReader,
    VisionSample,
    benchmark_rokid_client,
    crc16_ccitt,
    parse_telemetry_frame,
)
from exo_il.adapters.ros2_bridge import (
    bytes_to_ros_data,
    decode_slow_plan_payload,
    encode_slow_fault_payload,
    encode_slow_plan_payload,
    encode_vision_payload,
    main as ros2_bridge_main,
    ros_msg_to_bytes,
)
from exo_il.contracts import GateState

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


class TestMcuProtocol(unittest.TestCase):
    def test_crc16_ccitt_standard_vector(self) -> None:
        self.assertEqual(crc16_ccitt(b"123456789"), 0x29B1)

    def test_command_pack_unpack_roundtrip(self) -> None:
        frame = McuCommandFrame(
            session_id=0x12345678,
            sequence=42,
            valid_until_ns=1_050_000_000,
            mode=McuMode.TORQUE,
            left_torque_nm=3.25,
            right_torque_nm=-2.5,
            flags=CMD_FLAG_HANDHELD_ENABLE,
        )
        raw = frame.pack()
        self.assertEqual(len(raw), CMD_FRAME_SIZE)
        decoded = McuCommandFrame.unpack(raw)
        self.assertEqual(decoded.session_id, frame.session_id)
        self.assertEqual(decoded.sequence, frame.sequence)
        self.assertEqual(decoded.valid_until_ns, frame.valid_until_ns)
        self.assertEqual(decoded.mode, frame.mode)
        self.assertEqual(decoded.flags, frame.flags)
        self.assertAlmostEqual(decoded.left_torque_nm, frame.left_torque_nm, places=5)
        self.assertAlmostEqual(decoded.right_torque_nm, frame.right_torque_nm, places=5)

    def test_crc_corruption_rejected_without_watchdog_renewal(self) -> None:
        validator = McuCommandValidator(expected_session_id=7, watchdog_timeout_ns=50_000_000)
        good = McuCommandFrame(7, 1, 200_000_000, McuMode.TORQUE, 1.0, 1.0).pack()
        res1 = validator.validate(good, now_ns=100_000_000)
        self.assertTrue(res1.accepted)
        self.assertTrue(res1.watchdog_renewed)

        corrupted = bytearray(McuCommandFrame(7, 2, 200_000_000, McuMode.TORQUE, 1.0, 1.0).pack())
        corrupted[10] ^= 0xFF
        res2 = validator.validate(bytes(corrupted), now_ns=130_000_000)
        self.assertFalse(res2.accepted)
        self.assertEqual(res2.reason, "crc_mismatch")
        self.assertFalse(res2.watchdog_renewed)
        self.assertEqual(validator.last_valid_rx_ns, 100_000_000)

        with self.assertRaises(ProtocolError):
            McuCommandFrame.unpack(bytes(corrupted))

    def test_duplicate_and_stale_sequences_never_renew_watchdog(self) -> None:
        validator = McuCommandValidator(expected_session_id=9, watchdog_timeout_ns=50_000_000)
        f1 = McuCommandFrame(9, 10, 500_000_000, McuMode.TORQUE, 2.0, 2.0).pack()
        r1 = validator.validate(f1, now_ns=100_000_000)
        self.assertTrue(r1.accepted)
        self.assertFalse(validator.watchdog_expired(140_000_000))

        # Replay exact duplicate packet repeatedly across watchdog boundary
        for t in (120_000_000, 140_000_000, 160_000_000):
            dup = validator.validate(f1, now_ns=t)
            self.assertFalse(dup.accepted)
            self.assertEqual(dup.reason, "duplicate_sequence")
            self.assertFalse(dup.watchdog_renewed)

        # Watchdog MUST expire because duplicates did not renew it
        self.assertEqual(validator.last_valid_rx_ns, 100_000_000)
        self.assertTrue(validator.watchdog_expired(160_000_000))

        # Stale sequence (older than last_sequence=10) also rejected
        stale_frame = McuCommandFrame(9, 9, 500_000_000, McuMode.TORQUE, 2.0, 2.0).pack()
        stale_res = validator.validate(stale_frame, now_ns=165_000_000)
        self.assertFalse(stale_res.accepted)
        self.assertEqual(stale_res.reason, "stale_sequence")
        self.assertFalse(stale_res.watchdog_renewed)

    def test_uint32_sequence_wraparound(self) -> None:
        validator = McuCommandValidator(expected_session_id=3, watchdog_timeout_ns=50_000_000)
        seqs = [0xFFFFFFFE, 0xFFFFFFFF, 0x00000000, 0x00000001]
        t = 100_000_000
        for seq in seqs:
            frame = McuCommandFrame(3, seq, t + 50_000_000, McuMode.TORQUE, 1.0, 1.0)
            res = validator.validate(frame.pack(), now_ns=t)
            self.assertTrue(res.accepted, f"wraparound seq 0x{seq:08X} should be accepted")
            self.assertTrue(res.watchdog_renewed)
            t += 10_000_000

        # Pre-wraparound sequence 0xFFFFFFFF after 0x00000001 must be rejected as stale
        old = McuCommandFrame(3, 0xFFFFFFFF, t + 50_000_000, McuMode.TORQUE, 1.0, 1.0)
        res_old = validator.validate(old.pack(), now_ns=t)
        self.assertFalse(res_old.accepted)
        self.assertEqual(res_old.reason, "stale_sequence")

    def test_session_id_reboot_epoch_and_expiry(self) -> None:
        validator = McuCommandValidator(expected_session_id=100, watchdog_timeout_ns=50_000_000)

        wrong_session = McuCommandFrame(99, 1, 200_000_000, McuMode.TORQUE, 1.0, 1.0)
        res_bad = validator.validate(wrong_session.pack(), now_ns=100_000_000)
        self.assertFalse(res_bad.accepted)
        self.assertEqual(res_bad.reason, "session_mismatch")

        expired = McuCommandFrame(100, 1, 99_999_999, McuMode.TORQUE, 1.0, 1.0)
        res_exp = validator.validate(expired.pack(), now_ns=100_000_000)
        self.assertFalse(res_exp.accepted)
        self.assertEqual(res_exp.reason, "command_expired")

        # Valid command in session 100
        ok = McuCommandFrame(100, 5, 200_000_000, McuMode.TORQUE, 1.0, 1.0)
        self.assertTrue(validator.validate(ok.pack(), now_ns=100_000_000).accepted)

        # Reboot -> new session epoch 101 allows sequence to restart at 0
        validator.reset_session(101)
        self.assertTrue(validator.watchdog_expired(110_000_000))
        old_epoch = McuCommandFrame(100, 6, 200_000_000, McuMode.TORQUE, 1.0, 1.0)
        self.assertFalse(validator.validate(old_epoch.pack(), now_ns=110_000_000).accepted)
        new_epoch = McuCommandFrame(101, 0, 200_000_000, McuMode.STANDBY, 0.0, 0.0)
        self.assertTrue(validator.validate(new_epoch.pack(), now_ns=110_000_000).accepted)

    def test_non_finite_and_out_of_range_torque_rejected(self) -> None:
        validator = McuCommandValidator(expected_session_id=1, max_torque_nm=10.0)
        nan_cmd = McuCommandFrame(1, 1, 200_000_000, McuMode.TORQUE, float("nan"), 0.0)
        res_nan = validator.validate(nan_cmd.pack(), now_ns=100_000_000)
        self.assertFalse(res_nan.accepted)
        self.assertEqual(res_nan.reason, "non_finite_torque")

        over_cmd = McuCommandFrame(1, 2, 200_000_000, McuMode.TORQUE, 15.0, 0.0)
        res_over = validator.validate(over_cmd.pack(), now_ns=100_000_000)
        self.assertFalse(res_over.accepted)
        self.assertEqual(res_over.reason, "torque_out_of_range")

    def test_telemetry_roundtrip_and_fsr_isolation(self) -> None:
        imu = np.arange(12, dtype=np.float32).reshape(2, 6) * 0.5
        tel = McuTelemetryFrame(
            session_id=5,
            sequence=123,
            mcu_time_ns=500_000_000,
            imu=imu,
            encoder_pos_rad=np.array([0.2, -0.3], dtype=np.float32),
            encoder_vel_rad_s=np.array([1.1, -0.8], dtype=np.float32),
            measured_torque_nm=np.array([3.5, 2.5], dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
            handheld_edges=EDGE_ENABLE_RISING,
            status_flags=TEL_FLAG_IMU_VALID,
            fsr_newton=np.array([420.0, 15.0], dtype=np.float32),
        )
        raw = tel.pack()
        self.assertEqual(len(raw), TEL_FRAME_SIZE)
        decoded = parse_telemetry_frame(raw)
        np.testing.assert_allclose(decoded.imu, imu, atol=1e-5)
        np.testing.assert_allclose(decoded.fsr_newton, [420.0, 15.0], atol=1e-4)
        self.assertTrue(decoded.handheld_enable)
        self.assertEqual(decoded.handheld_edges, EDGE_ENABLE_RISING)

        ctrl = decoded.to_controller_inputs(t_arrival_ns=501_000_000)
        self.assertNotIn("fsr", ctrl)
        self.assertNotIn("fsr_newton", ctrl)
        eval_labels = decoded.to_evaluation_labels()
        self.assertIn("fsr_newton", eval_labels)

        # Without FSR
        tel_no_fsr = McuTelemetryFrame(
            session_id=5,
            sequence=124,
            mcu_time_ns=510_000_000,
            imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            fsr_newton=None,
        )
        decoded_no_fsr = parse_telemetry_frame(tel_no_fsr.pack())
        self.assertIsNone(decoded_no_fsr.fsr_newton)
        self.assertEqual(decoded_no_fsr.to_evaluation_labels(), {})

    def test_bug4_active_command_valid_until_ns_expires_execution(self) -> None:
        """Regression #4: accepted command expires at half-open valid_until_ns even before comms watchdog."""
        validator = McuCommandValidator(expected_session_id=7, watchdog_timeout_ns=50_000_000)
        cmd = McuCommandFrame(7, 1, valid_until_ns=1, mode=McuMode.TORQUE, left_torque_nm=1.0, right_torque_nm=1.0)
        res = validator.validate(cmd.pack(), now_ns=0)
        self.assertTrue(res.accepted)
        self.assertEqual(validator.active_valid_until_ns, 1)
        self.assertFalse(validator.command_expired(0))
        self.assertFalse(validator.watchdog_expired(0))
        self.assertTrue(validator.execution_valid(0))

        # Half-open [0, 1): expired at now_ns == 1 and now_ns == 2 even though comms watchdog is 50 ms
        self.assertTrue(validator.command_expired(1))
        self.assertTrue(validator.watchdog_expired(1))
        self.assertFalse(validator.execution_valid(1))
        self.assertTrue(validator.watchdog_expired(2))

        # Exact boundary at ingress: now_ns == valid_until_ns must be rejected
        boundary = McuCommandFrame(7, 2, valid_until_ns=10, mode=McuMode.TORQUE, left_torque_nm=1.0, right_torque_nm=1.0)
        res_b = validator.validate(boundary.pack(), now_ns=10)
        self.assertFalse(res_b.accepted)
        self.assertEqual(res_b.reason, "command_expired")

    def test_bug1_telemetry_edge_bits_trigger_emergency_and_withdraw(self) -> None:
        """Regression #1: EDGE_ESTOP_RISING and EDGE_WITHDRAW_RISING are reflected in controller inputs."""
        imu = np.zeros((2, 6), dtype=np.float32)
        tel_estop_edge = McuTelemetryFrame(
            session_id=1,
            sequence=1,
            mcu_time_ns=10_000_000,
            imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
            handheld_edges=EDGE_ESTOP_RISING,
        )
        ctrl_e = tel_estop_edge.to_controller_inputs(t_arrival_ns=10_000_000)
        self.assertTrue(ctrl_e["emergency"])

        tel_withdraw_edge = McuTelemetryFrame(
            session_id=1,
            sequence=2,
            mcu_time_ns=20_000_000,
            imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
            handheld_edges=EDGE_WITHDRAW_RISING,
        )
        ctrl_w = tel_withdraw_edge.to_controller_inputs(t_arrival_ns=20_000_000)
        self.assertTrue(ctrl_w["withdraw"])


class TestSynchronizedTrialLogger(unittest.TestCase):
    def test_roundtrip_monotonic_and_label_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trial_dir = Path(tmp) / "trial_001"
            with SynchronizedTrialLogger(
                trial_dir,
                trial_id="trial_001",
                metadata={"subject": "synthetic"},
            ) as logger:
                logger.record(
                    t_arrival_ns=10_000_000,
                    controller_inputs={"imu": np.zeros((2, 6)), "imu_valid": True},
                    evaluation_labels={"fsr_newton": [300.0, 20.0], "teacher_torque_nm": [4.0, 1.0]},
                    stream_timestamps_ns={"mcu": 9_500_000, "camera": 8_000_000},
                )
                logger.record(
                    t_arrival_ns=20_000_000,
                    controller_inputs={"imu": np.ones((2, 6)), "imu_valid": True},
                    evaluation_labels={"reference_video_path": "ref.mp4"},
                )
                # Non-monotonic timestamp must fail
                with self.assertRaises(ValueError):
                    logger.record(
                        t_arrival_ns=20_000_000,
                        controller_inputs={"imu_valid": True},
                    )
                with self.assertRaises(ValueError):
                    logger.record(
                        t_arrival_ns=15_000_000,
                        controller_inputs={"imu_valid": True},
                    )
                # Privileged labels leaking into controller_inputs must fail
                for bad_key in ("fsr", "fsr_newton", "reference_video", "teacher_torque"):
                    with self.assertRaises(ValueError):
                        logger.record(
                            t_arrival_ns=30_000_000,
                            controller_inputs={bad_key: 1.0},
                        )
                # Nested forbidden key must also fail
                with self.assertRaises(ValueError):
                    logger.record(
                        t_arrival_ns=30_000_000,
                        controller_inputs={"sensors": {"fsr_newton": [1.0, 2.0]}},
                    )
                # Regression #11: forbidden keys nested inside lists and tuples must fail
                with self.assertRaises(ValueError):
                    logger.record(
                        t_arrival_ns=30_000_000,
                        controller_inputs={"history": [{"FSR_NEWTON": [100.0, 200.0]}]},
                    )
                with self.assertRaises(ValueError):
                    logger.record(
                        t_arrival_ns=30_000_000,
                        controller_inputs={"nested": ([{"teacher_torque": 2.5}],)},
                    )

            reader = TrialLogReader(trial_dir)
            self.assertTrue(reader.verify_integrity())
            meta = reader.read_metadata()
            self.assertEqual(meta["sample_count"], 2)
            self.assertEqual(meta["trial_id"], "trial_001")

            # Default snapshots MUST NOT expose evaluation_labels
            ctrl_snaps = reader.load_all(include_evaluation_labels=False)
            self.assertEqual(len(ctrl_snaps), 2)
            for snap in ctrl_snaps:
                self.assertEqual(dict(snap.evaluation_labels), {})
                self.assertNotIn("fsr_newton", snap.controller_inputs)

            # Evaluation mode exposes evaluation_labels cleanly
            eval_snaps = reader.load_all(include_evaluation_labels=True)
            self.assertEqual(eval_snaps[0].evaluation_labels["fsr_newton"], (300.0, 20.0))
            self.assertEqual(eval_snaps[1].evaluation_labels["reference_video_path"], "ref.mp4")


class TestRos2BridgeOfflineMock(unittest.TestCase):
    def _make_telemetry(self, seq: int, t_ns: int, *, confirm: bool = True, estop: bool = False) -> McuTelemetryFrame:
        imu = np.zeros((2, 6), dtype=np.float32)
        if confirm:
            imu[:, 0] = np.array([2.5, 1.5], dtype=np.float32)
        state = HANDHELD_ENABLE | (HANDHELD_ESTOP if estop else 0)
        return McuTelemetryFrame(
            session_id=11,
            sequence=seq,
            mcu_time_ns=t_ns,
            imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=state,
            status_flags=TEL_FLAG_IMU_VALID,
        )

    def _sync_zero_offset(self, node: ExoILDualRateNode, t_ns: int = 0) -> None:
        self.assertTrue(node.update_clock_sync_rtt(t_ns, t_ns, t_ns, t_ns + 1_000_000))

    def test_bounded_queues_and_dual_rate_execution(self) -> None:
        node = ExoILDualRateNode(
            session_id=11,
            telemetry_queue_len=3,
            vision_queue_len=2,
            command_queue_len=4,
            mock_mode=True,
        )
        self._sync_zero_offset(node, 0)
        validator = McuCommandValidator(expected_session_id=11, watchdog_timeout_ns=50_000_000)

        # Overflow telemetry queue to verify maxlen bounding
        for i in range(5):
            node.ingest_telemetry(self._make_telemetry(i, (i + 1) * 10_000_000), t_arrival_ns=(i + 1) * 10_000_000)
        self.assertEqual(len(node.telemetry_queue), 3)
        self.assertEqual(node.telemetry_queue.dropped, 2)

        # Ingest fresh vision and step slow loop at t=50ms
        node.ingest_vision(VisionSample(t_sample_ns=50_000_000, t_arrival_ns=50_000_000, stair_score=0.9, valid=True))
        plan = node.step_slow(50_000_000)
        self.assertEqual(node.slow_tick_count, 1)
        self.assertEqual(plan.plan_id, "plan:0")

        # Run 100 Hz fast loop ticks; verify valid MCU frames & ACTIVE transition
        out1 = node.step_fast(50_000_000)
        self.assertEqual(out1.decision.state, GateState.ACTIVE)
        self.assertEqual(out1.mcu_frame.mode, McuMode.TORQUE)
        self.assertTrue(validator.validate(out1.mcu_frame.pack(), now_ns=50_000_000).accepted)

        node.ingest_telemetry(self._make_telemetry(6, 60_000_000), t_arrival_ns=60_000_000)
        out2 = node.step_fast(60_000_000)
        self.assertEqual(out2.mcu_frame.sequence, out1.mcu_frame.sequence + 1)
        self.assertTrue(validator.validate(out2.mcu_frame.pack(), now_ns=60_000_000).accepted)

        # Emergency stop forces ESTOP mode and zero torque
        node.ingest_telemetry(self._make_telemetry(7, 70_000_000, estop=True), t_arrival_ns=70_000_000)
        out3 = node.step_fast(70_000_000)
        self.assertEqual(out3.decision.state, GateState.FAULT)
        self.assertEqual(out3.mcu_frame.mode, McuMode.ESTOP)
        self.assertEqual(out3.mcu_frame.left_torque_nm, 0.0)
        self.assertEqual(out3.mcu_frame.right_torque_nm, 0.0)

    def test_bug1_estop_and_withdraw_latched_across_subsequent_normal_packets(self) -> None:
        """Regression #1: ESTOP/withdraw and edge bits cannot be overwritten by later normal packets."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        self._sync_zero_offset(node, 0)
        node.ingest_telemetry(self._make_telemetry(1, 10_000_000), t_arrival_ns=10_000_000)
        node.ingest_vision(VisionSample(10_000_000, 10_000_000, stair_score=0.9, valid=True, evidence_id="v1"))
        node.step_slow(10_000_000)
        self.assertEqual(node.step_fast(10_000_000).decision.state, GateState.ACTIVE)

        # Withdraw edge followed immediately by a normal packet before next fast tick
        imu = np.zeros((2, 6), dtype=np.float32)
        imu[:, 0] = [2.5, 1.5]
        w_edge = McuTelemetryFrame(
            session_id=11, sequence=2, mcu_time_ns=15_000_000, imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE, handheld_edges=EDGE_WITHDRAW_RISING,
        )
        node.ingest_telemetry(w_edge, t_arrival_ns=15_000_000)
        node.ingest_telemetry(self._make_telemetry(3, 20_000_000), t_arrival_ns=20_000_000)
        out_w = node.step_fast(20_000_000)
        self.assertEqual(out_w.decision.state, GateState.WITHDRAW)

        # ESTOP edge followed by normal packet before next fast tick MUST latch FAULT/ESTOP
        e_edge = McuTelemetryFrame(
            session_id=11, sequence=4, mcu_time_ns=25_000_000, imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE, handheld_edges=EDGE_ESTOP_RISING,
        )
        node.ingest_telemetry(e_edge, t_arrival_ns=25_000_000)
        node.ingest_telemetry(self._make_telemetry(5, 30_000_000), t_arrival_ns=30_000_000)
        out_e = node.step_fast(30_000_000)
        self.assertEqual(out_e.decision.state, GateState.FAULT)
        self.assertEqual(out_e.mcu_frame.mode, McuMode.ESTOP)
        self.assertEqual(out_e.mcu_frame.left_torque_nm, 0.0)
        self.assertEqual(out_e.mcu_frame.right_torque_nm, 0.0)

        # Subsequent normal packets MUST NOT clear ESTOP without explicit reset_fault
        node.ingest_telemetry(self._make_telemetry(6, 40_000_000), t_arrival_ns=40_000_000)
        out_still_fault = node.step_fast(40_000_000)
        self.assertEqual(out_still_fault.decision.state, GateState.FAULT)
        self.assertEqual(out_still_fault.mcu_frame.mode, McuMode.ESTOP)

        # Explicit reset_fault clears ESTOP into WITHDRAW (safe)
        node.ingest_telemetry(self._make_telemetry(7, 50_000_000), t_arrival_ns=50_000_000)
        out_reset = node.step_fast(50_000_000, reset_fault=True)
        self.assertEqual(out_reset.decision.state, GateState.WITHDRAW)

    def test_bug2_duplicate_stale_and_wrong_session_telemetry_never_renew_watchdog(self) -> None:
        """Regression #2: duplicate/stale sequence or session change cannot renew _last_imu_ns."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        self._sync_zero_offset(node, 0)
        pkt1 = self._make_telemetry(1, 10_000_000)
        self.assertTrue(node.ingest_telemetry(pkt1, t_arrival_ns=10_000_000))
        imu_ts_after_pkt1 = node._last_imu_ns
        self.assertIsNotNone(imu_ts_after_pkt1)
        self.assertLessEqual(imu_ts_after_pkt1, 10_000_000)
        node.ingest_vision(VisionSample(10_000_000, 10_000_000, stair_score=0.9, valid=True, evidence_id="v1"))
        node.step_slow(10_000_000)
        self.assertEqual(node.step_fast(10_000_000).decision.state, GateState.ACTIVE)

        # Repeatedly replay duplicate seq=1 up to 100 ms -> MUST be rejected and IMU must time out
        for t in range(20_000_000, 110_000_000, 10_000_000):
            self.assertFalse(node.ingest_telemetry(pkt1, t_arrival_ns=t))
            out = node.step_fast(t)
        self.assertNotEqual(out.decision.state, GateState.ACTIVE)
        self.assertEqual(out.torque_command.reason, "imu_timeout")
        self.assertEqual(node._last_imu_ns, imu_ts_after_pkt1)

        # uint32 wraparound succeeds, then pre-wraparound seq is rejected
        node2 = ExoILDualRateNode(session_id=11, mock_mode=True)
        self._sync_zero_offset(node2, 0)
        self.assertTrue(node2.ingest_telemetry(self._make_telemetry(0xFFFFFFFF, 10_000_000), t_arrival_ns=10_000_000))
        self.assertTrue(node2.ingest_telemetry(self._make_telemetry(0x00000000, 20_000_000), t_arrival_ns=20_000_000))
        self.assertFalse(node2.ingest_telemetry(self._make_telemetry(0xFFFFFFFF, 30_000_000), t_arrival_ns=30_000_000))

        # Session change invalidates cached plan and forces safe state
        node2.ingest_vision(VisionSample(20_000_000, 20_000_000, stair_score=0.9, valid=True, evidence_id="v2"))
        node2.step_slow(20_000_000)
        self.assertEqual(node2.step_fast(20_000_000).decision.state, GateState.ACTIVE)
        wrong_sess = McuTelemetryFrame(
            session_id=99, sequence=1, mcu_time_ns=30_000_000,
            imu=np.ones((2, 6), dtype=np.float32) * 2.0,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
        )
        self.assertFalse(node2.ingest_telemetry(wrong_sess, t_arrival_ns=30_000_000))
        self.assertIsNone(node2._plan)
        out_sess = node2.step_fast(30_000_000)
        self.assertEqual(out_sess.decision.state, GateState.WITHDRAW)
        self.assertNotEqual(out_sess.mcu_frame.mode, McuMode.TORQUE)

    def test_bug3_clock_mapping_pi_to_mcu_and_unsynced_forbids_torque(self) -> None:
        """Regression #3: Pi deadline is mapped to MCU clock domain; unsynced clock forbids TORQUE."""
        # Case A: unsynchronized clock (no mcu_time_ns) forbids TORQUE mode
        unsynced = ExoILDualRateNode(session_id=11, mock_mode=True)
        imu = np.zeros((2, 6), dtype=float)
        imu[:, 0] = [2.5, 1.5]
        unsynced.ingest_telemetry(
            {"imu": imu, "imu_valid": True, "handheld_enable": True},
            t_arrival_ns=10_000_000,
        )
        self.assertFalse(unsynced.clock_synced)
        unsynced.ingest_vision(VisionSample(10_000_000, 10_000_000, stair_score=0.9, valid=True, evidence_id="v1"))
        unsynced.step_slow(10_000_000)
        out_u = unsynced.step_fast(10_000_000)
        self.assertNotEqual(out_u.mcu_frame.mode, McuMode.TORQUE)
        self.assertEqual(out_u.mcu_frame.left_torque_nm, 0.0)
        self.assertEqual(out_u.mcu_frame.right_torque_nm, 0.0)

        # Case B: Pi clock at 1000 s, MCU clock at 1 s, horizon 30 ms -> MCU rejects at 2 s
        pi_t = 1_000_000_000_000  # 1000 s
        mcu_t = 1_000_000_000     # 1 s
        node = ExoILDualRateNode(session_id=11, command_horizon_ns=30_000_000, mock_mode=True)
        self.assertTrue(node.update_clock_sync_rtt(pi_t - 500_000, mcu_t, mcu_t, pi_t + 500_000))
        node.ingest_telemetry(self._make_telemetry(1, mcu_t), t_arrival_ns=pi_t)
        self.assertTrue(node.clock_synced)
        node.ingest_vision(VisionSample(pi_t, pi_t, stair_score=0.9, valid=True, evidence_id="v1"))
        node.step_slow(pi_t)
        out = node.step_fast(pi_t)
        self.assertEqual(out.mcu_frame.mode, McuMode.TORQUE)
        # Conservative deadline subtracts 500 us half-RTT + 6 us drift over 30 ms horizon (200 ppm)
        self.assertEqual(out.mcu_frame.valid_until_ns, mcu_t + 30_000_000 - 500_000 - 6_000)

        validator = McuCommandValidator(expected_session_id=11)
        # At MCU t=2 s, command MUST be rejected as expired
        res_late = validator.validate(out.mcu_frame.pack(), now_ns=2_000_000_000)
        self.assertFalse(res_late.accepted)
        self.assertEqual(res_late.reason, "command_expired")
        # At MCU t=1.01 s (within 30 ms horizon), command is accepted
        res_ok = validator.validate(out.mcu_frame.pack(), now_ns=1_010_000_000)
        self.assertTrue(res_ok.accepted)

    def test_bug5_ros2_bridge_stale_vision_replan_cannot_resurrect_active(self) -> None:
        """Regression #5: replanning on pre-withdraw vision evidence cannot recover ACTIVE."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        self._sync_zero_offset(node, 0)
        node.ingest_telemetry(self._make_telemetry(1, 0), t_arrival_ns=0)
        node.ingest_vision(VisionSample(0, 0, stair_score=0.9, valid=True, evidence_id="v0"))
        node.step_slow(0)
        self.assertEqual(node.step_fast(0).decision.state, GateState.ACTIVE)

        # Withdraw at t=10 ms
        imu = np.zeros((2, 6), dtype=np.float32)
        imu[:, 0] = [2.5, 1.5]
        w_tel = McuTelemetryFrame(
            session_id=11, sequence=2, mcu_time_ns=10_000_000, imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE | HANDHELD_WITHDRAW,
        )
        node.ingest_telemetry(w_tel, t_arrival_ns=10_000_000)
        self.assertEqual(node.step_fast(10_000_000).decision.state, GateState.WITHDRAW)

        # Replan at t=20 ms and t=30 ms WITHOUT any new post-withdraw vision sample
        node.ingest_telemetry(self._make_telemetry(3, 20_000_000), t_arrival_ns=20_000_000)
        plan_stale = node.step_slow(20_000_000)
        self.assertEqual(int(plan_stale.evidence_time_ns), 0)
        self.assertNotEqual(node.step_fast(20_000_000).decision.state, GateState.ACTIVE)

        node.ingest_telemetry(self._make_telemetry(4, 30_000_000), t_arrival_ns=30_000_000)
        node.step_slow(30_000_000)
        self.assertNotEqual(node.step_fast(30_000_000).decision.state, GateState.ACTIVE)

        # New post-withdraw vision sample at t=40 ms allows legitimate recovery
        node.ingest_vision(VisionSample(40_000_000, 40_000_000, stair_score=0.9, valid=True, evidence_id="v40"))
        node.ingest_telemetry(self._make_telemetry(5, 40_000_000), t_arrival_ns=40_000_000)
        plan_fresh = node.step_slow(40_000_000)
        self.assertEqual(int(plan_fresh.evidence_time_ns), 40_000_000)
        self.assertEqual(node.step_fast(40_000_000).decision.state, GateState.ACTIVE)

    def test_bug6_future_arriving_vision_sample_not_consumed_early(self) -> None:
        """Regression #6: VisionSample validates t_sample_ns <= t_arrival_ns and never leaks early."""
        with self.assertRaises(ValueError):
            VisionSample(t_sample_ns=100_000_000, t_arrival_ns=50_000_000, stair_score=0.9)

        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        # Sampled at 10 ms but arrives at 100 ms
        node.ingest_vision(VisionSample(t_sample_ns=10_000_000, t_arrival_ns=100_000_000, stair_score=0.95, valid=True))
        inp_early = node._latest_inputs(10_000_000)
        self.assertFalse(inp_early["vision_valid"])
        self.assertEqual(inp_early["vision_stair_score"], 0.0)

        inp_ready = node._latest_inputs(100_000_000)
        self.assertTrue(inp_ready["vision_valid"])
        self.assertAlmostEqual(inp_ready["vision_stair_score"], 0.95)

    def test_bug7_decoder_or_policy_error_hard_cuts_zero_estop(self) -> None:
        """Regression #7: NaN phase / policy exception latches fault and publishes zero ESTOP."""
        class _FlakyPolicy:
            def __init__(self) -> None:
                self.inject_nan = False

            def slow(self, inputs, t_now):
                c = np.zeros((2, 4, 2, 4))
                c[..., 0] = 0.8
                c[..., 1] = 8.0
                return {"p_prepare": 0.9, "p_applicable": 0.9, "candidates": c}

            def fast(self, inputs, t_now):
                phase = np.array([float("nan"), 0.5]) if self.inject_nan else np.array([0.2, 0.7])
                return {"confirm": True, "lead": 0, "phase": phase}

        pol = _FlakyPolicy()
        node = ExoILDualRateNode(policy=pol, session_id=11, mock_mode=True)
        self._sync_zero_offset(node, 0)
        node.ingest_telemetry(self._make_telemetry(1, 10_000_000), t_arrival_ns=10_000_000)
        node.ingest_vision(VisionSample(10_000_000, 10_000_000, stair_score=0.9, valid=True, evidence_id="v1"))
        node.step_slow(10_000_000)
        out1 = node.step_fast(10_000_000)
        self.assertEqual(out1.decision.state, GateState.ACTIVE)

        # Next tick raises inside decoder due to NaN phase -> MUST hard-cut to zero ESTOP
        pol.inject_nan = True
        node.ingest_telemetry(self._make_telemetry(2, 20_000_000), t_arrival_ns=20_000_000)
        out2 = node.step_fast(20_000_000)
        self.assertEqual(out2.decision.state, GateState.FAULT)
        self.assertTrue(node.safety.fault_latched)
        self.assertEqual(out2.mcu_frame.mode, McuMode.ESTOP)
        self.assertEqual(out2.mcu_frame.left_torque_nm, 0.0)
        self.assertEqual(out2.mcu_frame.right_torque_nm, 0.0)

    def test_bug8_ros_byte_array_serialization_roundtrip_and_corruption(self) -> None:
        """Regression #8: ROS byte-array helper handles int lists and single-byte bytes cleanly."""
        class _DummyMsg:
            def __init__(self, data) -> None:
                self.data = data

        tel = self._make_telemetry(1, 10_000_000)
        raw = tel.pack()
        self.assertEqual(ros_msg_to_bytes(bytes_to_ros_data(raw)), raw)
        self.assertEqual(ros_msg_to_bytes([bytes([b]) for b in raw]), raw)

        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        # UInt8MultiArray style (list[int])
        self.assertTrue(node._on_ros_telemetry(_DummyMsg(bytes_to_ros_data(raw))))
        # ByteMultiArray style (list[bytes])
        tel2 = self._make_telemetry(2, 20_000_000)
        self.assertTrue(node._on_ros_telemetry(_DummyMsg([bytes([b]) for b in tel2.pack()])))
        # Structured vision message in both representations (list[int] and list[bytes])
        vis_raw1 = encode_vision_payload(10_000_000, "frame_1", 0.5, clock_domain="virtual", t_arrival_ns=10_000_000)
        vis_raw2 = encode_vision_payload(20_000_000, "frame_2", 0.6, clock_domain="virtual", t_arrival_ns=20_000_000)
        self.assertTrue(node._on_ros_vision(_DummyMsg(bytes_to_ros_data(vis_raw1))))
        self.assertTrue(node._on_ros_vision(_DummyMsg([bytes([b]) for b in vis_raw2])))
        # Corrupted telemetry, raw untrusted vision bytes, and empty vision are handled gracefully without raising
        self.assertFalse(node._on_ros_telemetry(_DummyMsg([0, 1, 2, 3])))
        self.assertFalse(node._on_ros_vision(_DummyMsg([128])))
        self.assertFalse(node._on_ros_vision(_DummyMsg([])))
        self.assertEqual(node.corrupted_packet_count, 3)

        # Slow plan IPC payload roundtrip
        plan = node.step_slow(20_000_000)
        encoded = encode_slow_plan_payload(plan, {"p_prepare": 0.8, "p_applicable": 0.9})
        decoded_plan, decoded_slow = decode_slow_plan_payload(encoded)
        self.assertEqual(decoded_plan.plan_id, plan.plan_id)
        self.assertEqual(int(decoded_plan.evidence_time_ns), int(plan.evidence_time_ns))
        self.assertAlmostEqual(decoded_slow["p_prepare"], 0.8)

    def test_bug9_ros2_bridge_cli_entrypoint(self) -> None:
        """Regression #9: python -m exo_il.adapters.ros2_bridge has a real runnable CLI entrypoint."""
        # Dry-run works for fast, slow, and dual modes
        self.assertEqual(ros2_bridge_main(["--loop", "fast", "--dry-run"]), 0)
        self.assertEqual(ros2_bridge_main(["--loop", "slow", "--dry-run"]), 0)
        # Mock --once executes cleanly
        self.assertEqual(ros2_bridge_main(["--loop", "dual", "--mock", "--once"]), 0)
        self.assertEqual(ros2_bridge_main(["--loop", "fast", "--mock", "--max-ticks", "2"]), 0)
        # Without rclpy and without --mock, must exit non-zero (never silently exit 0)
        from exo_il.adapters.ros2_bridge import ROS2_AVAILABLE
        if not ROS2_AVAILABLE:
            self.assertNotEqual(ros2_bridge_main(["--loop", "fast"]), 0)

    def test_r2_1_out_of_order_estop_and_withdraw_latched_without_imu_renewal_or_post_reset_replay(self) -> None:
        """Round 2 Regression #1: out-of-order ESTOP/withdraw edges latch safely without renewing IMU or re-latching post-reset."""
        imu = np.zeros((2, 6), dtype=np.float32)
        imu[:, 0] = [2.5, 1.5]

        # Part A: Out-of-order EDGE_ESTOP_RISING (seq=2 arriving after seq=3)
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        self._sync_zero_offset(node, 0)
        self.assertTrue(node.ingest_telemetry(self._make_telemetry(1, 10_000_000), t_arrival_ns=10_000_000))
        node.ingest_vision(VisionSample(10_000_000, 10_000_000, stair_score=0.9, valid=True, evidence_id="v1"))
        node.step_slow(10_000_000)
        out1 = node.step_fast(10_000_000)
        self.assertEqual(out1.decision.state, GateState.ACTIVE)
        self.assertEqual(out1.mcu_frame.mode, McuMode.TORQUE)

        # Normal seq=3 arrives before late seq=2 carrying EDGE_ESTOP_RISING
        self.assertTrue(node.ingest_telemetry(self._make_telemetry(3, 20_000_000), t_arrival_ns=20_000_000))
        self.assertEqual(node._last_telemetry_seq, 3)
        imu_ts_seq3 = node._last_imu_ns
        self.assertIsNotNone(imu_ts_seq3)
        self.assertLessEqual(imu_ts_seq3, 20_000_000)

        late_estop = McuTelemetryFrame(
            session_id=11, sequence=2, mcu_time_ns=15_000_000, imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE, handheld_edges=EDGE_ESTOP_RISING,
        )
        # Rejected as out-of-order (returns False), does NOT renew _last_imu_ns or change _last_telemetry_seq,
        # but MUST latch _estop_latched!
        self.assertFalse(node.ingest_telemetry(late_estop, t_arrival_ns=25_000_000))
        self.assertEqual(node._last_telemetry_seq, 3)
        self.assertEqual(node._last_imu_ns, imu_ts_seq3)
        self.assertTrue(node.estop_latched)

        out2 = node.step_fast(25_000_000)
        self.assertEqual(out2.decision.state, GateState.FAULT)
        self.assertEqual(out2.mcu_frame.mode, McuMode.ESTOP)
        self.assertEqual(out2.mcu_frame.left_torque_nm, 0.0)
        self.assertEqual(out2.mcu_frame.right_torque_nm, 0.0)

        # Explicit reset at seq=5 sets _reset_seq_watermark=5; replaying pre-reset seq=2 MUST NOT re-latch
        self.assertTrue(node.ingest_telemetry(self._make_telemetry(5, 30_000_000), t_arrival_ns=30_000_000))
        out_reset = node.step_fast(30_000_000, reset_fault=True)
        self.assertFalse(node.estop_latched)
        self.assertEqual(out_reset.decision.state, GateState.WITHDRAW)
        self.assertFalse(node.ingest_telemetry(late_estop, t_arrival_ns=35_000_000))
        self.assertFalse(node.estop_latched)

        # Part B: Out-of-order EDGE_WITHDRAW_RISING (seq=2 arriving after seq=3)
        node_w = ExoILDualRateNode(session_id=11, mock_mode=True)
        self._sync_zero_offset(node_w, 0)
        self.assertTrue(node_w.ingest_telemetry(self._make_telemetry(1, 10_000_000), t_arrival_ns=10_000_000))
        node_w.ingest_vision(VisionSample(10_000_000, 10_000_000, stair_score=0.9, valid=True, evidence_id="v1"))
        node_w.step_slow(10_000_000)
        self.assertEqual(node_w.step_fast(10_000_000).decision.state, GateState.ACTIVE)
        self.assertTrue(node_w.ingest_telemetry(self._make_telemetry(3, 20_000_000), t_arrival_ns=20_000_000))
        imu_ts_w = node_w._last_imu_ns
        late_withdraw = McuTelemetryFrame(
            session_id=11, sequence=2, mcu_time_ns=15_000_000, imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE, handheld_edges=EDGE_WITHDRAW_RISING,
        )
        self.assertFalse(node_w.ingest_telemetry(late_withdraw, t_arrival_ns=25_000_000))
        self.assertEqual(node_w._last_imu_ns, imu_ts_w)
        self.assertEqual(node_w.step_fast(25_000_000).decision.state, GateState.WITHDRAW)

    def test_r2_2_wrong_session_preserves_anti_replay_watermarks_and_switch_session(self) -> None:
        """Round 2 Regression #2: wrong session_id must NOT clear anti-replay watermarks or clock sync."""
        node = ExoILDualRateNode(session_id=1, mock_mode=True)
        self._sync_zero_offset(node, 0)
        imu = np.zeros((2, 6), dtype=np.float32)
        imu[:, 0] = [2.5, 1.5]
        pkt_s1 = McuTelemetryFrame(
            session_id=1, sequence=100, mcu_time_ns=100_000_000, imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE, status_flags=TEL_FLAG_IMU_VALID,
        )
        self.assertTrue(node.ingest_telemetry(pkt_s1, t_arrival_ns=100_000_000))
        self.assertEqual(node._last_telemetry_seq, 100)
        self.assertEqual(node._last_telemetry_mcu_time_ns, 100_000_000)
        imu_ts_s1 = node._last_imu_ns
        self.assertIsNotNone(imu_ts_s1)
        self.assertLessEqual(imu_ts_s1, 100_000_000)
        self.assertTrue(node.clock_synced)

        # Foreign session_id=2 packet arrives -> rejected, current session watermarks stay intact
        pkt_s2 = McuTelemetryFrame(
            session_id=2, sequence=1, mcu_time_ns=110_000_000, imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE, status_flags=TEL_FLAG_IMU_VALID,
        )
        self.assertFalse(node.ingest_telemetry(pkt_s2, t_arrival_ns=110_000_000))
        self.assertEqual(node._last_telemetry_seq, 100)
        self.assertEqual(node._last_telemetry_mcu_time_ns, 100_000_000)
        self.assertEqual(node._last_imu_ns, imu_ts_s1)
        self.assertTrue(node.clock_synced)

        # Replay original session 1 packet at 300 ms -> MUST STILL be rejected; IMU remains timed out
        self.assertFalse(node.ingest_telemetry(pkt_s1, t_arrival_ns=300_000_000))
        self.assertEqual(node._last_imu_ns, imu_ts_s1)
        self.assertFalse(node._latest_inputs(300_000_000)["imu_valid"])

        # Explicit switch_session(2) clears prior session state and accepts session 2
        node.switch_session(2)
        self.assertEqual(node.session_id, 2)
        self.assertIsNone(node._last_telemetry_seq)
        self.assertFalse(node.clock_synced)
        self._sync_zero_offset(node, 300_000_000)
        self.assertTrue(node.ingest_telemetry(pkt_s2, t_arrival_ns=310_000_000))

    def test_r2_3_unsynced_estop_accepted_by_mcu_validator_and_revokes_torque(self) -> None:
        """Round 2 Regression #3: ESTOP with valid_until_ns=0 is accepted by McuCommandValidator and revokes torque."""
        validator = McuCommandValidator(expected_session_id=11, watchdog_timeout_ns=50_000_000)
        torque_cmd = McuCommandFrame(
            session_id=11, sequence=1, valid_until_ns=150_000_000,
            mode=McuMode.TORQUE, left_torque_nm=2.0, right_torque_nm=2.0,
        )
        res_t = validator.validate(torque_cmd.pack(), now_ns=100_000_000)
        self.assertTrue(res_t.accepted)
        self.assertTrue(validator.execution_valid(100_000_000))

        # Node loses clock sync and emits ESTOP with valid_until_ns=0
        estop_cmd = McuCommandFrame(
            session_id=11, sequence=2, valid_until_ns=0,
            mode=McuMode.ESTOP, left_torque_nm=0.0, right_torque_nm=0.0,
            flags=CMD_FLAG_ESTOP,
        )
        res_e = validator.validate(estop_cmd.pack(), now_ns=110_000_000)
        self.assertTrue(res_e.accepted)
        self.assertEqual(validator.active_frame, estop_cmd)
        self.assertEqual(validator.active_valid_until_ns, 0)
        self.assertFalse(validator.execution_valid(110_000_000))

        # ESTOP still enforces session_id, sequence freshness, and CRC
        dup_e = validator.validate(estop_cmd.pack(), now_ns=115_000_000)
        self.assertFalse(dup_e.accepted)
        self.assertEqual(dup_e.reason, "duplicate_sequence")
        wrong_sess_e = McuCommandFrame(
            session_id=99, sequence=3, valid_until_ns=0,
            mode=McuMode.ESTOP, left_torque_nm=0.0, right_torque_nm=0.0,
        )
        self.assertFalse(validator.validate(wrong_sess_e.pack(), now_ns=120_000_000).accepted)

    def test_r2_4_mcu_fault_latched_reset_handshake_breaks_deadlock(self) -> None:
        """Round 2 Regression #4: TEL_FLAG_FAULT_LATCHED with physical ESTOP released allows reset handshake."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        self._sync_zero_offset(node, 0)
        imu = np.zeros((2, 6), dtype=np.float32)
        imu[:, 0] = [2.5, 1.5]

        # Telemetry has ONLY TEL_FLAG_FAULT_LATCHED (physical ESTOP released, no rising edge)
        latched_tel = McuTelemetryFrame(
            session_id=11, sequence=1, mcu_time_ns=10_000_000, imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
            handheld_edges=0,
            status_flags=TEL_FLAG_IMU_VALID | TEL_FLAG_FAULT_LATCHED,
        )
        ctrl = latched_tel.to_controller_inputs(t_arrival_ns=10_000_000)
        self.assertFalse(ctrl["physical_estop"])
        self.assertFalse(ctrl["edge_estop_rising"])
        self.assertTrue(ctrl["mcu_fault_latched"])

        self.assertTrue(node.ingest_telemetry(latched_tel, t_arrival_ns=10_000_000))
        out_fault = node.step_fast(10_000_000)
        self.assertEqual(out_fault.decision.state, GateState.FAULT)
        self.assertEqual(out_fault.mcu_frame.mode, McuMode.ESTOP)

        # Explicit reset_fault=True while physical ESTOP is released MUST emit zero-torque STANDBY + CMD_FLAG_RESET_FAULT
        out_reset = node.step_fast(20_000_000, reset_fault=True)
        self.assertFalse(node.estop_latched)
        self.assertEqual(out_reset.mcu_frame.mode, McuMode.STANDBY)
        self.assertTrue(bool(out_reset.mcu_frame.flags & CMD_FLAG_RESET_FAULT))
        self.assertFalse(bool(out_reset.mcu_frame.flags & CMD_FLAG_ESTOP))
        self.assertEqual(out_reset.mcu_frame.left_torque_nm, 0.0)
        self.assertEqual(out_reset.mcu_frame.right_torque_nm, 0.0)

        # If physical ESTOP IS still pressed, reset_fault=True MUST be blocked
        phys_estop_tel = self._make_telemetry(2, 30_000_000, estop=True)
        self.assertTrue(node.ingest_telemetry(phys_estop_tel, t_arrival_ns=30_000_000))
        out_blocked = node.step_fast(30_000_000, reset_fault=True)
        self.assertEqual(out_blocked.decision.state, GateState.FAULT)
        self.assertEqual(out_blocked.mcu_frame.mode, McuMode.ESTOP)
        self.assertFalse(bool(out_blocked.mcu_frame.flags & CMD_FLAG_RESET_FAULT))

    def test_r2_5_ros_vision_requires_structured_payload_and_deduplicates_replays(self) -> None:
        """Round 2 Regression #5: _on_ros_vision rejects raw bytes & replayed frames, never fabricating t_sample_ns."""
        class _DummyMsg:
            def __init__(self, data) -> None:
                self.data = data

        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        self._sync_zero_offset(node, 0)

        # Raw untrusted byte [255] MUST be rejected
        self.assertFalse(node._on_ros_vision(_DummyMsg([255]), t_arrival_ns=0))
        self.assertEqual(len(node.vision_queue), 0)
        self.assertEqual(node.corrupted_packet_count, 1)

        # Structured vision payload before withdraw
        vis_old = encode_vision_payload(0, "frame_0", 0.95, clock_domain="virtual", t_arrival_ns=0)
        self.assertTrue(node._on_ros_vision(_DummyMsg(bytes_to_ros_data(vis_old)), t_arrival_ns=0))
        self.assertTrue(node.ingest_telemetry(self._make_telemetry(1, 0), t_arrival_ns=0))
        node.step_slow(0)
        self.assertEqual(node.step_fast(0).decision.state, GateState.ACTIVE)

        # Withdraw at t=10 ms
        imu = np.zeros((2, 6), dtype=np.float32)
        imu[:, 0] = [2.5, 1.5]
        w_tel = McuTelemetryFrame(
            session_id=11, sequence=2, mcu_time_ns=10_000_000, imu=imu,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE | HANDHELD_WITHDRAW,
        )
        self.assertTrue(node.ingest_telemetry(w_tel, t_arrival_ns=10_000_000))
        self.assertEqual(node.step_fast(10_000_000).decision.state, GateState.WITHDRAW)

        # Replaying the exact same structured vision message after withdraw MUST be rejected as duplicate
        self.assertFalse(node._on_ros_vision(_DummyMsg(bytes_to_ros_data(vis_old)), t_arrival_ns=20_000_000))
        self.assertGreaterEqual(node.rejected_vision_count, 1)
        self.assertTrue(node.ingest_telemetry(self._make_telemetry(3, 20_000_000), t_arrival_ns=20_000_000))
        node.step_slow(20_000_000)
        self.assertNotEqual(node.step_fast(20_000_000).decision.state, GateState.ACTIVE)

        # Untrusted external clock domain MUST be rejected
        bad_domain = encode_vision_payload(25_000_000, "frame_bad_dom", 0.95, clock_domain="glasses_unmapped", t_arrival_ns=25_000_000)
        self.assertFalse(node._on_ros_vision(_DummyMsg(bytes_to_ros_data(bad_domain)), t_arrival_ns=25_000_000))

        # Genuine new post-withdraw frame allows legitimate recovery
        vis_new = encode_vision_payload(30_000_000, "frame_1", 0.95, clock_domain="virtual", t_arrival_ns=30_000_000)
        self.assertTrue(node._on_ros_vision(_DummyMsg(bytes_to_ros_data(vis_new)), t_arrival_ns=30_000_000))
        self.assertTrue(node.ingest_telemetry(self._make_telemetry(4, 30_000_000), t_arrival_ns=30_000_000))
        node.step_slow(30_000_000)
        self.assertEqual(node.step_fast(30_000_000).decision.state, GateState.ACTIVE)

    def test_r2_7_delayed_first_telemetry_cannot_sync_clock_or_enable_torque(self) -> None:
        """Round 2 Regression #7: 1-second delayed first telemetry keeps clock_synced=False and forbids TORQUE."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        # First telemetry sampled at mcu_time=0 arrives 1 second late at Pi t=1_000_000_000
        self.assertTrue(node.ingest_telemetry(self._make_telemetry(1, 0), t_arrival_ns=1_000_000_000))
        self.assertFalse(node.clock_synced)
        self.assertIsNone(node._last_imu_ns)
        self.assertFalse(node._latest_inputs(1_000_000_000)["imu_valid"])

        node.ingest_vision(VisionSample(1_000_000_000, 1_000_000_000, stair_score=0.95, valid=True, evidence_id="v1"))
        node.step_slow(1_000_000_000)
        out = node.step_fast(1_000_000_000)
        self.assertNotEqual(out.mcu_frame.mode, McuMode.TORQUE)
        self.assertEqual(out.mcu_frame.left_torque_nm, 0.0)
        self.assertEqual(out.mcu_frame.right_torque_nm, 0.0)

        # Excessive RTT (> max_rtt_ns) is rejected
        self.assertFalse(node.update_clock_sync_rtt(1_000_000_000, 1_000_000_000, 1_000_000_000, 1_100_000_000))
        self.assertFalse(node.clock_synced)

        # Bounded RTT establishes trusted sync; delayed packet is then rejected as stale, fresh packet enables TORQUE
        self.assertTrue(node.update_clock_sync_rtt(1_010_000_000, 1_010_000_000, 1_010_000_000, 1_011_000_000))
        self.assertTrue(node.clock_synced)
        self.assertTrue(node.ingest_telemetry(self._make_telemetry(2, 1_010_000_000), t_arrival_ns=1_011_000_000))
        self.assertTrue(node._latest_inputs(1_011_000_000)["imu_valid"])

    def test_r2_8_step_slow_exception_latches_fault_and_publishes_zero_estop(self) -> None:
        """Round 2 Regression #8: step_slow() exception must latch fault, invalidate plans, and publish zero ESTOP."""
        class _ExplodingSlowPolicy:
            def __init__(self) -> None:
                self.explode = False

            def slow(self, inputs, t_now):
                if self.explode:
                    raise ValueError("simulated slow model failure")
                c = np.zeros((2, 4, 2, 4))
                c[..., 0] = 0.8
                c[..., 1] = 8.0
                return {"p_prepare": 0.9, "p_applicable": 0.9, "candidates": c}

            def fast(self, inputs, t_now):
                return {"confirm": True, "lead": 0, "phase": np.array([0.2, 0.7])}

        pol = _ExplodingSlowPolicy()
        node = ExoILDualRateNode(policy=pol, session_id=11, mock_mode=True)
        self._sync_zero_offset(node, 0)
        node.ingest_telemetry(self._make_telemetry(1, 10_000_000), t_arrival_ns=10_000_000)
        node.ingest_vision(VisionSample(10_000_000, 10_000_000, stair_score=0.9, valid=True, evidence_id="v1"))
        self.assertIsNotNone(node.step_slow(10_000_000))
        node.step_fast(10_000_000)
        node.ingest_telemetry(self._make_telemetry(2, 20_000_000), t_arrival_ns=20_000_000)
        out2 = node.step_fast(20_000_000)
        self.assertEqual(out2.mcu_frame.mode, McuMode.TORQUE)
        self.assertTrue(abs(out2.mcu_frame.left_torque_nm) > 0.0 or abs(out2.mcu_frame.right_torque_nm) > 0.0)

        # Trigger ValueError in policy.slow() -> MUST NOT escape, MUST latch ESTOP & enqueue zero ESTOP frame
        pol.explode = True
        plan_res = node.step_slow(30_000_000)
        self.assertIsNone(plan_res)
        self.assertTrue(node.estop_latched)
        self.assertEqual(node.fsm.state, GateState.FAULT)
        self.assertIsNone(node._plan)
        latest_cmd = node.command_queue.latest()
        self.assertIsNotNone(latest_cmd)
        self.assertEqual(latest_cmd.mode, McuMode.ESTOP)
        self.assertEqual(latest_cmd.left_torque_nm, 0.0)
        self.assertEqual(latest_cmd.right_torque_nm, 0.0)

        # Split-process mode: fast node receiving slow-fault notification latches fault & enqueues ESTOP
        class _DummyMsg:
            def __init__(self, data) -> None:
                self.data = data

        fast_node = ExoILDualRateNode(session_id=11, mock_mode=True, loop_mode="fast")
        fault_raw = encode_slow_fault_payload(20_000_000, "ValueError")
        self.assertTrue(fast_node._on_ros_slow_plan(_DummyMsg(bytes_to_ros_data(fault_raw))))
        self.assertTrue(fast_node.estop_latched)
        self.assertEqual(fast_node.fsm.state, GateState.FAULT)
        self.assertEqual(fast_node.command_queue.latest().mode, McuMode.ESTOP)

    def test_r2_9_slow_plan_int64_overflow_handled_without_crash(self) -> None:
        """Round 2 Regression #9: int64 overflow in slow plan JSON returns False and increments corrupted_packet_count."""
        import json

        class _DummyMsg:
            def __init__(self, data) -> None:
                self.data = data

        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        bad_payload = json.dumps({
            "plan_id": "overflow_plan",
            "t_anchor": 2**63,
            "t_ready": 2**63,
            "t_expire": 2**63 + 100,
            "control_times_ns": [2**63, 2**63 + 1, 2**63 + 2, 2**63 + 3],
            "candidates": np.zeros((2, 4, 2, 4)).tolist(),
            "evidence_id": "e1",
            "clock_domain": "virtual",
            "evidence_time_ns": 2**63,
            "p_prepare": 0.9,
            "p_applicable": 0.9,
        }).encode("utf-8")

        with self.assertRaises(ProtocolError):
            decode_slow_plan_payload(bad_payload)

        before = node.corrupted_packet_count
        self.assertFalse(node._on_ros_slow_plan(_DummyMsg(bytes_to_ros_data(bad_payload))))
        self.assertEqual(node.corrupted_packet_count, before + 1)

    def test_r3_1_clock_sync_error_bound_and_drift_in_imu_watchdog(self) -> None:
        """Round 3 Regression #1: clock sync error bound + drift MUST be included in IMU age."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        # Asymmetric RTT = 20 ms -> offset_est = +10 ms, error_bound = 10 ms
        self.assertTrue(node.update_clock_sync_rtt(0, 0, 0, 20_000_000))

        # seq=1: sampled at 80 ms, arrives at 100 ms (conservative lower bound <= 80 ms, age ~ 20 ms <= 50 ms)
        imu_active = np.zeros((2, 6), dtype=np.float32)
        imu_active[:, 0] = [2.5, 1.5]
        tel1 = McuTelemetryFrame(
            session_id=11,
            sequence=1,
            mcu_time_ns=80_000_000,
            imu=imu_active,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
            handheld_edges=0,
            status_flags=TEL_FLAG_IMU_VALID,
        )
        self.assertTrue(node.ingest_telemetry(tel1, t_arrival_ns=100_000_000))
        node.ingest_vision(
            VisionSample(100_000_000, 100_000_000, stair_score=0.9, valid=True, evidence_id="v1")
        )
        self.assertIsNotNone(node.step_slow(100_000_000))
        node.step_fast(100_000_000)

        # seq=2: sampled at 100 ms, arrives at 159 ms -> true age 59 ms > 50 ms imu_timeout_ns!
        # Point estimate alone would say 110 ms (age 49 ms), but conservative lower bound is <= 100 ms (age >= 59 ms).
        tel2 = McuTelemetryFrame(
            session_id=11,
            sequence=2,
            mcu_time_ns=100_000_000,
            imu=imu_active,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
            handheld_edges=0,
            status_flags=TEL_FLAG_IMU_VALID,
        )
        self.assertTrue(node.ingest_telemetry(tel2, t_arrival_ns=159_000_000))
        node.ingest_vision(
            VisionSample(159_000_000, 159_000_000, stair_score=0.9, valid=True, evidence_id="v2")
        )
        self.assertIsNotNone(node.step_slow(159_000_000))
        inputs_159 = node._latest_inputs(159_000_000)
        self.assertFalse(inputs_159["imu_valid"])
        out2 = node.step_fast(159_000_000)
        self.assertNotEqual(out2.mcu_frame.mode, McuMode.TORQUE)
        self.assertEqual(out2.torque_command.reason, "imu_timeout")

        # After huge elapsed time without resync (drift exceeds max_runtime_error_bound_ns), clock_ok becomes False
        far_future = 100_000_000_000  # 100 s later -> 200 ppm * 100 s = 20 ms drift > 15 ms runtime bound
        deadline, clock_ok = node._compute_mcu_deadline(far_future)
        self.assertFalse(clock_ok)
        self.assertEqual(deadline, 0)

    def test_r3_2_reset_awaiting_ack_does_not_relatch_cached_fault(self) -> None:
        """Round 3 Regression #2: awaiting MCU reset ack holds zero STANDBY and completes on fresh ack."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        self._sync_zero_offset(node, 0)
        imu_active = np.zeros((2, 6), dtype=np.float32)
        imu_active[:, 0] = [2.5, 1.5]

        # 10 ms: MCU telemetry reports TEL_FLAG_FAULT_LATCHED with physical ESTOP released
        tel_latched = McuTelemetryFrame(
            session_id=11,
            sequence=1,
            mcu_time_ns=10_000_000,
            imu=imu_active,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
            status_flags=TEL_FLAG_IMU_VALID | TEL_FLAG_FAULT_LATCHED,
        )
        self.assertTrue(node.ingest_telemetry(tel_latched, t_arrival_ns=10_000_000))
        out10 = node.step_fast(10_000_000)
        self.assertEqual(out10.mcu_frame.mode, McuMode.ESTOP)
        self.assertTrue(node.estop_latched)

        # 20 ms: Explicit reset_fault=True -> STANDBY + CMD_FLAG_RESET_FAULT, enters awaiting-ack state
        out20 = node.step_fast(20_000_000, reset_fault=True)
        self.assertEqual(out20.mcu_frame.mode, McuMode.STANDBY)
        self.assertTrue(bool(out20.mcu_frame.flags & CMD_FLAG_RESET_FAULT))
        self.assertFalse(bool(out20.mcu_frame.flags & CMD_FLAG_ESTOP))
        self.assertEqual(out20.mcu_frame.left_torque_nm, 0.0)
        self.assertFalse(node.estop_latched)

        # 30 ms: MCU ack has NOT arrived yet (cached telemetry still has TEL_FLAG_FAULT_LATCHED)
        # MUST remain in zero-torque STANDBY + RESET_FAULT, NOT re-latch ESTOP!
        out30 = node.step_fast(30_000_000)
        self.assertEqual(out30.mcu_frame.mode, McuMode.STANDBY)
        self.assertTrue(bool(out30.mcu_frame.flags & CMD_FLAG_RESET_FAULT))
        self.assertFalse(node.estop_latched)
        self.assertEqual(out30.mcu_frame.left_torque_nm, 0.0)

        # 40 ms: Fresh telemetry arrives with seq=2 and MCU fault latch cleared -> reset completes!
        tel_clear = self._make_telemetry(2, 40_000_000)
        self.assertTrue(node.ingest_telemetry(tel_clear, t_arrival_ns=40_000_000))
        out40 = node.step_fast(40_000_000)
        self.assertNotEqual(out40.mcu_frame.mode, McuMode.ESTOP)
        self.assertFalse(bool(out40.mcu_frame.flags & CMD_FLAG_RESET_FAULT))
        self.assertFalse(node.estop_latched)

        # Verify timeout fallback: if MCU never acks within reset_ack_timeout_ns, re-latches ESTOP
        tel_latched2 = McuTelemetryFrame(
            session_id=11,
            sequence=3,
            mcu_time_ns=50_000_000,
            imu=imu_active,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
            status_flags=TEL_FLAG_IMU_VALID | TEL_FLAG_FAULT_LATCHED,
        )
        node.ingest_telemetry(tel_latched2, t_arrival_ns=50_000_000)
        node.step_fast(50_000_000)
        node.step_fast(60_000_000, reset_fault=True)
        out_timeout = node.step_fast(60_000_000 + node.reset_ack_timeout_ns + 10_000_000)
        self.assertEqual(out_timeout.mcu_frame.mode, McuMode.ESTOP)
        self.assertTrue(node.estop_latched)

    def test_r4_1_multi_rtt_no_slope_extrapolation_and_trusted_sync_drift(self) -> None:
        """Round 4 Regression #1: multiple asymmetric RTT syncs cannot extrapolate fake slope; trusted sync grows drift."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        # First asymmetric RTT (20 ms), second zero-RTT at 10 s
        self.assertTrue(node.update_clock_sync_rtt(0, 20_000_000, 20_000_000, 20_000_000))
        self.assertTrue(
            node.update_clock_sync_rtt(
                10_000_000_000, 10_000_000_000, 10_000_000_000, 10_000_000_000
            )
        )
        # At 20 s and 20.01 s, send telemetry sampled 55 ms earlier (> 50 ms imu_timeout_ns)
        t1 = 20_000_000_000
        t2 = 20_010_000_000
        self.assertTrue(node.ingest_telemetry(self._make_telemetry(1, t1 - 55_000_000), t_arrival_ns=t1))
        node.ingest_vision(VisionSample(t1, t1, stair_score=0.9, valid=True, evidence_id="v1"))
        node.step_slow(t1)
        node.step_fast(t1)

        self.assertTrue(node.ingest_telemetry(self._make_telemetry(2, t2 - 55_000_000), t_arrival_ns=t2))
        node.ingest_vision(VisionSample(t2, t2, stair_score=0.9, valid=True, evidence_id="v2"))
        node.step_slow(t2)
        self.assertFalse(node._latest_inputs(t2)["imu_valid"])
        out2 = node.step_fast(t2)
        self.assertNotEqual(out2.mcu_frame.mode, McuMode.TORQUE)
        self.assertEqual(out2.torque_command.reason, "imu_timeout")

        # set_trusted_clock_sync(0) without explicit sync_time_pi_ns MUST still grow drift over 100 s
        node_trusted = ExoILDualRateNode(session_id=11, mock_mode=True)
        self.assertTrue(node_trusted.set_trusted_clock_sync(0))
        self.assertIsNone(node_trusted._clock_sync.effective_error_bound_ns(100_000_000_000))

    def test_r4_2_late_reset_ack_after_deadline_latches_timeout_estop(self) -> None:
        """Round 4 Regression #2: telemetry ack arriving after reset_ack_deadline_ns cannot bypass timeout ESTOP."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        self.assertTrue(node.update_clock_sync_rtt(0, 0, 0, 0))
        imu_active = np.zeros((2, 6), dtype=np.float32)
        imu_active[:, 0] = [2.5, 1.5]
        tel_fault = McuTelemetryFrame(
            session_id=11,
            sequence=1,
            mcu_time_ns=10_000_000,
            imu=imu_active,
            encoder_pos_rad=np.zeros(2, dtype=np.float32),
            encoder_vel_rad_s=np.zeros(2, dtype=np.float32),
            measured_torque_nm=np.zeros(2, dtype=np.float32),
            handheld_state=HANDHELD_ENABLE,
            status_flags=TEL_FLAG_IMU_VALID | TEL_FLAG_FAULT_LATCHED,
        )
        node.ingest_telemetry(tel_fault, t_arrival_ns=10_000_000)
        node.step_fast(10_000_000)
        node.step_fast(20_000_000, reset_fault=True)  # deadline = 220 ms
        for ms in range(30, 221, 10):
            node.step_fast(ms * 1_000_000)
        # Late ack at 225 ms (> 220 ms deadline) MUST latch timeout ESTOP
        node.ingest_telemetry(self._make_telemetry(2, 225_000_000), t_arrival_ns=225_000_000)
        self.assertTrue(node.estop_latched)
        out230 = node.step_fast(230_000_000)
        self.assertEqual(out230.mcu_frame.mode, McuMode.ESTOP)
        self.assertTrue(node.estop_latched)

    def test_r5_1_pre_sync_sample_and_future_deadline_drift_bounds(self) -> None:
        """Round 5 Regression #1 & #2: propagate drift to pre-sync sample timestamps and future command deadlines."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        # MCU runs 200 ppm slower than Pi
        mcu = lambda t: t * 9998 // 10000

        for seq, now in enumerate((1_000_000_000, 1_010_000_000), 1):
            self.assertTrue(node.update_clock_sync_rtt(now, mcu(now), mcu(now), now))
            sample = now - 50_005_000  # true age 50.005 ms > 50 ms imu_timeout_ns
            self.assertTrue(
                node.ingest_telemetry(self._make_telemetry(seq, mcu(sample)), t_arrival_ns=now)
            )
            node.ingest_vision(VisionSample(now, now, stair_score=0.9, valid=True, evidence_id=str(seq)))
            node.step_slow(now)
            out = node.step_fast(now)
            # Conservative age MUST exceed 50 ms timeout and block TORQUE
            eff_imu = node._effective_imu_sample_ns(now)
            self.assertIsNotNone(eff_imu)
            self.assertGreater(now - eff_imu, node.config.imu_timeout_ns)
            self.assertFalse(node._latest_inputs(now)["imu_valid"])
            self.assertNotEqual(out.mcu_frame.mode, McuMode.TORQUE)

            # Command deadline at pi_deadline MUST not exceed true MCU time at (now + command_horizon_ns)
            deadline, clock_ok = node._compute_mcu_deadline(now)
            self.assertTrue(clock_ok)
            self.assertLessEqual(deadline, mcu(now + node.command_horizon_ns))

    def test_r6_1_nonzero_anchor_error_propagated_into_inverse_interval(self) -> None:
        """Round 6 Regression #1: non-zero anchor error bound is jointly propagated through inverse drift interval."""
        node = ExoILDualRateNode(session_id=11, mock_mode=True)
        mcu = lambda t: 1_010_000_000 + (t - 1_000_000_000) * 9998 // 10000

        for seq, now in enumerate((1_000_000_000, 1_010_000_000), 1):
            # MCU 200 ppm slower; sync offset error equals declared 10 ms anchor error bound
            self.assertTrue(
                node.set_trusted_clock_sync(now - mcu(now) + 10_000_000, 10_000_000, now)
            )
            sample = now - 50_001_000  # true age 50.001 ms > 50 ms imu_timeout_ns
            self.assertTrue(
                node.ingest_telemetry(self._make_telemetry(seq, mcu(sample)), t_arrival_ns=now)
            )
            node.ingest_vision(VisionSample(now, now, stair_score=0.9, valid=True, evidence_id=str(seq)))
            node.step_slow(now)
            out = node.step_fast(now)
            eff_imu = node._effective_imu_sample_ns(now)
            self.assertIsNotNone(eff_imu)
            self.assertGreater(now - eff_imu, node.config.imu_timeout_ns)
            self.assertFalse(node._latest_inputs(now)["imu_valid"])
            self.assertNotEqual(out.mcu_frame.mode, McuMode.TORQUE)


class TestRokidBenchAsync(unittest.TestCase):
    def test_mock_benchmark_passing_and_dropout_stats(self) -> None:
        fast_client = MockRokidGlassesClient(
            latencies_ms=(2.0, 4.0, 6.0),
            payload_bytes=8192,
            simulate_sleep=True,
        )
        cfg = RokidBenchConfig(
            num_frames=6,
            timeout_s=0.5,
            min_sustained_fps=10.0,
            max_age_p95_ms=100.0,
            max_dropout_rate=0.05,
        )
        report = asyncio.run(benchmark_rokid_client(fast_client, cfg))
        self.assertEqual(report.total_requests, 6)
        self.assertEqual(report.succeeded, 6)
        self.assertEqual(report.failed, 0)
        self.assertEqual(report.dropout_rate, 0.0)
        self.assertGreater(report.sustained_fps, 10.0)
        self.assertIsNotNone(report.age_p50_ms)
        self.assertIsNotNone(report.age_p95_ms)
        self.assertIsNotNone(report.age_p99_ms)
        self.assertLessEqual(report.age_p50_ms, report.age_p95_ms)
        self.assertLessEqual(report.age_p95_ms, report.age_p99_ms)
        self.assertEqual(report.mean_bytes, 8192.0)
        self.assertTrue(report.meets_slow_loop_budget)

        # Dropout scenario fails budget
        flaky_client = MockRokidGlassesClient(
            latencies_ms=(2.0,),
            fail_indices={1, 3},
            simulate_sleep=False,
        )
        flaky_report = asyncio.run(benchmark_rokid_client(flaky_client, cfg))
        self.assertEqual(flaky_report.succeeded, 4)
        self.assertEqual(flaky_report.failed, 2)
        self.assertAlmostEqual(flaky_report.dropout_rate, 2 / 6, places=5)
        self.assertFalse(flaky_report.meets_slow_loop_budget)


class TestRpi5DeploymentScripts(unittest.TestCase):
    def test_scripts_unix_lf_executable_and_bash_syntax(self) -> None:
        script_names = [
            "setup_rpi5_ubuntu24_ros2.sh",
            "configure_rpi5_rt_isolation.sh",
        ]
        for name in script_names:
            path = SCRIPTS_DIR / name
            self.assertTrue(path.is_file(), f"missing script: {path}")
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"{name} contains CRLF line endings")
            self.assertTrue(os.access(path, os.X_OK), f"{name} is not executable")
            res = subprocess.run(
                ["bash", "-n", str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"bash -n failed for {name}: {res.stderr}")

    def test_rt_isolation_default_dry_run(self) -> None:
        script = SCRIPTS_DIR / "configure_rpi5_rt_isolation.sh"
        res = subprocess.run(
            ["bash", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("DRY-RUN", res.stdout)
        self.assertIn("isolcpus=3", res.stdout)
        self.assertIn("irqaffinity=0", res.stdout)
        self.assertIn("taskset -c 3", res.stdout)
        self.assertIn("chrt -f 80", res.stdout)

    def test_bug20_user_default_venv_and_spaces_in_venv_path(self) -> None:
        """Regression #20: --user updates default VENV_DIR and spaces in --venv are systemd-quoted."""
        script = SCRIPTS_DIR / "configure_rpi5_rt_isolation.sh"
        res_user = subprocess.run(
            ["bash", str(script), "--user", "different_user"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_user.returncode, 0, res_user.stderr)
        self.assertIn("User=different_user", res_user.stdout)
        self.assertIn("/home/different_user/.venvs/exo_il/bin/python", res_user.stdout)

        res_space = subprocess.run(
            ["bash", str(script), "--user", "different_user", "--venv", "/opt/my exo venv"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_space.returncode, 0, res_space.stderr)
        self.assertIn('"/opt/my exo venv/bin/python"', res_space.stdout)

    def test_bug21_conflicting_cmdline_params_fail_unless_replace_conflicts(self) -> None:
        """Regression #21: conflicting cmdline values fail unless --replace-conflicts is passed."""
        script = SCRIPTS_DIR / "configure_rpi5_rt_isolation.sh"
        with tempfile.TemporaryDirectory() as tmp:
            cmdline = Path(tmp) / "cmdline.txt"
            cmdline.write_text(
                "console=serial0,115200 isolcpus=2 nohz_full=2 rcu_nocbs=2 irqaffinity=0-3 rootwait\n",
                encoding="utf-8",
            )
            res_fail = subprocess.run(
                ["bash", str(script), "--cmdline", str(cmdline)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_fail.returncode, 0)
            self.assertIn("isolcpus", res_fail.stderr)
            self.assertIn("--replace-conflicts", res_fail.stderr)

            res_replace = subprocess.run(
                ["bash", str(script), "--cmdline", str(cmdline), "--replace-conflicts"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_replace.returncode, 0, res_replace.stderr)
            self.assertIn("isolcpus=3", res_replace.stdout)
            self.assertIn("nohz_full=3", res_replace.stdout)
            self.assertIn("rcu_nocbs=3", res_replace.stdout)
            self.assertIn("irqaffinity=0", res_replace.stdout)
            self.assertIn("Replaced parameters:", res_replace.stdout)


if __name__ == "__main__":
    unittest.main()
