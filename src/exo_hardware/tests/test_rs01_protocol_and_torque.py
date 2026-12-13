"""RS01 golden vectors and driver interlocks with no live CAN."""

import _support
from _support import FakeBus, fresh_message, node_runtime, Message
import math
import time
import unittest
from unittest.mock import patch

from exo_hardware.motor import rs01_protocol as protocol
from exo_hardware.motor.torque_logic import TorqueGuard
from exo_hardware.motor import torque_driver as driver


class ProtocolTests(unittest.TestCase):
    def test_command_vectors(self) -> None:
        self.assertEqual(protocol.frame_enable(1).can_id, 0x0300FD01)
        self.assertEqual(
            protocol.frame_stop(2, clear_fault=True).data, b"\x01" + bytes(7)
        )
        self.assertEqual(protocol.frame_set_zero(1).data, b"\x01" + bytes(7))
        self.assertEqual(
            protocol.frame_write_param_u8(1, 0x7005, 3).data.hex(),
            "0570000003000000",
        )
        self.assertEqual(
            protocol.frame_write_param_f32(1, 0x7016, 1.0).data.hex(),
            "167000000000803f",
        )
        frame = protocol.frame_motion_control(1, 0, 0, 0, 0, 17)
        self.assertEqual(frame.can_id, 0x01FFFF01)
        self.assertEqual(frame.data.hex(), "7fff7fff00000000")
        self.assertEqual(
            protocol.frame_report_rate(1).data.hex(), "2670000003000000"
        )
        self.assertEqual(
            protocol.frame_active_report(1).data.hex(), "0102030405060100"
        )
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                protocol.frame_motion_control(1, 0, torque=value)

    def test_feedback_vectors(self) -> None:
        for kind in (2, 24):
            can_id = protocol.pack_ext_id(kind, (2 << 14) | (5 << 8) | 2, 253)
            fb = protocol.parse_feedback_frame(
                can_id, bytes.fromhex("ffff0000ffff012c")
            )
            self.assertEqual((fb.motor_id, fb.faults, fb.mode), (2, 5, 2))
            self.assertEqual(
                (fb.position, fb.velocity, fb.torque, fb.temperature_c),
                (12.57, -44, 17, 30),
            )
            self.assertIsNone(protocol.parse_feedback_frame(can_id, bytes(7)))
        self.assertIsNone(protocol.parse_feedback_frame(0, bytes(8)))


class GuardTests(unittest.TestCase):
    def test_manual_enable_neutral_hard_limit_and_slew(self) -> None:
        guard = TorqueGuard(auto_enable=False)
        guard.update([0, 0], 1)
        guard.step(1, 0.02)
        self.assertFalse(guard.armed)
        guard.request(True)
        guard.update([0.1, 0], 1)
        guard.step(1, 0.02)
        self.assertFalse(guard.armed)
        guard.update([0, 0], 1)
        guard.step(1, 0.02, feedback_ready=False)
        self.assertFalse(guard.armed)
        guard.step(1, 0.02)
        self.assertTrue(guard.armed)
        guard.update([20, -20], 1.02)
        self.assertEqual(guard.command, (0.5, -0.5))
        self.assertEqual(guard.step(1.02, 0.02), (0.04, -0.04))
        guard.request(False)
        self.assertEqual(guard.output, (0, 0))
        with self.assertRaises(ValueError):
            TorqueGuard(limit=17.01)

    def test_faults_latch_and_require_new_neutral(self) -> None:
        for failure in ("timeout", "feedback", "motor", "nan", "length"):
            with self.subTest(failure=failure):
                guard = TorqueGuard(slew=0)
                guard.update([0, 0], 1)
                guard.step(1, 0.02)
                guard.update([0.4, -0.4], 1.02)
                self.assertEqual(guard.step(1.02, 0.02), (0.4, -0.4))
                if failure == "timeout":
                    guard.step(1.5, 0.02)
                elif failure == "nan":
                    guard.update([math.nan, 0], 1.03)
                elif failure == "length":
                    guard.update([0], 1.03)
                else:
                    guard.step(
                        1.03, 0.02, failure != "feedback", failure == "motor"
                    )
                self.assertTrue(guard.fault)
                self.assertFalse(guard.armed)
                self.assertEqual(guard.output, (0, 0))
                guard.update([0, 0], 1.6)
                guard.step(1.6, 0.02)
                self.assertFalse(guard.armed)
                guard.request(True)
                guard.update([0, 0], 1.7)
                guard.step(1.7, 0.02)
                self.assertTrue(guard.armed)


class DriverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = node_runtime(driver)
        self.runtime.__enter__()
        self.bus_patch = patch.object(driver, "SocketCanAdapter", FakeBus)
        self.bus_patch.start()
        self.addCleanup(self.runtime.__exit__, None, None, None)
        self.addCleanup(self.bus_patch.stop)

    def test_real_setup_feedback_destination_and_watchdog(self) -> None:
        with patch.object(driver.time, "sleep"):
            node = driver.TorqueDriver({"dry_run": False})
        self.addCleanup(node.destroy_node)
        self.assertFalse(any(f.can_id >> 24 == 3 for f in node.bus.sent))
        self.assertEqual(
            sum(f.data[:2] == b"\x05\x70" for f in node.bus.sent), 2
        )
        node._enable_service(Message(data=True), Message())
        node._on_command(
            fresh_message(name=["left_motor", "right_motor"], effort=[0, 0])
        )
        node._tick()
        self.assertFalse(node.hw_enabled)
        payload = bytes.fromhex("7fff7fff7fff012c")
        node.bus.incoming = [
            protocol.CanFrame(protocol.pack_ext_id(2, 1, 0x12), payload)
        ]
        node._tick()
        self.assertFalse(node.feedback)
        node.bus.incoming = [
            protocol.CanFrame(protocol.pack_ext_id(2, i, 253), payload)
            for i in (1, 2)
        ]
        node._tick()
        self.assertTrue(node.hw_enabled)
        node._on_command(
            fresh_message(
                name=["left_motor", "right_motor"], effort=[0.2, 0.2]
            )
        )
        node._tick()
        left = [
            f
            for f in node.bus.sent
            if f.can_id >> 24 == 1 and f.can_id & 255 == 1
        ][-1]
        self.assertLess((left.can_id >> 8) & 65535, 32767)
        node.feedback_times[2] -= 1
        node._tick()
        self.assertEqual(node.guard.fault, "feedback_timeout")
        self.assertFalse(node.hw_enabled)

    def test_io_failure_stops_other_motor_and_fault_is_latched(self) -> None:
        node = driver.TorqueDriver({"auto_enable": True})
        self.addCleanup(node.destroy_node)
        node.guard.update([0, 0], time.monotonic())
        node._tick()
        self.assertTrue(node.hw_enabled)
        node.bus.fail_motor = 1
        node._tick()
        self.assertEqual(node.guard.fault, "can_error")
        self.assertTrue(
            any(
                f.can_id >> 24 == 4 and f.can_id & 255 == 2
                for f in node.bus.sent
            )
        )
        node.bus.fail_motor = None
        node._enable_service(Message(data=True), Message())
        node.guard.update([0, 0], time.monotonic())
        node.bus.incoming = [
            protocol.CanFrame(protocol.pack_ext_id(24, 0x101, 253), bytes(8))
        ]
        node._tick()
        self.assertEqual(node.guard.fault, "motor_fault")

    def test_stale_commands_and_disabled_never_enable(self) -> None:
        node = driver.TorqueDriver()
        self.addCleanup(node.destroy_node)
        node._on_command(
            Message(name=["left_motor", "right_motor"], effort=[0, 0])
        )
        node._tick()
        self.assertFalse(node.guard.armed)
        node._on_command(
            fresh_message(name=["left_motor", "right_motor"], effort=[0, 0])
        )
        node._tick()
        self.assertFalse(node.guard.armed)
        self.assertFalse(any(f.can_id >> 24 == 3 for f in node.bus.sent))
