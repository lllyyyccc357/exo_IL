"""Regression coverage for the independent safety audits."""
from _support import FakeBus, FakeNode, Message, node_runtime
from types import SimpleNamespace
import math
import unittest
from unittest.mock import Mock, patch

from exo_hardware.can.slcan import SlcanAdapter, SlcanCanAdapter
from exo_hardware.can.usb_can import UsbCanAdapter
from exo_hardware.motor import rs01_protocol as protocol
from exo_hardware.motor import torque_driver as driver
from exo_hardware.gamepad import pitch_to_torque as pitch
from exo_hardware.gamepad import joy_axes_bridge as bridge
from exo_hardware.recorder import headless_recorder as recorder


class SerialSafetyTests(unittest.TestCase):
    def serial_context(self, ser):
        return patch.dict("sys.modules", {"serial": SimpleNamespace(Serial=Mock(return_value=ser))})

    def test_open_write_timeout_and_idempotence(self):
        for cls in (SlcanAdapter, UsbCanAdapter):
            for timeout in (0.05, 0.12):
                with self.subTest(cls=cls, timeout=timeout):
                    ser = Mock()
                    ser.write.side_effect = len
                    adapter = cls("/unused", write_timeout=timeout)
                    with self.serial_context(ser), patch("time.sleep"):
                        import serial
                        adapter.open()
                        adapter.open()
                        serial.Serial.assert_called_once_with(
                            "/unused", adapter.baudrate, timeout=0.05,
                            write_timeout=timeout,
                        )
                        self.assertIs(adapter._ser, ser)
                        adapter.close()
                    ser.close.assert_called_once()
                    self.assertIsNone(adapter._ser)

    def test_invalid_write_timeout(self):
        for cls in (SlcanAdapter, UsbCanAdapter):
            for value in (math.nan, math.inf, -math.inf, 0, -1):
                with self.subTest(cls=cls, value=value), self.assertRaises(ValueError):
                    cls("/unused", write_timeout=value)

    def test_open_failure_closes_local_serial_and_can_retry(self):
        for cls in (SlcanAdapter, UsbCanAdapter):
            stages = ("reset", "short_write", "timeout", "second_reset") if cls is SlcanAdapter else ("reset",)
            for stage in stages:
                with self.subTest(cls=cls, stage=stage):
                    ser = Mock()
                    ser.write.side_effect = len
                    if stage == "reset":
                        ser.reset_input_buffer.side_effect = OSError("reset")
                    elif stage == "second_reset":
                        ser.reset_input_buffer.side_effect = [None, OSError("reset")]
                    elif stage == "short_write":
                        ser.write.side_effect = lambda data: len(data) - 1
                    else:
                        ser.write.side_effect = TimeoutError("write")
                    adapter = cls("/unused")
                    with self.serial_context(ser), patch("time.sleep"):
                        with self.assertRaises(OSError):
                            adapter.open()
                        self.assertIsNone(adapter._ser)
                        ser.close.assert_called_once()
                        ser.reset_input_buffer.side_effect = None
                        ser.write.side_effect = len
                        adapter.open()
                        adapter.close()

    def test_send_rejects_partial_and_timeout(self):
        for cls in (SlcanAdapter, UsbCanAdapter):
            for failure in (lambda data: len(data) - 1, TimeoutError("write")):
                with self.subTest(cls=cls, failure=failure):
                    adapter = cls("/unused")
                    adapter._ser = Mock()
                    adapter._ser.write.side_effect = failure
                    with self.assertRaises(OSError):
                        adapter.send(protocol.CanFrame(1, b"12345678"))

    def test_close_clears_handle_even_on_write_or_close_failure(self):
        for cls in (SlcanAdapter, UsbCanAdapter):
            for close_fails in (False, True):
                adapter = cls("/unused")
                ser = adapter._ser = Mock()
                ser.write.side_effect = TimeoutError("write")
                if close_fails:
                    ser.close.side_effect = OSError("close")
                if cls is SlcanAdapter or close_fails:
                    with self.assertRaises(OSError):
                        adapter.close()
                else:
                    adapter.close()
                ser.close.assert_called_once()
                self.assertIsNone(adapter._ser)
                adapter.close()
                ser.close.assert_called_once()

    def test_continuous_noise_and_frames_have_bounded_reads(self):
        for payload in (b"x", b"t1230\r"):
            adapter = SlcanCanAdapter("/unused")
            ser = adapter.transport._ser = Mock(in_waiting=1000000)
            ser.read.side_effect = lambda size: (payload * (size // len(payload) + 1))[:size]
            for _ in range(4):
                ser.read.reset_mock()
                frames = adapter.read_available()
                self.assertLessEqual(sum(c.args[0] for c in ser.read.call_args_list), 4096)
                self.assertLessEqual(len(adapter._pending), 8192)
                if payload != b"x":
                    self.assertTrue(frames)
        adapter.transport._ser.read.return_value = b""
        adapter.transport._ser.read.side_effect = None
        self.assertEqual(adapter.transport.read_available(), b"")

    def test_strict_slcan_unsigned_hex_lengths_and_suffix(self):
        invalid = (
            b"t-010", b"T-00000010", b"t 010", b"T 00000010",
            b"t1231  ", b"t1231-1", b"t1239" + b"00" * 9,
            b"t1232AA", b"t1231AAJUNK", b"T000001231AAJUNK",
            b"t1231AA123", b"t1231AA12345", b"t1231AA12 4",
            b"t8000", b"T200000000", b"t123Z", b"t1231\xff\xff",
        )
        for line in invalid:
            with self.subTest(line=line):
                self.assertEqual(SlcanAdapter.parse_lines(line), [])
        for prefix in (b"t123", b"T00000123"):
            for suffix in (b"", b"aB09"):
                self.assertEqual(
                    SlcanAdapter.parse_lines(prefix + b"2aBcd" + suffix),
                    [protocol.CanFrame(0x123, b"\xab\xcd")],
                )


class ControlSafetyTests(unittest.TestCase):
    def test_driver_hardware_ceiling_before_opening_bus(self):
        with node_runtime(driver), patch.object(driver, "SocketCanAdapter") as bus:
            for value in (10.01, 17, math.nan, math.inf, -1):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    driver.TorqueDriver({"torque_limit_nm": value})
            bus.assert_not_called()
        with node_runtime(driver), patch.object(driver, "SocketCanAdapter", FakeBus):
            node = driver.TorqueDriver()
            self.assertEqual(node.guard.limit, 10.0)
            self.assertFalse(node.p["auto_enable"])
            node.destroy_node()

    def test_float_parameter_rejects_all_nonfinite_values(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                protocol.frame_write_param_f32(1, 0x7016, value)

    def test_watchdogs_use_time_after_receive(self):
        for expired in ("command", "feedback"):
            with self.subTest(expired=expired), node_runtime(driver), patch.object(
                driver, "SocketCanAdapter", FakeBus
            ):
                node = driver.TorqueDriver({"auto_enable": True})
                node.p["dry_run"] = False
                node.feedback_times = {1: 10, 2: 10}
                node.guard.update([0, 0], 10)
                node.guard.step(10, 0.02)
                node.guard.update([0.2, 0.2], 10)
                node.hw_enabled = True
                node.last_tick = 10
                now = [10]
                def delayed_read():
                    now[0] = 11
                    if expired == "feedback":
                        node.guard.update([0.2, 0.2], 11)
                    else:
                        node.feedback_times = {1: 11, 2: 11}
                    return []
                node.bus.read_available = delayed_read
                with patch.object(node, "_clock", side_effect=lambda: now[0]), patch.object(
                    node, "_send_torque"
                ) as send:
                    node._tick()
                send.assert_not_called()
                self.assertFalse(node.hw_enabled)
                self.assertEqual(node.guard.fault, expired + "_timeout")
                self.assertEqual(node.last_tick, 11)
                self.assertEqual(sum(f.can_id >> 24 == 4 for f in node.bus.sent), 2)

    def test_pitch_nonfinite_error_is_zero_and_parameters_rejected(self):
        for value in (math.nan, math.inf, -math.inf):
            self.assertEqual(pitch.apply_deadzone(value, 5), 0)
            self.assertEqual(pitch.calculate_target_torque(value, 5, 0.02, 0.5), 0)
            with self.assertRaises(ValueError):
                pitch.apply_deadzone(1, value)
            for index in range(3):
                params = [5, 0.02, 0.5]
                params[index] = value
                with self.assertRaises(ValueError):
                    pitch.calculate_target_torque(1, *params)

    def test_pitch_all_numeric_configuration_validated(self):
        names = (
            "calibration_seconds", "pitch_zero", "deadzone_deg",
            "gain_nm_per_deg", "max_torque_nm", "max_torque_rate_nm_s",
            "filter_alpha", "input_timeout_s", "print_hz",
        )
        with node_runtime(pitch):
            for name in names:
                for value in (math.nan, math.inf, -math.inf):
                    with self.subTest(name=name, value=value), patch.object(
                        pitch.Node, "get_parameter",
                        lambda self, key: SimpleNamespace(value=value if key == name else self.parameters[key])
                    ), self.assertRaises(ValueError):
                        pitch.PitchToTorque()
            for value in (-0.1, 1.1, 0, 1):
                with patch.object(
                    pitch.Node, "get_parameter",
                    lambda self, key: SimpleNamespace(value=value if key == "filter_alpha" else self.parameters[key])
                ):
                    if value in (0, 1):
                        self.assertEqual(pitch.PitchToTorque().filter_alpha, value)
                    else:
                        with self.assertRaises(ValueError):
                            pitch.PitchToTorque()

    def test_bridge_negative_indices_and_nonfinite_axes(self):
        with node_runtime(bridge):
            for name in ("left_y_index", "right_y_index"):
                with patch.object(
                    bridge.Node, "get_parameter",
                    lambda self, key: SimpleNamespace(value=-1 if key == name else self.parameters[key])
                ), self.assertRaises(ValueError):
                    bridge.JoyAxesBridge()
            node = bridge.JoyAxesBridge()
            for value in (math.nan, math.inf, -math.inf):
                node._on_joy(Message(axes=[0, value, 0, value]))
                self.assertEqual(node.pub_ly.messages[-1].data, 0)
                self.assertEqual(node.pub_ry.messages[-1].data, 0)
            for indices in ((-1, -2), (4, 5)):
                node.left_idx, node.right_idx = indices
                node._on_joy(Message(axes=[0.8]))
                self.assertEqual(node.pub_ly.messages[-1].data, 0)
                self.assertEqual(node.pub_ry.messages[-1].data, 0)


class RecorderSafetyTests(unittest.TestCase):
    def test_all_streams_close_before_errors_reported(self):
        with node_runtime(recorder), patch.object(recorder.Node, "destroy_node", return_value=True) as destroy:
            node = object.__new__(recorder.HeadlessRecorder)
            sinks = [Mock() for _ in range(6)]
            node.control, node.angles, node.joints, node.motor_status = sinks[:4]
            node.imu_sinks = dict(enumerate(sinks[4:]))
            sinks[0].close.side_effect = OSError("first")
            sinks[4].close.side_effect = RuntimeError("imu")
            logger = Mock()
            def report(message):
                for sink in sinks:
                    sink.close.assert_called_once()
                self.assertIn("first", message)
                self.assertIn("imu", message)
            logger.error.side_effect = report
            node.get_logger = lambda: logger
            self.assertTrue(node.destroy_node())
            logger.error.assert_called_once()
            destroy.assert_called_once()

    def test_main_always_shuts_down_on_construction_spin_and_destroy_errors(self):
        for stage in ("construct", "spin", "destroy", "interrupt"):
            ros = Mock()
            ros.ok.return_value = True
            node = Mock()
            constructor = Mock(return_value=node)
            if stage == "construct":
                constructor.side_effect = RuntimeError("construct")
            elif stage == "spin":
                ros.spin.side_effect = RuntimeError("spin")
            elif stage == "destroy":
                node.destroy_node.side_effect = RuntimeError("destroy")
            else:
                ros.spin.side_effect = KeyboardInterrupt()
            with self.subTest(stage=stage), patch.object(recorder, "rclpy", ros), patch.object(
                recorder, "HeadlessRecorder", constructor
            ), patch.object(recorder.signal, "signal"):
                if stage == "interrupt":
                    recorder.main()
                else:
                    with self.assertRaises(RuntimeError):
                        recorder.main()
            ros.shutdown.assert_called_once()
            if stage != "construct":
                node.destroy_node.assert_called_once()

    def test_partial_init_failure_closes_opened_csv_and_destroys_node(self):
        first = Mock()
        ros = Mock()
        ros.ok.return_value = True
        with node_runtime(recorder), patch.object(recorder, "rclpy", ros), patch.object(
            recorder.Path, "exists", return_value=False
        ), patch.object(recorder.Path, "mkdir"), patch.object(
            recorder, "CsvSink", side_effect=[first, OSError("second CSV open failed")]
        ), patch.object(recorder.signal, "signal"), patch.object(
            recorder.Node, "destroy_node", return_value=True
        ) as destroy:
            with self.assertRaises(OSError):
                recorder.main()
            first.close.assert_called_once()
            destroy.assert_called_once()
            ros.shutdown.assert_called_once()
