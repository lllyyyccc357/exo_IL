"""Joystick mapping, button edges, stale input and pitch conversion."""

from _support import fresh_message, node_runtime, Message
import math
import unittest
from unittest.mock import patch
from exo_hardware.gamepad import stick_to_torque as stick
from exo_hardware.gamepad import joy_axes_bridge as bridge
from exo_hardware.gamepad import pitch_to_torque as pitch


class MappingTests(unittest.TestCase):
    def test_stick_direction_deadzone_and_clamp(self) -> None:
        for value, expected in ((0.5, -5), (-0.5, 5), (0.1, 0), (2, -10)):
            self.assertEqual(
                stick.map_stick_to_torque(value, 10, 0.1), expected
            )
        self.assertEqual(stick.map_stick_to_torque(1, 20), -17)
        self.assertEqual(stick.map_stick_to_torque(1, 10, invert=True), 10)
        self.assertEqual(stick.slew_limit(1, 0, 2, 0.1), 0.2)
        with self.assertRaises(ValueError):
            stick.map_stick_to_torque(math.nan, 10)

    def test_button_edges_limits_and_source_timestamp(self) -> None:
        with node_runtime(stick):
            node = stick.StickToTorque({"initial_max_torque_nm": 1.0})

            def joy(a: int = 0, b: int = 0) -> None:
                node._on_joy(
                    fresh_message(axes=[0, 0, 0, 0, -1], buttons=[a, b])
                )

            joy(1)
            self.assertEqual(node.current_max_torque_nm, 1.5)
            joy(1)
            self.assertEqual(node.current_max_torque_nm, 1.5)
            for _ in range(30):
                joy()
                joy(1)
            self.assertEqual(node.current_max_torque_nm, 10)
            for _ in range(30):
                joy()
                joy(0, 1)
            self.assertEqual(node.current_max_torque_nm, 0.5)
            node._tick()
            msg = node.command_pub.messages[-1]
            self.assertEqual(msg.effort, [0, 0.5])
            self.assertIs(msg.header.stamp, node.source_stamp)
            node.received -= 1
            node._tick()
            self.assertEqual(node.command_pub.messages[-1].effort, [])
            self.assertEqual(node.reason, "joy_timeout")

    def test_deadman_malformed_and_stale_inputs(self) -> None:
        with node_runtime(stick):
            node = stick.StickToTorque({"deadman_button": 4})
            node._on_joy(
                fresh_message(axes=[0, 1, 0, 0, 0], buttons=[0, 0, 0, 0, 1])
            )
            self.assertIsNotNone(node.values)
            node._on_joy(fresh_message(axes=[0, 1, 0, 0, 0], buttons=[0]))
            self.assertEqual(node.reason, "deadman_released")
            self.assertIsNone(node.values)
            node._on_joy(fresh_message(axes=[0]))
            self.assertIsNone(node.values)
            node._on_joy(Message(axes=[0] * 5))
            self.assertEqual(node.reason, "stale_joy_stamp")
            with self.assertRaises(ValueError):
                stick.StickToTorque({"left_y_index": -1})

    def test_axes_bridge_defaults_and_missing_axes(self) -> None:
        with node_runtime(bridge):
            node = bridge.JoyAxesBridge()
            node._on_joy(Message(axes=[0, 0.01, 0, -0.8]))
            self.assertEqual(node.pub_ly.messages[-1].data, 0)
            self.assertEqual(node.pub_ry.messages[-1].data, -0.8)
            node._on_joy(Message(axes=[]))
            self.assertEqual(node.pub_ry.messages[-1].data, 0)

    def test_pitch_deadzone_gain_limit_and_inversion(self) -> None:
        self.assertEqual(pitch.apply_deadzone(5, 5), 0)
        self.assertAlmostEqual(
            pitch.calculate_target_torque(15, 5, 0.02, 0.5), 0.2
        )
        self.assertEqual(pitch.calculate_target_torque(100, 5, 0.02, 0.5), 0.5)
        self.assertAlmostEqual(
            pitch.calculate_target_torque(15, 5, 0.02, 0.5, True), -0.2
        )

    def test_pitch_filter_calibration_slew_and_timeout(self) -> None:
        with node_runtime(pitch), patch.object(
            pitch.time, "monotonic", return_value=1
        ):
            node = pitch.PitchToTorque()
            node._on_pitch(Message(data=10))
            self.assertFalse(node._calibrated)
            with patch.object(pitch.time, "monotonic", return_value=4):
                node._on_pitch(Message(data=10))
            self.assertTrue(node._calibrated)
            self.assertEqual(node.pitch_zero, 10)
            with patch.object(pitch.time, "monotonic", return_value=4.01):
                node._on_pitch(Message(data=100))
            self.assertAlmostEqual(node.state.filtered_pitch, 28)
            self.assertAlmostEqual(node.state.target_torque_nm, 0.02)
            node._stdout_is_tty = False
            with patch.object(pitch.time, "monotonic", return_value=5), patch(
                "builtins.print"
            ) as out:
                node._render()
            self.assertIn("STALE -> ZERO", out.call_args.args[0])
