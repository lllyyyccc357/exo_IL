#!/usr/bin/env python3
"""Joystick to atomic dual torque setpoint. No CAN access in this node."""

from __future__ import annotations

from typing import Any

import math
import time
import signal

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState, Joy
    from std_msgs.msg import Float64, String
except ImportError as exc:
    _ROS_IMPORT_ERROR = exc
    rclpy = None

    class Node:
        """Reject node construction when the optional ROS runtime is absent."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Initialize configuration and owned resources."""
            raise RuntimeError(
                "ROS 2 is required; source ROS_SETUP before starting nodes"
            ) from _ROS_IMPORT_ERROR

    class ExternalShutdownException(Exception):
        """Fallback exception for importing offline helpers."""


# Preserve existing offline helper imports.
from exo_hardware.motor.torque_logic import (
    finite_positive,
    map_stick_to_torque,
)
from exo_hardware.motor.torque_logic import slew_limit

__all__ = ["StickToTorque", "map_stick_to_torque", "slew_limit", "main"]


class StickToTorque(Node):
    """Map the two axes from one Joy sample; invalidate both on input loss."""

    def __init__(self, parameter_overrides: list[Any] | None = None) -> None:
        """Initialize configuration and owned resources."""
        super().__init__(
            "stick_to_torque", parameter_overrides=parameter_overrides
        )
        defaults = {
            "joy_topic": "/joy",
            "command_topic": "/exo/torque_command",
            "left_y_index": 1,
            "right_y_index": 4,
            "max_torque_nm": 10.0,
            "initial_max_torque_nm": 10.0,
            "min_max_torque_nm": 0.5,
            "torque_step_nm": 0.5,
            "increase_button": 0,
            "decrease_button": 1,
            "deadzone": 0.10,
            "invert_left": False,
            "invert_right": False,
            "command_hz": 50.0,
            "input_timeout_s": 0.2,
            "deadman_button": -1,
        }
        for name, value in defaults.items():
            self.declare_parameter(
                name, value, ParameterDescriptor(read_only=True)
            )
        self.p = {name: self.get_parameter(name).value for name in defaults}
        for name in (
            "max_torque_nm",
            "min_max_torque_nm",
            "torque_step_nm",
            "command_hz",
            "input_timeout_s",
        ):
            finite_positive(name, self.p[name])
        if self.p["min_max_torque_nm"] > self.p["max_torque_nm"]:
            raise ValueError("min_max_torque_nm exceeds max_torque_nm")
        if not self.p["min_max_torque_nm"] <= self.p["initial_max_torque_nm"]:
            raise ValueError(
                "initial_max_torque_nm must be above the configured minimum"
            )
        if (
            self.p["increase_button"] < 0
            or self.p["decrease_button"] < 0
            or self.p["increase_button"] == self.p["decrease_button"]
        ):
            raise ValueError(
                "A/B button indices must be distinct and nonnegative"
            )
        if self.p["deadman_button"] in (
            self.p["increase_button"],
            self.p["decrease_button"],
        ):
            raise ValueError(
                "deadman_button cannot also adjust the torque limit"
            )
        if self.p["max_torque_nm"] > 17:
            raise ValueError("max_torque_nm exceeds RS01 range")
        if self.p["left_y_index"] < 0 or self.p["right_y_index"] < 0:
            raise ValueError("axis indices must be nonnegative")
        if self.p["left_y_index"] == self.p["right_y_index"]:
            raise ValueError("left and right axes must be distinct")
        if self.p["deadman_button"] < -1:
            raise ValueError("deadman_button must be -1 or nonnegative")
        map_stick_to_torque(0.0, self.p["max_torque_nm"], self.p["deadzone"])
        self.values = None
        self.received = None
        self.source_stamp = None
        self.reason = "waiting_for_joy"
        self.last_status = None
        self.current_max_torque_nm = float(
            min(self.p["initial_max_torque_nm"], self.p["max_torque_nm"])
        )
        self._adjust_buttons = (False, False)
        self.command_pub = self.create_publisher(
            JointState, self.p["command_topic"], 1
        )
        self.status_pub = self.create_publisher(
            String, "/exo/joystick/status", 1
        )
        self.max_torque_pub = self.create_publisher(
            Float64, "/exo/joystick/max_torque_nm", 1
        )
        self.torque_ceiling_pub = self.create_publisher(
            Float64, "/exo/joystick/torque_ceiling_nm", 1
        )
        self.axes_pub = [
            self.create_publisher(Float64, f"/exo/{s}_stick_y", 1)
            for s in ("left", "right")
        ]
        self.create_subscription(
            Joy, self.p["joy_topic"], self._on_joy, qos_profile_sensor_data
        )
        self.create_timer(1 / self.p["command_hz"], self._tick)
        self.get_logger().info(
            "Joystick mapping only; motor CAN runs in torque_driver"
        )

    def _on_joy(self, msg: Any) -> None:
        """Validate a fresh joystick sample and process button edges."""
        self.values = None
        self.reason = "invalid_joy"
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if stamp <= 0 or not -0.05 <= age <= self.p["input_timeout_s"]:
            self.reason = "stale_joy_stamp"
            return
        indices = (self.p["left_y_index"], self.p["right_y_index"])
        if max(indices) >= len(msg.axes):
            return
        values = [float(msg.axes[i]) for i in indices]
        if not all(math.isfinite(v) and abs(v) <= 1.001 for v in values):
            return
        button = self.p["deadman_button"]
        if button >= 0 and (
            button >= len(msg.buttons) or not msg.buttons[button]
        ):
            self.reason = "deadman_released"
            return
        increase = (
            bool(msg.buttons[self.p["increase_button"]])
            if self.p["increase_button"] < len(msg.buttons)
            else False
        )
        decrease = (
            bool(msg.buttons[self.p["decrease_button"]])
            if self.p["decrease_button"] < len(msg.buttons)
            else False
        )
        if increase and not self._adjust_buttons[0] and not decrease:
            self.current_max_torque_nm = min(
                self.p["max_torque_nm"],
                round(
                    self.current_max_torque_nm + self.p["torque_step_nm"], 6
                ),
            )
        elif decrease and not self._adjust_buttons[1] and not increase:
            self.current_max_torque_nm = max(
                self.p["min_max_torque_nm"],
                round(
                    self.current_max_torque_nm - self.p["torque_step_nm"], 6
                ),
            )
        self._adjust_buttons = (increase, decrease)
        self.values = values
        self.received = time.monotonic()
        self.source_stamp = msg.header.stamp
        self.reason = "active"

    def _tick(self) -> None:
        """Process current input and publish the next control update."""
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        valid = self.values is not None and self.received is not None
        if (
            valid
            and time.monotonic() - self.received > self.p["input_timeout_s"]
        ):
            valid = False
            self.reason = "joy_timeout"
        if valid:
            msg.header.stamp = self.source_stamp
            msg.name = ["left_motor", "right_motor"]
            msg.effort = [
                map_stick_to_torque(
                    v,
                    self.current_max_torque_nm,
                    self.p["deadzone"],
                    self.p[f"invert_{s}"],
                )
                for v, s in zip(self.values, ("left", "right"))
            ]
        # Empty names/effort are an explicit invalidation, not a fresh neutral
        # sample.
        self.command_pub.publish(msg)
        for pub, value in zip(
            self.axes_pub, self.values if valid else (0.0, 0.0)
        ):
            pub.publish(Float64(data=float(value)))
        if self.reason != self.last_status:
            self.get_logger().info(self.reason)
            self.last_status = self.reason
        self.status_pub.publish(String(data=self.reason))
        self.max_torque_pub.publish(Float64(data=self.current_max_torque_nm))
        self.torque_ceiling_pub.publish(
            Float64(data=float(self.p["max_torque_nm"]))
        )


def main(args: list[str] | None = None) -> None:
    """Run the ROS node until shutdown."""
    if rclpy is None:
        raise RuntimeError(
            "ROS 2 runtime is required to run this node"
        ) from _ROS_IMPORT_ERROR
    rclpy.init(args=args)
    node = None
    try:
        node = StickToTorque()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Finish CAN stop/close even if launch forwards a second Ctrl-C.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
