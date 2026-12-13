#!/usr/bin/env python3
"""
Publish left/right stick Y from /joy onto ROS 2 Float64 topics.

Flydigi Dune Fox mapping:
  axes[1] = LY  (up +, down -)
  axes[3] = RY
"""

from __future__ import annotations

from typing import Any
import math

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from sensor_msgs.msg import Joy
    from std_msgs.msg import Float64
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


class JoyAxesBridge(Node):
    """Publish deadzone-filtered joystick axes on independent topics."""

    def __init__(self) -> None:
        """Initialize configuration and owned resources."""
        super().__init__("joy_axes_bridge")
        self.declare_parameter("joy_topic", "/joy")
        self.declare_parameter("left_y_topic", "/exo/left_stick_y")
        self.declare_parameter("right_y_topic", "/exo/right_stick_y")
        self.declare_parameter("left_y_index", 1)
        self.declare_parameter("right_y_index", 3)
        self.declare_parameter("deadzone", 0.05)

        joy_topic = self.get_parameter("joy_topic").value
        left_topic = self.get_parameter("left_y_topic").value
        right_topic = self.get_parameter("right_y_topic").value
        self.left_idx = int(self.get_parameter("left_y_index").value)
        self.right_idx = int(self.get_parameter("right_y_index").value)
        if self.left_idx < 0 or self.right_idx < 0:
            raise ValueError("axis indices must be nonnegative")
        self.deadzone = float(self.get_parameter("deadzone").value)

        self.pub_ly = self.create_publisher(Float64, left_topic, 10)
        self.pub_ry = self.create_publisher(Float64, right_topic, 10)
        self.create_subscription(Joy, joy_topic, self._on_joy, 10)
        self.get_logger().info(
            f"Bridging {joy_topic} → {left_topic} (idx {self.left_idx}), "
            f"{right_topic} (idx {self.right_idx})"
        )

    def _apply_deadzone(self, v: float) -> float:
        """Apply deadzone."""
        return 0.0 if not math.isfinite(v) or abs(v) < self.deadzone else v

    def _on_joy(self, msg: Joy) -> None:
        """Validate a fresh joystick sample and process button edges."""
        ly = (
            self._apply_deadzone(float(msg.axes[self.left_idx]))
            if 0 <= self.left_idx < len(msg.axes)
            else 0.0
        )
        ry = (
            self._apply_deadzone(float(msg.axes[self.right_idx]))
            if 0 <= self.right_idx < len(msg.axes)
            else 0.0
        )
        left = Float64()
        right = Float64()
        left.data = ly
        right.data = ry
        self.pub_ly.publish(left)
        self.pub_ry.publish(right)


def main(args: list[str] | None = None) -> None:
    """Run the ROS node until shutdown."""
    if rclpy is None:
        raise RuntimeError(
            "ROS 2 runtime is required to run this node"
        ) from _ROS_IMPORT_ERROR
    rclpy.init(args=args)
    node = JoyAxesBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
