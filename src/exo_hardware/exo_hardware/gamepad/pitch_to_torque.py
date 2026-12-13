#!/usr/bin/env python3
"""Display a pitch-based torque command without connecting to motors."""

from __future__ import annotations

from typing import Any

import math
import sys
import time
from dataclasses import dataclass

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import Float32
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


def apply_deadzone(error_deg: float, deadzone_deg: float) -> float:
    """Remove a symmetric deadzone from a pitch error."""
    if not math.isfinite(deadzone_deg):
        raise ValueError("deadzone_deg must be finite")
    if not math.isfinite(error_deg):
        return 0.0
    if abs(error_deg) <= deadzone_deg:
        return 0.0
    return math.copysign(abs(error_deg) - deadzone_deg, error_deg)


def calculate_target_torque(
    error_deg: float,
    deadzone_deg: float,
    gain_nm_per_deg: float,
    max_torque_nm: float,
    invert_pitch: bool = False,
) -> float:
    """Map pitch error in degrees to a limited target torque in Nm."""
    if not all(
        math.isfinite(v)
        for v in (deadzone_deg, gain_nm_per_deg, max_torque_nm)
    ):
        raise ValueError("mapping parameters must be finite")
    if not math.isfinite(error_deg):
        return 0.0
    if invert_pitch:
        error_deg = -error_deg
    effective_error = apply_deadzone(error_deg, deadzone_deg)
    torque = effective_error * gain_nm_per_deg
    return max(-max_torque_nm, min(max_torque_nm, torque))


def _as_bool(value: object) -> bool:
    """As bool."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


@dataclass
class PitchState:
    """Latest filtered pitch and calculated command."""

    raw_pitch: float | None = None
    filtered_pitch: float | None = None
    error_deg: float = 0.0
    target_torque_nm: float = 0.0
    last_update: float = 0.0


class PitchToTorque(Node):
    """Subscribe to pitch and print a simulated torque command."""

    def __init__(self) -> None:
        """Initialize configuration and owned resources."""
        super().__init__("pitch_to_torque")

        self.declare_parameter("pitch_topic", "/mti670/pitch")
        self.declare_parameter("auto_calibrate", True)
        self.declare_parameter("calibration_seconds", 2.0)
        self.declare_parameter("pitch_zero", 0.0)
        self.declare_parameter("deadzone_deg", 5.0)
        self.declare_parameter("gain_nm_per_deg", 0.02)
        self.declare_parameter("max_torque_nm", 0.5)
        self.declare_parameter("max_torque_rate_nm_s", 2.0)
        self.declare_parameter("invert_pitch", False)
        self.declare_parameter("filter_alpha", 0.2)
        self.declare_parameter("input_timeout_s", 0.2)
        self.declare_parameter("print_hz", 2.0)

        for name in (
            "calibration_seconds", "pitch_zero", "deadzone_deg",
            "gain_nm_per_deg", "max_torque_nm", "max_torque_rate_nm_s",
            "filter_alpha", "input_timeout_s", "print_hz",
        ):
            if not math.isfinite(float(self.get_parameter(name).value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= float(self.get_parameter("filter_alpha").value) <= 1.0:
            raise ValueError("filter_alpha must be in 0..1")

        pitch_topic = str(self.get_parameter("pitch_topic").value)
        self.auto_calibrate = _as_bool(
            self.get_parameter("auto_calibrate").value
        )
        self.calibration_seconds = max(
            float(self.get_parameter("calibration_seconds").value), 0.0
        )
        self.pitch_zero = float(self.get_parameter("pitch_zero").value)
        self.deadzone_deg = max(
            float(self.get_parameter("deadzone_deg").value), 0.0
        )
        self.gain_nm_per_deg = float(
            self.get_parameter("gain_nm_per_deg").value
        )
        self.max_torque_nm = max(
            float(self.get_parameter("max_torque_nm").value), 0.0
        )
        self.max_torque_rate_nm_s = max(
            float(self.get_parameter("max_torque_rate_nm_s").value), 0.0
        )
        self.invert_pitch = _as_bool(self.get_parameter("invert_pitch").value)
        self.filter_alpha = min(
            max(float(self.get_parameter("filter_alpha").value), 0.0), 1.0
        )
        self.input_timeout_s = max(
            float(self.get_parameter("input_timeout_s").value), 0.0
        )
        print_hz = max(float(self.get_parameter("print_hz").value), 1.0)

        self.state = PitchState()
        self._calibration_started = time.monotonic()
        self._calibration_values: list[float] = []
        self._calibrated = not self.auto_calibrate
        self._last_torque_time = time.monotonic()
        self._last_rendered_line = ""
        self._stdout_is_tty = sys.stdout.isatty()

        self.create_subscription(
            Float32,
            pitch_topic,
            self._on_pitch,
            qos_profile_sensor_data,
        )
        self.create_timer(1.0 / print_hz, self._render)
        self.get_logger().info(
            f"Listening on {pitch_topic}; terminal-only torque test"
        )
        self.get_logger().info(
            "No CAN interface is opened and no motor command is sent."
        )

    def _on_pitch(self, msg: Float32) -> None:
        """On pitch."""
        pitch = float(msg.data)
        if not math.isfinite(pitch):
            return

        now = time.monotonic()
        if self.state.filtered_pitch is None:
            filtered_pitch = pitch
        else:
            filtered_pitch = (
                self.filter_alpha * pitch
                + (1.0 - self.filter_alpha) * self.state.filtered_pitch
            )

        self.state.raw_pitch = pitch
        self.state.filtered_pitch = filtered_pitch
        self.state.last_update = now

        if not self._calibrated:
            self._calibration_values.append(filtered_pitch)
            elapsed = now - self._calibration_started
            if elapsed < self.calibration_seconds:
                self.state.target_torque_nm = 0.0
                return
            if self._calibration_values:
                self.pitch_zero = sum(self._calibration_values) / len(
                    self._calibration_values
                )
            self._calibrated = True
            self.get_logger().info(
                f"Pitch zero calibrated: {self.pitch_zero:.3f} deg"
            )

        self._update_torque(now)

    def _update_torque(self, now: float) -> None:
        """Update torque."""
        if self.state.filtered_pitch is None:
            return

        error = self.state.filtered_pitch - self.pitch_zero
        desired = calculate_target_torque(
            error,
            self.deadzone_deg,
            self.gain_nm_per_deg,
            self.max_torque_nm,
            self.invert_pitch,
        )
        elapsed = max(now - self._last_torque_time, 0.0)
        if self.max_torque_rate_nm_s > 0.0:
            max_step = self.max_torque_rate_nm_s * elapsed
            lower = self.state.target_torque_nm - max_step
            upper = self.state.target_torque_nm + max_step
            desired = max(lower, min(upper, desired))

        self.state.error_deg = error
        self.state.target_torque_nm = desired
        self._last_torque_time = now

    def _render(self) -> None:
        """Render."""
        now = time.monotonic()
        if self.state.filtered_pitch is None:
            line = "pitch: waiting for /mti670/pitch ..."
        elif not self._calibrated:
            elapsed = now - self._calibration_started
            remaining = max(self.calibration_seconds - elapsed, 0.0)
            line = (
                f"calibrating hand-flat zero: {remaining:.1f}s "
                f"pitch={self.state.filtered_pitch:+7.2f} deg "
                "target_torque=+0.00 Nm"
            )
        else:
            stale = now - self.state.last_update > self.input_timeout_s
            torque = 0.0 if stale else self.state.target_torque_nm
            status = "STALE -> ZERO" if stale else "ACTIVE"
            line = (
                f"{status}  pitch={self.state.filtered_pitch:+7.2f} deg "
                f"error={self.state.error_deg:+7.2f} deg "
                f"target_torque={torque:+6.3f} Nm"
            )

        if self._stdout_is_tty:
            sys.stdout.write("\r\033[K" + line)
            sys.stdout.flush()
        else:
            print(line, flush=True)
        self._last_rendered_line = line

    def destroy_node(self) -> bool:
        """Release owned resources before destroying the ROS node."""
        if self._stdout_is_tty and self._last_rendered_line:
            sys.stdout.write("\n")
            sys.stdout.flush()
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    """Run the ROS node until shutdown."""
    if rclpy is None:
        raise RuntimeError(
            "ROS 2 runtime is required to run this node"
        ) from _ROS_IMPORT_ERROR
    rclpy.init(args=args)
    node = None
    try:
        node = PitchToTorque()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
