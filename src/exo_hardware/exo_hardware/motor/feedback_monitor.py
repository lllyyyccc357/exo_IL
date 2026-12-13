"""Passive RS01 feedback collection: no CAN or serial writes, including shutdown.

SocketCAN must already be up. SLCAN must already stream frames at the desired
bitrate; this module deliberately sends no channel/configuration commands.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any

from exo_hardware.can.socketcan import SocketCanAdapter
from exo_hardware.can.slcan import SlcanAdapter
from exo_hardware.motor.rs01_protocol import CanFrame
from exo_hardware.motor.base import create_motor_adapter, MOTOR_PARAMETER_DEFAULTS

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import qos_profile_sensor_data
    from rcl_interfaces.msg import ParameterDescriptor
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import Vector3Stamped
    from std_msgs.msg import String, Float64
except ImportError as exc:
    _ROS_IMPORT_ERROR = exc
    rclpy = None

    class Node:
        """Fail explicitly when a node is constructed without ROS."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Require the optional ROS 2 runtime."""
            raise RuntimeError("ROS 2 is required for RS01FeedbackMonitor") from _ROS_IMPORT_ERROR

    class ExternalShutdownException(Exception):
        """Allow importing the module without ROS 2."""


class ReadOnlyCanReceiver:
    """Expose only open/read/close; never invoke a sending adapter lifecycle."""

    def __init__(self, backend: str = "socketcan", interface: str = "can0",
                 port: str = "/dev/mti670_can", accept_standard: bool = False) -> None:
        """Select an existing CAN interface or preconfigured serial stream."""
        if backend not in ("socketcan", "slcan"):
            raise ValueError("backend must be socketcan or slcan")
        self.accept_standard = accept_standard
        self.backend, self.port = backend, port
        self._socket = SocketCanAdapter(interface, accept_standard=accept_standard) if backend == "socketcan" else None
        self._serial: Any = None
        self._pending = bytearray()

    def open(self) -> None:
        """Open a receiving handle without writing CAN or serial commands."""
        if self._socket is not None:
            self._socket.open()
        elif self._serial is None:
            try:
                import serial
            except ImportError as exc:
                raise RuntimeError("pyserial is required for SLCAN reception") from exc
            self._serial = serial.Serial(self.port, 115200, timeout=0, exclusive=True)

    def read_available(self) -> list[CanFrame]:
        """Drain bounded complete extended frames, retaining a partial line."""
        if self._socket is not None:
            return self._socket.read_available()
        if self._serial is None:
            return []
        self._pending.extend(self._serial.read(min(self._serial.in_waiting, 4096)))
        frames = []
        while b"\r" in self._pending or b"\n" in self._pending:
            end = min(i for i in (self._pending.find(b"\r"), self._pending.find(b"\n")) if i >= 0)
            line = bytes(self._pending[:end])
            del self._pending[:end + 1]
            if line.startswith(b"T") or (self.accept_standard and line.startswith(b"t")):
                frames.extend(SlcanAdapter.parse_lines(line))
        if len(self._pending) > 8192:
            self._pending.clear()
        return frames

    def close(self) -> None:
        """Release handles without transmitting even a channel-close command."""
        if self._socket is not None:
            self._socket.close()
        serial_handle, self._serial = self._serial, None
        self._pending.clear()
        if serial_handle is not None:
            serial_handle.close()


class RS01FeedbackMonitor(Node):
    """Publish signed left/right motor measurements with freshness metadata."""

    def __init__(self, parameter_overrides: list[Any] | None = None,
                 receiver: Any = None) -> None:
        """Validate immutable parameters and open only a receiving transport."""
        super().__init__("rs01_feedback_monitor", parameter_overrides=parameter_overrides)
        defaults = dict(backend="socketcan", can_interface="can0", can_port="/dev/mti670_can",
                        master_id=0xFD, left_motor_id=1, right_motor_id=2,
                        left_motor_sign=-1.0, right_motor_sign=1.0,
                        feedback_timeout_s=0.15, poll_hz=100.0)
        defaults.update(MOTOR_PARAMETER_DEFAULTS)
        for name, value in defaults.items():
            self.declare_parameter(name, value, ParameterDescriptor(read_only=True))
        self.p = {name: self.get_parameter(name).value for name in defaults}
        self.ids = (self.p["left_motor_id"], self.p["right_motor_id"])
        self.signs = (self.p["left_motor_sign"], self.p["right_motor_sign"])
        if self.ids[0] == self.ids[1] or any(not isinstance(i, int) or not 1 <= i <= 255 for i in self.ids):
            raise ValueError("motor IDs must be distinct integers in 1..255")
        if not 0 <= self.p["master_id"] <= 255 or self.p["master_id"] in self.ids:
            raise ValueError("master_id must be in 0..255 and distinct from motors")
        if any(s not in (-1.0, 1.0) for s in self.signs):
            raise ValueError("motor signs must be +1 or -1")
        for name in ("poll_hz", "feedback_timeout_s"):
            if not math.isfinite(self.p[name]) or self.p[name] <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.adapter = create_motor_adapter(self.p["motor_type"], self.p)
        self.feedback: dict[int, Any] = {}
        self.times: dict[int, float] = {}
        self.counts = dict.fromkeys(self.ids, 0)
        self.dirty: set[int] = set()
        self.joints_pub = self.create_publisher(JointState, "/exo/joint_states", qos_profile_sensor_data)
        self.angles_pub = self.create_publisher(Vector3Stamped, "/exo/motors/angles", qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, "/exo/motors/status", 1)
        self.position_pubs = {mid: self.create_publisher(Float64, f"/exo/motor_{mid}/position", qos_profile_sensor_data) for mid in self.ids}
        self.bus = receiver if receiver is not None else ReadOnlyCanReceiver(
            self.p["backend"], self.p["can_interface"], self.p["can_port"],
            accept_standard=self.adapter.needs_standard_can)
        try:
            self.bus.open()
            self.create_timer(1.0 / self.p["poll_hz"], self._tick)
        except Exception:
            self.bus.close()
            raise

    def _tick(self) -> None:
        """Receive real feedback and publish coherent fresh pairs and status."""
        now = time.monotonic()
        try:
            frames = self.bus.read_available()
        except (OSError, RuntimeError) as exc:
            self.get_logger().error(f"CAN receive failed: {exc}")
            frames = []
        for frame in frames:
            fb = self.adapter.parse_feedback(frame, self.ids)
            if fb is None or fb.motor_id not in self.ids:
                continue
            mid = fb.motor_id
            self.feedback[mid], self.times[mid] = fb, now
            self.counts[mid] += 1
            self.dirty.add(mid)
            sign = self.signs[self.ids.index(mid)]
            self.position_pubs[mid].publish(Float64(data=fb.position * sign))
        if self.dirty == set(self.ids) and all(now - self.times[i] <= self.p["feedback_timeout_s"] for i in self.ids):
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = ["left_motor", "right_motor"]
            msg.position = [self.feedback[i].position * s for i, s in zip(self.ids, self.signs)]
            msg.velocity = [self.feedback[i].velocity * s for i, s in zip(self.ids, self.signs)]
            msg.effort = [self.feedback[i].torque * s for i, s in zip(self.ids, self.signs)]
            self.joints_pub.publish(msg)
            angles = Vector3Stamped()
            angles.header.stamp = msg.header.stamp
            angles.vector.x, angles.vector.y, angles.vector.z = *msg.position, 0.0
            self.angles_pub.publish(angles)
            self.dirty.clear()
        self._publish_status(now)

    def _publish_status(self, now: float) -> None:
        """Report missing measurements as null rather than fabricated zeros."""
        motors = {}
        for side, mid in zip(("left", "right"), self.ids):
            fb = self.feedback.get(mid)
            age = max(0.0, now - self.times[mid]) if mid in self.times else None
            motors[side] = dict(motor_id=mid, fresh=age is not None and age <= self.p["feedback_timeout_s"],
                                age_s=age, fault=fb.faults if fb else None,
                                mode=fb.mode if fb else None, temp_c=fb.temperature_c if fb else None,
                                frame_count=self.counts[mid])
        self.status_pub.publish(String(data=json.dumps(dict(motor_type=self.p["motor_type"], read_only=True, backend=self.p["backend"], motors=motors), allow_nan=False)))

    def destroy_node(self) -> bool:
        """Close the receiver without sending stop, enable or configuration."""
        self.bus.close()
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    """Run passive feedback collection under the ROS 2 executor."""
    if rclpy is None:
        raise RuntimeError("ROS 2 is required to run RS01FeedbackMonitor") from _ROS_IMPORT_ERROR
    rclpy.init(args=args)
    node = None
    try:
        node = RS01FeedbackMonitor()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if node is not None:
                node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
