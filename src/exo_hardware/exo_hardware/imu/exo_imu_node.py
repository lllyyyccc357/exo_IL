#!/usr/bin/env python3
"""Publish two CAN IMUs independently of motor and joystick control."""

from __future__ import annotations

from typing import Any

import json
import math
import struct
import time
import signal

try:
    import rclpy
    from geometry_msgs.msg import Vector3Stamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu
    from std_msgs.msg import String, UInt32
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


from exo_hardware.imu.exo_imu_protocol import (
    ImuAssembler,
    LEGACY_IDS,
    Sample,
    quaternion_to_euler,
)
from exo_hardware.imu.exo_imu_transport import CanReceiver


class ImuCanNode(Node):
    """Publish coherent left and right IMU samples and freshness status."""

    def __init__(self, parameter_overrides: list[Any] | None = None) -> None:
        """Initialize configuration and owned resources."""
        super().__init__(
            "imu_can_node", parameter_overrides=parameter_overrides
        )
        defaults = {
            "can_interface": "can0",
            "protocol": "mi1_auto",
            "demo": False,
            "left_node_id": 1,
            "right_node_id": 2,
            "poll_hz": 200.0,
            "sample_timeout_s": 0.5,
            "max_field_age_s": 0.15,
            "max_field_span_s": 0.10,
            "left_frame_id": "left_imu_link",
            "right_frame_id": "right_imu_link",
        }
        for side, ids in LEGACY_IDS.items():
            for field, can_id in ids.items():
                defaults[f"{side}_{field}_id"] = can_id
        for key, value in defaults.items():
            self.declare_parameter(
                key, value, ParameterDescriptor(read_only=True)
            )
        self.p = {key: self.get_parameter(key).value for key in defaults}
        for key in (
            "poll_hz",
            "sample_timeout_s",
            "max_field_age_s",
            "max_field_span_s",
        ):
            if not math.isfinite(self.p[key]) or self.p[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.p["left_node_id"] == self.p["right_node_id"]:
            raise ValueError("left and right IMU node IDs must differ")
        self.assemblers = {}
        self.pubs = {}
        self.counts = {side: 0 for side in ("left", "right")}
        for side in self.counts:
            ids = {f: self.p[f"{side}_{f}_id"] for f in LEGACY_IDS[side]}
            self.assemblers[side] = ImuAssembler(
                self.p["protocol"],
                self.p[f"{side}_node_id"],
                ids,
                self.p["max_field_age_s"],
                self.p["max_field_span_s"],
            )
            root = f"/exo/imu/{side}"
            self.pubs[side] = {
                "data": self.create_publisher(
                    Imu, root + "/data", qos_profile_sensor_data
                ),
                "rpy": self.create_publisher(
                    Vector3Stamped, root + "/rpy", qos_profile_sensor_data
                ),
                "sample_time_us": self.create_publisher(
                    UInt32, root + "/sample_time_us", qos_profile_sensor_data
                ),
                "status": self.create_publisher(String, root + "/status", 1),
            }
        if self.p["protocol"] == "legacy_can":
            all_ids = [
                v for a in self.assemblers.values() for v in a.ids.values()
            ]
            if len(set(all_ids)) != 8:
                raise ValueError("left/right legacy CAN IDs overlap")
        self.bus = None
        self.io_error = ""
        self.last_status = {}
        self.started = time.monotonic()
        if self.p["demo"]:
            self.create_timer(0.02, self._demo)
        else:
            self.bus = CanReceiver(
                self.p["can_interface"], self.assemblers.values()
            )
            self.create_timer(1 / self.p["poll_hz"], self._poll)
        self.create_timer(0.2, self._status)
        self.get_logger().info(
            f'IMU {self.p["protocol"]}, demo={self.p["demo"]}; receive only'
        )

    def _handle_frame(self, can_id: int, extended: bool, data: bytes) -> None:
        """Handle frame."""
        now = time.monotonic()
        for side, assembler in self.assemblers.items():
            sample = assembler.feed(can_id, extended, data, now)
            if sample is not None:
                self._publish(side, sample)

    def _publish(self, side: str, sample: Sample) -> None:
        """Publish."""
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.p[f"{side}_frame_id"]
        (
            msg.orientation.w,
            msg.orientation.x,
            msg.orientation.y,
            msg.orientation.z,
        ) = sample.quaternion
        (
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z,
        ) = sample.angular_velocity
        (
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
        ) = sample.acceleration
        # Zero covariance means unknown, not a measured zero variance.
        self.pubs[side]["data"].publish(msg)
        rpy = Vector3Stamped()
        rpy.header = msg.header
        rpy.vector.x, rpy.vector.y, rpy.vector.z = quaternion_to_euler(
            sample.quaternion
        )
        self.pubs[side]["rpy"].publish(rpy)
        if sample.sample_time_us is not None:
            self.pubs[side]["sample_time_us"].publish(
                UInt32(data=sample.sample_time_us)
            )
        self.counts[side] += 1

    def _poll(self) -> None:
        """Poll."""
        try:
            for frame in self.bus.read_available():
                self._handle_frame(*frame)
            self.io_error = ""
        except OSError as exc:
            if not self.io_error:
                self.get_logger().error(f"CAN receive failed: {exc}")
            self.io_error = str(exc)

    def _status(self) -> None:
        """Status."""
        now = time.monotonic()
        for side, assembler in self.assemblers.items():
            age = (
                None
                if assembler.last_sample_at is None
                else now - assembler.last_sample_at
            )
            state = (
                "can_error"
                if self.io_error
                else (
                    "waiting"
                    if age is None
                    else (
                        "stale"
                        if age > self.p["sample_timeout_s"]
                        else "invalid" if assembler.last_error else "ok"
                    )
                )
            )
            self.pubs[side]["status"].publish(
                String(
                    data=json.dumps(
                        {
                            "state": state,
                            "age_s": age,
                            "samples": self.counts[side],
                            "protocol": assembler.wire or assembler.protocol,
                            "demo": self.p["demo"],
                            "error": self.io_error or assembler.last_error,
                        }
                    )
                )
            )
            if self.last_status.get(side) != state:
                self.get_logger().info(f"{side} IMU: {state}")
                self.last_status[side] = state

    def _demo(self) -> None:
        # Exercise exactly the same byte decoder and assembly path as hardware.
        """Demo."""
        elapsed = time.monotonic() - self.started
        for index, (side, assembler) in enumerate(self.assemblers.items()):
            angle = 0.25 * math.sin(elapsed + index)
            quat = (math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0)
            if assembler.protocol == "legacy_can":
                self._handle_frame(
                    assembler.ids["timestamp"],
                    False,
                    struct.pack(">I", int(elapsed * 1e6) & 0xFFFFFFFF),
                )
                frames = [
                    (
                        "quat",
                        struct.pack(
                            ">hhhh", *(round(v * 32767) for v in quat)
                        ),
                    ),
                    ("gyro", struct.pack(">hhh", 0, 64, 0)),
                    ("accel", struct.pack(">hhh", 0, 0, round(9.80665 * 256))),
                ]
                for field, data in frames:
                    self._handle_frame(assembler.ids[field], False, data)
            else:
                extended = assembler.protocol == "mi1_j1939"
                bases = (
                    (0x18FF3400, 0x18FF3700, 0x18FF4600)
                    if extended
                    else (0x180, 0x280, 0x480)
                )
                payloads = (
                    struct.pack("<hhh", 0, 0, 2048 if extended else 1000),
                    struct.pack("<hhh", 0, 10, 0),
                    struct.pack("<hhhh", *(round(v * 10000) for v in quat)),
                )
                for base, data in zip(bases, payloads):
                    self._handle_frame(
                        base + assembler.node_id, extended, data
                    )

    def destroy_node(self) -> bool:
        """Release owned resources before destroying the ROS node."""
        if self.bus is not None:
            self.bus.close()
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
        node = ImuCanNode()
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
