#!/usr/bin/env python3
"""Record timestamped control, motor, and arbitrary IMU streams as CSV."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import csv
from datetime import datetime
import json
from pathlib import Path
import re
import signal
import time

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, JointState, Joy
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


def stamp_ns(header: Any, fallback: int) -> int:
    """Use the source timestamp when nonzero, otherwise the receive time."""
    stamp = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
    return stamp if stamp > 0 else fallback


def safe_name(value: str) -> str:
    """Convert an IMU topic component to a filename component."""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_") or "imu"


class CsvSink:
    """Immediately flushed CSV output with a row counter."""

    def __init__(self, path: str | Path, fields: Sequence[str]) -> None:
        """Initialize configuration and owned resources."""
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        self.writer.writeheader()
        self.count = 0

    def write(self, row: Mapping[str, Any]) -> None:
        """Write and flush one CSV row."""
        self.writer.writerow(row)
        self.file.flush()
        self.count += 1

    def close(self) -> None:
        """Close owned resources."""
        self.file.close()


class HeadlessRecorder(Node):
    """Subscribe to control and IMU streams and flush timestamped CSV rows."""

    def __init__(self, parameter_overrides: list[Any] | None = None) -> None:
        """Initialize configuration and owned resources."""
        super().__init__(
            "headless_recorder", parameter_overrides=parameter_overrides
        )
        self.declare_parameter(
            "output_dir", str(Path.home() / "exo_recordings")
        )
        self.declare_parameter("left_motor_id", 1)
        self.declare_parameter("right_motor_id", 2)
        root = Path(self.get_parameter("output_dir").value).expanduser()
        session = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.directory = root / session
        suffix = 1
        while self.directory.exists():
            self.directory = root / f"{session}_{suffix:02d}"
            suffix += 1
        self.control = None
        self.angles = None
        self.joints = None
        self.motor_status = None
        self.imu_sinks = {}
        self.imu_subs = {}
        try:
            self.directory.mkdir(parents=True)
            self.control = CsvSink(
                self.directory / "control.csv",
                [
                    "received_ns",
                    "source_ns",
                    "topic",
                    "left_nm",
                    "right_nm",
                    "value_nm",
                    "axes",
                    "buttons",
                ],
            )
            self.angles = CsvSink(
                self.directory / "motor_angles.csv",
                ["received_ns", "source_ns", "motor_id", "position_rad"],
            )
            self.joints = CsvSink(
                self.directory / "joint_states.csv",
                [
                    "received_ns",
                    "source_ns",
                    "joint_name",
                    "position_rad",
                    "velocity_rad_s",
                    "effort_nm",
                ],
            )
            self.motor_status = CsvSink(
                self.directory / "motor_status.csv",
                [
                    "received_ns",
                    "state",
                    "armed",
                    "dry_run",
                    "feedback_fresh",
                    "torque_limit_nm",
                    "backend",
                    "raw_json",
                ],
            )
        except Exception:
            for sink in (
                self.control,
                self.angles,
                self.joints,
                self.motor_status,
                *self.imu_sinks.values(),
            ):
                if sink is not None:
                    try:
                        sink.close()
                    except Exception:
                        pass
            try:
                super().destroy_node()
            except Exception:
                pass
            raise
        self.status_pub = self.create_publisher(
            String, "/exo/recorder/status", 1
        )
        self.create_subscription(
            Joy, "/joy", self._joy, qos_profile_sensor_data
        )
        self.create_subscription(
            JointState, "/exo/torque_command", self._command, 10
        )
        self.create_subscription(
            JointState,
            "/exo/joint_states",
            self._joint_states,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            String, "/exo/motors/status", self._motor_status, 10
        )
        self.create_subscription(
            Float64, "/exo/joystick/max_torque_nm", self._joystick_limit, 10
        )
        for motor_id in (
            self.get_parameter("left_motor_id").value,
            self.get_parameter("right_motor_id").value,
        ):
            self.create_subscription(
                Float64,
                f"/exo/motor_{motor_id}/cmd_torque",
                lambda msg, mid=motor_id: self._motor_command(mid, msg),
                10,
            )
            self.create_subscription(
                Float64,
                f"/exo/motor_{motor_id}/position",
                lambda msg, mid=motor_id: self._angle(mid, msg),
                qos_profile_sensor_data,
            )
        self.create_timer(1.0, self._discover_imus)
        self.create_timer(1.0, self._status)
        self._discover_imus()
        self._status()
        self.get_logger().info(f"Recording to {self.directory}")

    def _now(self) -> int:
        """Now."""
        return time.time_ns()

    def _joy(self, msg: Any) -> None:
        """Joy."""
        received = self._now()
        self.control.write(
            {
                "received_ns": received,
                "source_ns": stamp_ns(msg.header, received),
                "topic": "/joy",
                "axes": json.dumps(list(msg.axes)),
                "buttons": json.dumps(list(msg.buttons)),
            }
        )

    def _command(self, msg: Any) -> None:
        """Command."""
        received = self._now()
        self.control.write(
            {
                "received_ns": received,
                "source_ns": stamp_ns(msg.header, received),
                "topic": "/exo/torque_command",
                "left_nm": msg.effort[0] if len(msg.effort) > 0 else "",
                "right_nm": msg.effort[1] if len(msg.effort) > 1 else "",
            }
        )

    def _joint_states(self, msg: Any) -> None:
        """Joint states."""
        received = self._now()
        source = stamp_ns(msg.header, received)
        for index, name in enumerate(msg.name):
            self.joints.write(
                {
                    "received_ns": received,
                    "source_ns": source,
                    "joint_name": name,
                    "position_rad": (
                        msg.position[index]
                        if index < len(msg.position)
                        else ""
                    ),
                    "velocity_rad_s": (
                        msg.velocity[index]
                        if index < len(msg.velocity)
                        else ""
                    ),
                    "effort_nm": (
                        msg.effort[index] if index < len(msg.effort) else ""
                    ),
                }
            )

    def _motor_status(self, msg: Any) -> None:
        """Motor status."""
        received = self._now()
        try:
            state = json.loads(msg.data)
            if not isinstance(state, dict):
                state = {}
        except (ValueError, TypeError):
            state = {}
        self.motor_status.write(
            {
                "received_ns": received,
                "state": state.get("state", ""),
                "armed": state.get("armed", ""),
                "dry_run": state.get("dry_run", ""),
                "feedback_fresh": state.get("feedback_fresh", ""),
                "torque_limit_nm": state.get("torque_limit_nm", ""),
                "backend": state.get("backend", ""),
                "raw_json": msg.data,
            }
        )

    def _joystick_limit(self, msg: Any) -> None:
        """Joystick limit."""
        received = self._now()
        self.control.write(
            {
                "received_ns": received,
                "source_ns": received,
                "topic": "/exo/joystick/max_torque_nm",
                "value_nm": msg.data,
            }
        )

    def _motor_command(self, motor_id: int, msg: Any) -> None:
        """Motor command."""
        received = self._now()
        self.control.write(
            {
                "received_ns": received,
                "source_ns": received,
                "topic": f"/exo/motor_{motor_id}/cmd_torque",
                "value_nm": msg.data,
            }
        )

    def _angle(self, motor_id: int, msg: Any) -> None:
        """Angle."""
        received = self._now()
        self.angles.write(
            {
                "received_ns": received,
                "source_ns": received,
                "motor_id": motor_id,
                "position_rad": msg.data,
            }
        )

    def _discover_imus(self) -> None:
        """Subscribe to newly discovered exoskeleton IMU topics."""
        for topic, types in self.get_topic_names_and_types():
            match = re.fullmatch(r"/exo/imu/([^/]+)/data", topic)
            if (
                not match
                or "sensor_msgs/msg/Imu" not in types
                or topic in self.imu_subs
            ):
                continue
            name = safe_name(match.group(1))
            # Sanitized topic names may collide; never truncate another IMU.
            path = self.directory / f"imu_{name}.csv"
            suffix = 1
            while path.exists():
                path = self.directory / f"imu_{name}_{suffix}.csv"
                suffix += 1
            self.imu_sinks[topic] = CsvSink(
                path,
                [
                    "received_ns",
                    "source_ns",
                    "frame_id",
                    "orientation_w",
                    "orientation_x",
                    "orientation_y",
                    "orientation_z",
                    "angular_velocity_x",
                    "angular_velocity_y",
                    "angular_velocity_z",
                    "linear_acceleration_x",
                    "linear_acceleration_y",
                    "linear_acceleration_z",
                ],
            )
            self.imu_subs[topic] = self.create_subscription(
                Imu,
                topic,
                lambda msg, t=topic: self._imu(t, msg),
                qos_profile_sensor_data,
            )
            self.get_logger().info(f"Recording IMU {topic}")

    def _imu(self, topic: str, msg: Any) -> None:
        """Write an IMU sample with source and receive timestamps."""
        received = self._now()
        q, g, a = (
            msg.orientation,
            msg.angular_velocity,
            msg.linear_acceleration,
        )
        self.imu_sinks[topic].write(
            {
                "received_ns": received,
                "source_ns": stamp_ns(msg.header, received),
                "frame_id": msg.header.frame_id,
                "orientation_w": q.w,
                "orientation_x": q.x,
                "orientation_y": q.y,
                "orientation_z": q.z,
                "angular_velocity_x": g.x,
                "angular_velocity_y": g.y,
                "angular_velocity_z": g.z,
                "linear_acceleration_x": a.x,
                "linear_acceleration_y": a.y,
                "linear_acceleration_z": a.z,
            }
        )

    def _status(self) -> None:
        """Status."""
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "recording": True,
                        "directory": str(self.directory),
                        "control_rows": self.control.count,
                        "motor_angle_rows": self.angles.count,
                        "joint_rows": self.joints.count,
                        "motor_status_rows": self.motor_status.count,
                        "imu_rows": {
                            topic: sink.count
                            for topic, sink in self.imu_sinks.items()
                        },
                    }
                )
            )
        )

    def destroy_node(self) -> bool:
        """Release owned resources before destroying the ROS node."""
        errors = []
        for sink in (
            self.control,
            self.angles,
            self.joints,
            self.motor_status,
            *self.imu_sinks.values(),
        ):
            try:
                sink.close()
            except Exception as exc:
                errors.append(str(exc))
        try:
            if errors:
                self.get_logger().error("CSV close failures: " + "; ".join(errors))
        finally:
            result = super().destroy_node()
        return result


def main(args: list[str] | None = None) -> None:
    """Run the ROS node until shutdown."""
    if rclpy is None:
        raise RuntimeError(
            "ROS 2 runtime is required to run this node"
        ) from _ROS_IMPORT_ERROR
    rclpy.init(args=args)
    node = None
    try:
        node = HeadlessRecorder()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ignore a second launch Ctrl-C while CSV and ROS handles close.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if node is not None:
                node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
