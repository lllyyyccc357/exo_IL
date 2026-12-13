#!/usr/bin/env python3
"""Independent RS01 pure-torque node for SocketCAN or CANable2 SLCAN."""

from __future__ import annotations

from typing import Any

import json
import time
import signal

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64, String, UInt32
    from std_srvs.srv import SetBool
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


from exo_hardware.motor.base import create_motor_adapter, MOTOR_PARAMETER_DEFAULTS
from exo_hardware.can.socketcan import SocketCanAdapter
from exo_hardware.can.slcan import SlcanCanAdapter
from exo_hardware.motor.torque_logic import TorqueGuard, finite_positive


class TorqueDriver(Node):
    """Own the motor socket and enforce dual-motor safety interlocks."""

    def __init__(self, parameter_overrides: list[Any] | None = None) -> None:
        """Initialize configuration and owned resources."""
        super().__init__(
            "torque_driver", parameter_overrides=parameter_overrides
        )
        defaults = {
            "can_interface": "can0",
            "backend": "socketcan",
            "can_port": "/dev/mti670_can",
            "can_bitrate": 1000000,
            "dry_run": True,
            "auto_enable": False,
            "master_id": 0xFD,
            "left_motor_id": 1,
            "right_motor_id": 2,
            "left_motor_sign": -1.0,
            "right_motor_sign": 1.0,
            "torque_limit_nm": 10.0,
            "torque_slew_rate_nm_s": 0.0,
            "command_hz": 50.0,
            "command_timeout_s": 0.2,
            "feedback_timeout_s": 0.15,
            "report_hz": 50.0,
            "command_topic": "/exo/torque_command",
        }
        defaults.update(MOTOR_PARAMETER_DEFAULTS)
        for name, value in defaults.items():
            self.declare_parameter(
                name, value, ParameterDescriptor(read_only=True)
            )
        self.p = {name: self.get_parameter(name).value for name in defaults}
        if self.p["backend"] not in ("socketcan", "slcan"):
            raise ValueError("backend must be socketcan or slcan")
        if self.p["can_bitrate"] not in (
            10000,
            20000,
            50000,
            100000,
            125000,
            250000,
            500000,
            800000,
            1000000,
        ):
            raise ValueError("unsupported SLCAN CAN bitrate")
        self.ids = (self.p["left_motor_id"], self.p["right_motor_id"])
        self.signs = (self.p["left_motor_sign"], self.p["right_motor_sign"])
        if self.ids[0] == self.ids[1] or any(
            not 1 <= i <= 255 for i in self.ids
        ):
            raise ValueError("motor IDs must be distinct and in 1..255")
        if (
            not 0 <= self.p["master_id"] <= 255
            or self.p["master_id"] in self.ids
        ):
            raise ValueError(
                "master_id must be in 0..255 and distinct from motors"
            )
        if any(s not in (-1.0, 1.0) for s in self.signs):
            raise ValueError("motor signs must be +1 or -1")
        for name in ("command_hz", "feedback_timeout_s", "report_hz"):
            finite_positive(name, self.p[name])
        if finite_positive("torque_limit_nm", self.p["torque_limit_nm"]) > 10.0:
            raise ValueError("torque_limit_nm exceeds hardware ceiling 10 Nm")
        self.guard = TorqueGuard(
            self.p["torque_limit_nm"],
            self.p["torque_slew_rate_nm_s"],
            self.p["command_timeout_s"],
            self.p["auto_enable"],
        )
        self.adapter = create_motor_adapter(self.p["motor_type"], self.p)
        self.feedback = {}
        self.feedback_times = {}
        self.feedback_dirty = set()
        self.hw_enabled = False
        self._pending_stop: set[int] = set()
        self._mit_handshake_started: float | None = None
        self._manual_enable_requested = False
        self.last_tick = time.monotonic()
        self.last_reason = None
        self.bus = (
            SocketCanAdapter(self.p["can_interface"], self.p["dry_run"],
                             accept_standard=self.adapter.needs_standard_can)
            if self.p["backend"] == "socketcan"
            else SlcanCanAdapter(
                self.p["can_port"], self.p["dry_run"], self.p["can_bitrate"]
            )
        )
        self.cmd_pubs = {}
        self.raw_pubs = {}
        self.fb_pubs = {}
        for mid in self.ids:
            prefix = f"/exo/motor_{mid}"
            self.cmd_pubs[mid] = self.create_publisher(
                Float64, prefix + "/cmd_torque", 1
            )
            self.raw_pubs[mid] = self.create_publisher(
                Float64, prefix + "/cmd_torque_raw", 1
            )
            self.fb_pubs[mid] = {
                key: self.create_publisher(
                    Float64, prefix + "/" + key, qos_profile_sensor_data
                )
                for key in ("position", "velocity", "torque", "temperature")
            }
            self.fb_pubs[mid]["faults"] = self.create_publisher(
                UInt32, prefix + "/faults", qos_profile_sensor_data
            )
        self.joints_pub = self.create_publisher(
            JointState, "/exo/joint_states", qos_profile_sensor_data
        )
        self.status_pub = self.create_publisher(
            String, "/exo/motors/status", 1
        )
        self.create_subscription(
            JointState, self.p["command_topic"], self._on_command, 1
        )
        self.create_service(
            SetBool, "/exo/motors/enable", self._enable_service
        )
        try:
            self.bus.open()
            if not self.p["dry_run"]:
                for mid in self.ids:
                    for frame in self.adapter.startup_frames(mid):
                        self.bus.send(frame)
                        time.sleep(0.01)
        except Exception:
            self._stop_both()
            self.bus.close()
            raise
        self.create_timer(1 / self.p["command_hz"], self._tick)
        self.create_timer(0.2, self._publish_status)
        self.get_logger().info(
            f'{self.p["motor_type"]} IDs={self.ids}, signs={self.signs}, '
            f'backend={self.p["backend"]}, '
            f'dry_run={self.p["dry_run"]}; '
            "waiting for fresh neutral command and feedback"
        )

    def _on_command(self, msg: Any) -> None:
        """Validate command names, timestamp and atomic dual effort."""
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if (
            msg.name != ["left_motor", "right_motor"]
            or len(msg.effort) != 2
            or stamp <= 0
            or not -0.05 <= age <= self.guard.timeout
        ):
            self.guard.invalidate("invalid_or_stale_command")
            self._stop_if_needed()
            return
        self.guard.update(msg.effort, time.monotonic() - max(age, 0.0))
        self._stop_if_needed()

    def _enable_service(self, request: Any, response: Any) -> Any:
        """Reset interlocks and stop both motors for an enable request."""
        self.guard.request(request.data)
        self._manual_enable_requested = bool(request.data)
        self._stop_both()
        response.success = True
        response.message = (
            "Enable requested: publish fresh neutral command; "
            "both motors must have healthy feedback"
            if request.data
            else "Disabled; zero/stop attempted for both motors"
        )
        return response

    def _send_torque(self, mid: int, torque: float) -> None:
        """Send torque."""
        self.bus.send(self.adapter.torque_frame(mid, torque))

    def _stop_both(self) -> None:
        # A failed send to one motor must not prevent stopping the other motor.
        """Attempt zero and stop on each motor even if one send fails."""
        self._pending_stop.update(self.ids)
        self._mit_handshake_started = None
        self.hw_enabled = False
        self._retry_pending_stops()

    def _retry_pending_stops(self) -> None:
        """Retain each motor until every stop frame succeeds in one attempt."""
        for mid in self.ids:
            if mid not in self._pending_stop:
                continue
            succeeded = True
            for frame in self.adapter.stop_frames(mid):
                try:
                    self.bus.send(frame)
                except (OSError, RuntimeError) as exc:
                    succeeded = False
                    if not self.guard.fault:
                        self.guard.trip("can_error")
                    self.get_logger().error(f"Stop motor {mid} failed: {exc}")
            if succeeded:
                self._pending_stop.remove(mid)

    def _stop_if_needed(self) -> None:
        """Retry failed stops and abort a handshake whose interlocks fail."""
        if self._mit_handshake_started is not None and not self.guard.armed:
            if self._handshake_allowed(self._clock()):
                return
            if not self.guard.fault:
                self.guard.trip("mit_handshake_aborted")
        if self.hw_enabled and not self.guard.armed:
            self._stop_both()
        elif self._pending_stop and not self.guard.armed:
            self._retry_pending_stops()

    def _handshake_allowed(self, now: float) -> bool:
        """Require an explicit enable and a fresh neutral pair for probing."""
        return (
            self.adapter.needs_probe_to_arm and not self.p["dry_run"]
            and self._manual_enable_requested and self.guard.requested
            and not self.guard.armed and not self.guard.fault
            and not self._pending_stop and self.guard.command is not None
            and all(abs(v) <= 1e-6 for v in self.guard.command)
            and self.guard.received is not None
            and 0 <= now - self.guard.received <= self.guard.timeout
        )

    def _probe_to_arm(self, now: float) -> None:
        """Perform a bounded, manual-only zero-gain MIT feedback handshake."""
        if not self._handshake_allowed(now) or self._feedback_ready(now):
            return
        if self._mit_handshake_started is None:
            self._mit_handshake_started = now
            for mid in self.ids:
                for frame in self.adapter.enable_frames(mid):
                    self.bus.send(frame)
            self.hw_enabled = True
        if now - self._mit_handshake_started >= max(0.5, 3 * self.p["feedback_timeout_s"]):
            self.guard.trip("mit_handshake_timeout")
            self._stop_both()
            return
        for mid in self.ids:
            self.bus.send(self.adapter.probe_frame(mid))

    def _poll_feedback(self, now: float) -> None:
        """Receive addressed feedback and publish signed joint values."""
        for frame in self.bus.read_available():
            fb = self.adapter.parse_feedback(frame, self.ids)
            if fb is None or fb.motor_id not in self.ids:
                continue
            mid = fb.motor_id
            if fb.faults:
                self.guard.trip("motor_fault")
            self.feedback[mid] = fb
            self.feedback_times[mid] = now
            self.feedback_dirty.add(mid)
            sign = self.signs[self.ids.index(mid)]
            values = {
                "position": fb.position * sign,
                "velocity": fb.velocity * sign,
                "torque": fb.torque * sign,
                "temperature": fb.temperature_c,
            }
            for key, value in values.items():
                self.fb_pubs[mid][key].publish(Float64(data=value))
            self.fb_pubs[mid]["faults"].publish(UInt32(data=fb.faults))
        if self.feedback_dirty == set(self.ids) and self._feedback_ready(now):
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = ["left_motor", "right_motor"]
            msg.position = [
                self.feedback[i].position * s
                for i, s in zip(self.ids, self.signs)
            ]
            msg.velocity = [
                self.feedback[i].velocity * s
                for i, s in zip(self.ids, self.signs)
            ]
            msg.effort = [
                self.feedback[i].torque * s
                for i, s in zip(self.ids, self.signs)
            ]
            self.joints_pub.publish(msg)
            self.feedback_dirty.clear()

    def _feedback_ready(self, now: float) -> bool:
        """Check that both motors have recent feedback."""
        return all(
            now - self.feedback_times.get(i, -1e30)
            <= self.p["feedback_timeout_s"]
            for i in self.ids
        )

    def _clock(self) -> float:
        """Return monotonic time for control deadlines."""
        return time.monotonic()

    def _tick(self) -> None:
        """Process current input and publish the next control update."""
        now = self._clock()
        try:
            if self._pending_stop and not self.guard.armed:
                self._retry_pending_stops()
            self._poll_feedback(now)
            now = self._clock()
            dt = now - self.last_tick
            self.last_tick = now
            ready = self.p["dry_run"] or self._feedback_ready(now)
            fault = any(f.faults for f in self.feedback.values())
            self._probe_to_arm(now)
            values = self.guard.step(now, dt, ready, fault)
            self._stop_if_needed()
            if self.guard.armed:
                self._mit_handshake_started = None
                if not self.hw_enabled:
                    for mid in self.ids:
                        for frame in self.adapter.enable_frames(mid):
                            self.bus.send(frame)
                    self.hw_enabled = True
                for mid, sign, value in zip(self.ids, self.signs, values):
                    self._send_torque(mid, sign * value)
        except (OSError, RuntimeError) as exc:
            self.guard.trip("can_error")
            self.get_logger().error(f"CAN error: {exc}")
            self._stop_both()
        for mid, sign, value in zip(self.ids, self.signs, self.guard.output):
            self.cmd_pubs[mid].publish(Float64(data=value))
            self.raw_pubs[mid].publish(Float64(data=sign * value))

    def _publish_status(self) -> None:
        """Publish current motor interlock state."""
        state = self.guard.fault or (
            "armed"
            if self.guard.armed
            else (
                "waiting_for_neutral_and_feedback"
                if self.guard.requested
                else "disabled"
            )
        )
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "motor_type": self.p["motor_type"],
                        "state": state,
                        "dry_run": self.p["dry_run"],
                        "armed": self.guard.armed,
                        "enabled_requested": self.guard.requested,
                        "feedback_fresh": self._feedback_ready(
                            time.monotonic()
                        ),
                        "torque_limit_nm": self.p["torque_limit_nm"],
                        "backend": self.p["backend"],
                    }
                )
            )
        )
        if state != self.last_reason:
            self.get_logger().info(state)
            self.last_reason = state

    def destroy_node(self) -> bool:
        """Release owned resources before destroying the ROS node."""
        self.guard.request(False)
        self._stop_both()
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
        node = TorqueDriver()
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
