#!/usr/bin/env python3
"""Receive MTi-670 Euler-angle frames through a SocketCAN interface."""

from __future__ import annotations

from typing import Any

import os
import re
import select
import subprocess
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


EULER_CAN_ID = 0x22
EULER_SCALE_DEG_PER_LSB = 2.0**-7
CAN_FILTER_MASK = 0x7FF


@dataclass(frozen=True)
class CanFrame:
    """A decoded standard CAN data frame."""

    can_id: int
    data: bytes


def parse_candump_line(line: bytes | str) -> CanFrame | None:
    """
    Decode a line printed by ``candump``.

    Both the normal format and ``candump -L`` log format are accepted:

    ``can0  022   [6] 00 80 0F 80 10 00``
    ``(0.000000) can0 022#00800F801000``
    """
    if isinstance(line, bytes):
        try:
            text = line.decode("ascii")
        except UnicodeDecodeError:
            return None
    else:
        text = line

    text = text.strip()
    if not text:
        return None

    log_match = re.search(
        r"\(?[^)]*\)?\s*(\S+)\s+([0-9A-Fa-f]{3,8})#([0-9A-Fa-f]*)$",
        text,
    )
    if log_match:
        can_id_text = log_match.group(2)
        data_hex = log_match.group(3)
    else:
        normal_match = re.search(
            r"^\S+\s+([0-9A-Fa-f]{3,8})\s+\[(\d+)\]\s*(.*)$",
            text,
        )
        if not normal_match:
            return None
        can_id_text = normal_match.group(1)
        data_length = int(normal_match.group(2))
        data_hex = "".join(normal_match.group(3).split())
        if len(data_hex) != data_length * 2:
            return None

    if len(can_id_text) != 3:
        return None

    try:
        can_id = int(can_id_text, 16)
        data = bytes.fromhex(data_hex)
    except ValueError:
        return None

    if can_id > CAN_FILTER_MASK or len(data) > 8:
        return None
    return CanFrame(can_id=can_id, data=data)


def decode_euler_angles(
    payload: bytes,
    scale_deg_per_lsb: float = EULER_SCALE_DEG_PER_LSB,
) -> tuple[float, float, float]:
    """Decode roll, pitch, yaw from three big-endian signed int16 values."""
    if len(payload) < 6:
        raise ValueError(f"Euler payload needs 6 bytes, got {len(payload)}")
    raw_angles = [
        int.from_bytes(payload[offset : offset + 2], "big", signed=True)
        for offset in (0, 2, 4)
    ]
    return tuple(value * scale_deg_per_lsb for value in raw_angles)


def decode_pitch_angle(
    payload: bytes,
    scale_deg_per_lsb: float = EULER_SCALE_DEG_PER_LSB,
) -> float:
    """Decode pitch from the signed big-endian int16 at bytes 2..3."""
    if len(payload) < 4:
        raise ValueError(f"Pitch payload needs 4 bytes, got {len(payload)}")
    raw_pitch = int.from_bytes(payload[2:4], "big", signed=True)
    return raw_pitch * scale_deg_per_lsb


def _as_bool(value: object) -> bool:
    """As bool."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def _parse_int(value: object) -> int:
    """Parse int."""
    return int(str(value).strip(), 0)


def _ensure_runtime_dirs() -> None:
    """Ensure runtime dirs."""
    ros_log_dir = os.environ.get("ROS_LOG_DIR")
    if not ros_log_dir:
        ros_log_dir = "/tmp/exo-control-ros-log"
        os.environ["ROS_LOG_DIR"] = ros_log_dir
    os.makedirs(ros_log_dir, exist_ok=True)


class CandumpReceiver:
    """Run candump with a CAN-ID filter and read its stdout."""

    def __init__(
        self,
        interface: str,
        can_id: int,
        filter_mask: int = CAN_FILTER_MASK,
        candump_path: str = "candump",
        max_read_bytes: int = 4096,
        max_lines: int = 256,
    ) -> None:
        """Initialize configuration and owned resources."""
        self.interface = interface
        self.can_id = can_id
        self.filter_mask = filter_mask
        self.candump_path = candump_path
        self.max_read_bytes = max(1, int(max_read_bytes))
        self.max_lines = max(1, int(max_lines))
        self._process: subprocess.Popen[bytes] | None = None
        self._buffer = bytearray()
        self._nonblocking_fd: int | None = None

    def open(self) -> None:
        """Open the configured transport."""
        filter_expression = f"{self.can_id:03X}:{self.filter_mask:03X}"
        command = [
            self.candump_path,
            "-L",
            "-t",
            "z",
            f"{self.interface},{filter_expression}",
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Cannot find candump executable: {self.candump_path}. "
                "Install it with: sudo apt install can-utils"
            ) from exc

        time.sleep(0.05)
        if self._process.poll() is not None:
            return_code = self._process.returncode
            self.close()
            raise RuntimeError(
                f"candump failed to start on {self.interface} "
                f"(exit code {return_code}). Is the interface up?"
            )

    def read_available(self) -> list[bytes]:
        """Read bounded available bytes without blocking on partial lines."""
        if self._process is None or self._process.stdout is None:
            return []

        stdout = self._process.stdout
        fd = stdout.fileno()
        if self._nonblocking_fd != fd:
            os.set_blocking(fd, False)
            self._nonblocking_fd = fd

        bytes_read = 0
        while bytes_read < self.max_read_bytes:
            ready, _, _ = select.select([fd], [], [], 0.0)
            if not ready:
                break
            try:
                chunk = os.read(fd, self.max_read_bytes - bytes_read)
            except BlockingIOError:
                break
            if not chunk:
                break
            self._buffer.extend(chunk)
            bytes_read += len(chunk)

        lines: list[bytes] = []
        while len(lines) < self.max_lines:
            nl = self._buffer.find(b"\n")
            if nl < 0:
                break
            lines.append(bytes(self._buffer[: nl + 1]))
            del self._buffer[: nl + 1]

        if len(self._buffer) > self.max_read_bytes:
            del self._buffer[:-self.max_read_bytes]
        return lines

    def poll(self) -> int | None:
        """Return candump's exit code when it has stopped."""
        return None if self._process is None else self._process.poll()

    def close(self) -> None:
        """Close owned resources."""
        self._buffer.clear()
        self._nonblocking_fd = None
        if self._process is None:
            return
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        if self._process.stdout is not None:
            self._process.stdout.close()
        self._process = None


class Mti670CanReceiver(Node):
    """Receive only the configured MTi-670 standard CAN frame."""

    def __init__(self) -> None:
        """Initialize configuration and owned resources."""
        super().__init__("mti670_can_receiver")

        self.declare_parameter("can_interface", "can0")
        self.declare_parameter("can_id", EULER_CAN_ID)
        self.declare_parameter("filter_mask", CAN_FILTER_MASK)
        self.declare_parameter("candump_path", "candump")
        self.declare_parameter("poll_hz", 200.0)
        self.declare_parameter("log_hz", 1.0)
        self.declare_parameter("pitch_topic", "/mti670/pitch")
        self.declare_parameter(
            "scale_deg_per_lsb",
            EULER_SCALE_DEG_PER_LSB,
        )

        interface = str(self.get_parameter("can_interface").value)
        self.can_id = _parse_int(self.get_parameter("can_id").value)
        filter_mask = _parse_int(self.get_parameter("filter_mask").value)
        candump_path = str(self.get_parameter("candump_path").value)
        poll_hz = float(self.get_parameter("poll_hz").value)
        self.log_hz = max(float(self.get_parameter("log_hz").value), 0.0)
        pitch_topic = str(self.get_parameter("pitch_topic").value)
        self.scale = float(self.get_parameter("scale_deg_per_lsb").value)

        if not 0 <= self.can_id <= CAN_FILTER_MASK:
            raise ValueError(
                f"can_id must be an 11-bit value, got {self.can_id}"
            )
        if not 0 <= filter_mask <= CAN_FILTER_MASK:
            raise ValueError(
                f"filter_mask must be an 11-bit value, got {filter_mask}"
            )

        self._received = 0
        self._last_status_time = time.monotonic()
        self._last_status_count = 0
        self._last_bad_payload_time = 0.0
        self._stopped_logged = False

        self.pitch_pub = self.create_publisher(
            Float32,
            pitch_topic,
            qos_profile_sensor_data,
        )

        self.bus = CandumpReceiver(
            interface=interface,
            can_id=self.can_id,
            filter_mask=filter_mask,
            candump_path=candump_path,
        )
        self.bus.open()

        self.create_timer(1.0 / max(poll_hz, 1.0), self._poll)
        self.get_logger().info(
            f"Listening with candump: interface={interface} "
            f"CAN ID=0x{self.can_id:03X} "
            f"filter=0x{filter_mask:03X} "
            f"pitch_topic={pitch_topic}"
        )
        self.get_logger().info(
            "This node receives only; it does not transmit CAN data."
        )

    def _poll(self) -> None:
        """Poll."""
        for line in self.bus.read_available():
            self._handle_line(line)

        return_code = self.bus.poll()
        if return_code is not None and not self._stopped_logged:
            self.get_logger().error(
                f"candump stopped on the CAN interface "
                f"(exit code {return_code})"
            )
            self._stopped_logged = True

        self._log_status()

    def _handle_line(self, line: bytes) -> None:
        """Handle line."""
        frame = parse_candump_line(line)
        if frame is None or frame.can_id != self.can_id:
            return

        self._received += 1
        if len(frame.data) < 4:
            now = time.monotonic()
            if now - self._last_bad_payload_time >= 1.0:
                self.get_logger().warning(
                    f"CAN ID 0x{self.can_id:03X} payload has "
                    f"{len(frame.data)} bytes; expected at least 4"
                )
                self._last_bad_payload_time = now
            return

        msg = Float32()
        msg.data = decode_pitch_angle(frame.data, self.scale)
        self.pitch_pub.publish(msg)

    def _log_status(self) -> None:
        """Log status."""
        if self.log_hz <= 0.0:
            return
        now = time.monotonic()
        elapsed = now - self._last_status_time
        if elapsed < 1.0 / self.log_hz:
            return
        count = self._received - self._last_status_count
        rate = count / elapsed
        self.get_logger().info(
            f"ID 0x{self.can_id:03X}: {rate:.1f} frame/s "
            f"total={self._received}"
        )
        self._last_status_time = now
        self._last_status_count = self._received

    def destroy_node(self) -> bool:
        """Release owned resources before destroying the ROS node."""
        self.bus.close()
        return super().destroy_node()


def main(args: list[str] | None = None) -> int:
    """Run the ROS node until shutdown."""
    _ensure_runtime_dirs()
    if rclpy is None:
        raise RuntimeError(
            "ROS 2 runtime is required to run this node"
        ) from _ROS_IMPORT_ERROR
    rclpy.init(args=args)
    node = None
    try:
        node = Mti670CanReceiver()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        return 0
    except Exception as exc:
        print(f"Failed to start MTi-670 CAN receiver: {exc}", file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
