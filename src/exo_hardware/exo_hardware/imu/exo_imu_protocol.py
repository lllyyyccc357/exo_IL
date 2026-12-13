"""
Pure decoders derived from gait_control_system MI1 and wired CAN sources.

MI1: little-endian CANopen/J1939; legacy: big-endian timestamp/quat/gyro/accel.
Output uses ROS SI units and quaternion order (w, x, y, z).
"""

from __future__ import annotations


from dataclasses import dataclass
import math
import struct

LEGACY_IDS = {
    "left": {"timestamp": 0x004, "quat": 0x021, "gyro": 0x031, "accel": 0x033},
    "right": {
        "timestamp": 0x005,
        "quat": 0x022,
        "gyro": 0x032,
        "accel": 0x034,
    },
}


@dataclass(frozen=True)
class Sample:
    """Coherent IMU sample in SI units, quaternion ordered wxyz."""

    acceleration: tuple[float, float, float]
    angular_velocity: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]
    sample_time_us: int | None = None


def decode_mi1(
    protocol: str, node_id: int, can_id: int, extended: bool, data: bytes
) -> tuple[str, str, tuple[float, ...]] | None:
    """Decode wire protocol, field and SI values; ignore unrelated frames."""
    field = None
    if extended and protocol in ("mi1_auto", "mi1_j1939"):
        if can_id & 0xFF != node_id:
            return None
        pgn = (can_id >> 8) & 0x1FFFF
        field = {0xFF34: "accel", 0xFF37: "gyro", 0xFF46: "quat"}.get(pgn)
        wire = "j1939"
        acc_scale, gyro_scale = 0.00048828 * 9.80665, math.radians(0.061035)
    elif not extended and protocol in ("mi1_auto", "mi1_canopen"):
        field = {
            0x180 + node_id: "accel",
            0x280 + node_id: "gyro",
            0x480 + node_id: "quat",
        }.get(can_id)
        wire = "canopen"
        acc_scale, gyro_scale = 0.001 * 9.80665, math.radians(0.1)
    if field is None:
        return None
    if field == "quat":
        if len(data) != 8:
            return None
        values = tuple(v * 0.0001 for v in struct.unpack("<hhhh", data))
    else:
        if len(data) not in (6, 8):
            return None
        scale = acc_scale if field == "accel" else gyro_scale
        values = tuple(v * scale for v in struct.unpack("<hhh", data[:6]))
    return wire, field, values


class ImuAssembler:
    """Assemble coherent samples without reusing published fields."""

    def __init__(
        self,
        protocol: str = "mi1_auto",
        node_id: int = 1,
        legacy_ids: dict[str, int] | None = None,
        max_age: float = 0.15,
        max_span: float = 0.10,
    ) -> None:
        """Initialize configuration and owned resources."""
        if protocol not in (
            "mi1_auto",
            "mi1_j1939",
            "mi1_canopen",
            "legacy_can",
        ):
            raise ValueError("unsupported IMU protocol")
        if not 1 <= node_id <= 126:
            raise ValueError("MI1 node ID must be in 1..126")
        if not all(math.isfinite(v) and v > 0 for v in (max_age, max_span)):
            raise ValueError("field time limits must be positive and finite")
        self.protocol, self.node_id = protocol, node_id
        self.ids = legacy_ids or LEGACY_IDS["left"]
        if len(set(self.ids.values())) != 4 or any(
            not 0 <= i <= 0x7FF for i in self.ids.values()
        ):
            raise ValueError(
                "legacy IDs must be four distinct standard CAN IDs"
            )
        self.max_age, self.max_span = max_age, max_span
        self.fields = {}
        self.times = {}
        self.sample_time_us = None
        self.wire = None
        self.last_error = ""
        self.last_sample_at = None

    def feed(
        self, can_id: int, extended: bool, data: bytes, now: float
    ) -> Sample | None:
        """Assemble coherent CAN fields into a validated SI sample."""
        if self.protocol == "legacy_can":
            if extended or can_id not in self.ids.values():
                return None
            field = next(k for k, v in self.ids.items() if v == can_id)
            if field == "timestamp":
                if len(data) < 4:
                    return None
                self.fields.clear()
                self.times.clear()
                self.sample_time_us = struct.unpack(">I", data[:4])[0]
                self.timestamp_at = now
                return None
            # Legacy timestamp starts a sample; prevent cross-cycle field
            # mixing.
            if (
                self.sample_time_us is None
                or now - self.timestamp_at > self.max_age
            ):
                return None
            needed = 8 if field == "quat" else 6
            if len(data) not in (needed, 8):
                return None
            scale = {
                "quat": 1 / 32767.0,
                "gyro": 2.0**-9,
                "accel": 2.0**-8,
            }[field]
            values = tuple(
                v * scale
                for v in struct.unpack(
                    ">hhhh" if field == "quat" else ">hhh", data[:needed]
                )
            )
        else:
            decoded = decode_mi1(
                self.protocol, self.node_id, can_id, extended, data
            )
            if decoded is None:
                return None
            wire, field, values = decoded
            # Auto locks to the first protocol, never combines CANopen and
            # J1939.
            if self.wire is not None and wire != self.wire:
                self.last_error = "mixed_protocol_rejected"
                return None
            self.wire = wire
        self.fields[field] = values
        self.times[field] = now
        if set(self.fields) != {"accel", "gyro", "quat"}:
            return None
        times = list(self.times.values())
        if (
            now - min(times) > self.max_age
            or max(times) - min(times) > self.max_span
        ):
            self.last_error = "incoherent_fields"
            return None
        acc, gyro, quat = (self.fields[k] for k in ("accel", "gyro", "quat"))
        timestamp = self.sample_time_us
        self.fields.clear()
        self.times.clear()
        self.sample_time_us = None
        norm = math.sqrt(sum(v * v for v in quat))
        acc_g = math.sqrt(sum(v * v for v in acc)) / 9.80665
        if not (
            0.5 <= norm <= 1.5
            and 0.2 <= acc_g <= 6.0
            and max(abs(v) for v in gyro) <= math.radians(800)
        ):
            self.last_error = "invalid_sample_range"
            return None
        self.last_error = ""
        self.last_sample_at = now
        return Sample(acc, gyro, tuple(v / norm for v in quat), timestamp)


def quaternion_to_euler(
    q: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Return roll, pitch, yaw in radians in the sensor's configured axes."""
    w, x, y, z = q
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )
