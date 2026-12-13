"""Binary framing protocol and safety validator for Raspberry Pi 5 <-> STM32H7.

Wire format uses little-endian packed structs with a 4-byte magic header,
protocol version, reboot-epoch ``session_id``, uint32 ``sequence`` with modular
wraparound handling, int64 ``valid_until_ns`` deadline, float32 torques, flags,
and CRC16-CCITT (polynomial 0x1021, init 0xFFFF).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
import struct
from typing import Any

import numpy as np

from ..contracts import ns

PROTOCOL_VERSION = 1

CMD_MAGIC = b"EXOC"
TEL_MAGIC = b"EXOT"

# Command flags (uint16 bitmask)
CMD_FLAG_NONE = 0x0000
CMD_FLAG_HANDHELD_ENABLE = 0x0001
CMD_FLAG_RESET_FAULT = 0x0002
CMD_FLAG_SOFT_STOP = 0x0004
CMD_FLAG_ESTOP = 0x0008

# Handheld state bitmask (uint8)
HANDHELD_NONE = 0x00
HANDHELD_ENABLE = 0x01
HANDHELD_WITHDRAW = 0x02
HANDHELD_ESTOP = 0x04

# Handheld edge bitmask (uint8)
EDGE_NONE = 0x00
EDGE_ENABLE_RISING = 0x01
EDGE_WITHDRAW_RISING = 0x02
EDGE_ESTOP_RISING = 0x04

# Telemetry status flags (uint16 bitmask)
TEL_FLAG_IMU_VALID = 0x0001
TEL_FLAG_FSR_PRESENT = 0x0002
TEL_FLAG_FAULT_LATCHED = 0x0004
TEL_FLAG_ESTOP_ACTIVE = 0x0008

# Struct formats (little-endian)
# Command: magic(4s) version(B) mode(B) flags(H) session_id(I) sequence(I)
#          valid_until_ns(q) left_torque(f) right_torque(f) crc16(H) -> 34 bytes
_CMD_BODY_STRUCT = struct.Struct("<4sBBHIIqff")
_CRC_STRUCT = struct.Struct("<H")
CMD_FRAME_SIZE = _CMD_BODY_STRUCT.size + _CRC_STRUCT.size

# Telemetry: magic(4s) version(B) handheld_state(B) handheld_edges(B) reserved(B)
#            status_flags(H) session_id(I) sequence(I) mcu_time_ns(q)
#            imu(12f) enc_pos(2f) enc_vel(2f) meas_torque(2f) fsr(2f) crc16(H)
#            -> 26 + 80 + 2 = 108 bytes
_TEL_BODY_STRUCT = struct.Struct("<4sBBBBHIIq12f2f2f2f2f")
TEL_FRAME_SIZE = _TEL_BODY_STRUCT.size + _CRC_STRUCT.size

_UINT32_MASK = 0xFFFFFFFF
_UINT32_HALF = 0x80000000


class McuMode(IntEnum):
    DISABLED = 0
    STANDBY = 1
    TORQUE = 2
    SOFT_STOP = 3
    ESTOP = 4


class ProtocolError(ValueError):
    """Raised when a binary frame fails framing, version, or CRC checks."""


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    """Compute CRC16-CCITT (FALSE: poly=0x1021, init=0xFFFF, no reflection)."""
    crc = init & 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _check_uint32(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= _UINT32_MASK):
        raise ValueError(f"{name} must be a uint32 in [0, 2^32-1]")
    return value


def _check_uint16(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= 0xFFFF):
        raise ValueError(f"{name} must be a uint16 in [0, 65535]")
    return value


def _check_uint8(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= 0xFF):
        raise ValueError(f"{name} must be a uint8 in [0, 255]")
    return value


@dataclass(frozen=True)
class McuCommandFrame:
    """Pi -> STM32H7 torque & mode command frame."""

    session_id: int
    sequence: int
    valid_until_ns: int
    mode: McuMode
    left_torque_nm: float
    right_torque_nm: float
    flags: int = CMD_FLAG_NONE
    version: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        _check_uint32(self.session_id, "session_id")
        _check_uint32(self.sequence, "sequence")
        _check_uint16(self.flags, "flags")
        _check_uint8(self.version, "version")
        object.__setattr__(self, "valid_until_ns", int(ns(self.valid_until_ns)))
        object.__setattr__(self, "mode", McuMode(int(self.mode)))
        object.__setattr__(self, "left_torque_nm", float(self.left_torque_nm))
        object.__setattr__(self, "right_torque_nm", float(self.right_torque_nm))

    def pack(self) -> bytes:
        body = _CMD_BODY_STRUCT.pack(
            CMD_MAGIC,
            self.version,
            int(self.mode),
            self.flags,
            self.session_id,
            self.sequence,
            self.valid_until_ns,
            self.left_torque_nm,
            self.right_torque_nm,
        )
        crc = crc16_ccitt(body)
        return body + _CRC_STRUCT.pack(crc)

    @classmethod
    def unpack(cls, raw: bytes) -> "McuCommandFrame":
        if len(raw) != CMD_FRAME_SIZE:
            raise ProtocolError(f"expected {CMD_FRAME_SIZE} bytes, got {len(raw)}")
        body = raw[:-2]
        (expected_crc,) = _CRC_STRUCT.unpack(raw[-2:])
        actual_crc = crc16_ccitt(body)
        if actual_crc != expected_crc:
            raise ProtocolError(
                f"CRC mismatch: expected 0x{expected_crc:04X}, got 0x{actual_crc:04X}"
            )
        (
            magic,
            version,
            mode_raw,
            flags,
            session_id,
            sequence,
            valid_until_ns,
            left_torque_nm,
            right_torque_nm,
        ) = _CMD_BODY_STRUCT.unpack(body)
        if magic != CMD_MAGIC:
            raise ProtocolError(f"invalid command magic: {magic!r}")
        if version != PROTOCOL_VERSION:
            raise ProtocolError(f"unsupported protocol version: {version}")
        try:
            mode = McuMode(mode_raw)
        except ValueError as exc:
            raise ProtocolError(f"invalid MCU mode: {mode_raw}") from exc
        return cls(
            session_id=session_id,
            sequence=sequence,
            valid_until_ns=valid_until_ns,
            mode=mode,
            left_torque_nm=left_torque_nm,
            right_torque_nm=right_torque_nm,
            flags=flags,
            version=version,
        )


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    reason: str
    frame: McuCommandFrame | None = None
    watchdog_renewed: bool = False


class McuCommandValidator:
    """MCU-side command validator enforcing CRC, session epoch, sequence, and expiry.

    Safety invariants:
    - Corrupted CRC or malformed frames are rejected without renewing the watchdog.
    - Wrong ``session_id`` (stale reboot epoch) is rejected without renewing the watchdog.
    - Duplicate, replayed, or stale uint32 ``sequence`` numbers are rejected and
      MUST NOT renew the watchdog.
    - Wraparound from ``0xFFFFFFFF`` to ``0x00000000`` is handled via unsigned
      modular arithmetic (delta in ``[1, 2^31 - 1]`` is strictly newer).
    - Expired ``valid_until_ns`` commands are rejected without renewing the watchdog.
    """

    def __init__(
        self,
        expected_session_id: int,
        *,
        watchdog_timeout_ns: int = 50_000_000,
        max_torque_nm: float = 12.0,
        max_horizon_ns: int | None = None,
    ) -> None:
        self.expected_session_id = _check_uint32(expected_session_id, "expected_session_id")
        if watchdog_timeout_ns <= 0:
            raise ValueError("watchdog_timeout_ns must be positive")
        if not math.isfinite(max_torque_nm) or max_torque_nm <= 0:
            raise ValueError("max_torque_nm must be positive finite")
        if max_horizon_ns is not None and int(ns(max_horizon_ns)) <= 0:
            raise ValueError("max_horizon_ns must be positive")
        self.watchdog_timeout_ns = int(ns(watchdog_timeout_ns))
        self.max_torque_nm = float(max_torque_nm)
        self.max_horizon_ns = int(ns(max_horizon_ns)) if max_horizon_ns is not None else None
        self.last_sequence: int | None = None
        self.last_valid_rx_ns: int | None = None
        self.active_valid_until_ns: int | None = None
        self.active_frame: McuCommandFrame | None = None

    def reset_session(self, new_session_id: int) -> None:
        """Start a new reboot epoch; clears sequence, active command, and watchdog state."""
        self.expected_session_id = _check_uint32(new_session_id, "new_session_id")
        self.last_sequence = None
        self.last_valid_rx_ns = None
        self.active_valid_until_ns = None
        self.active_frame = None

    def comms_watchdog_expired(self, now_ns: int) -> bool:
        """Return True if no valid command was received within watchdog_timeout_ns."""
        now = int(ns(now_ns))
        if self.last_valid_rx_ns is None:
            return True
        elapsed = now - self.last_valid_rx_ns
        return elapsed < 0 or elapsed > self.watchdog_timeout_ns

    def command_expired(self, now_ns: int) -> bool:
        """Return True if now_ns is outside the active command's half-open [t_accept, valid_until_ns)."""
        now = int(ns(now_ns))
        if self.last_valid_rx_ns is None or self.active_valid_until_ns is None:
            return True
        if now < self.last_valid_rx_ns:
            return True
        return now >= self.active_valid_until_ns

    def watchdog_expired(self, now_ns: int) -> bool:
        """Return True if EITHER comms watchdog OR active command valid_until_ns has expired."""
        return self.comms_watchdog_expired(now_ns) or self.command_expired(now_ns)

    def execution_valid(self, now_ns: int) -> bool:
        """Return True iff the active command is still valid for execution at MCU now_ns."""
        if self.active_frame is not None and self.active_frame.mode == McuMode.ESTOP:
            return False
        return not self.watchdog_expired(now_ns)

    def validate(self, packet: bytes | McuCommandFrame, now_ns: int) -> ValidationResult:
        now = int(ns(now_ns))
        if isinstance(packet, (bytes, bytearray, memoryview)):
            try:
                frame = McuCommandFrame.unpack(bytes(packet))
            except ProtocolError as exc:
                msg = str(exc)
                reason = "crc_mismatch" if "CRC mismatch" in msg else "invalid_frame"
                return ValidationResult(False, reason, None, False)
        elif isinstance(packet, McuCommandFrame):
            frame = packet
        else:
            return ValidationResult(False, "invalid_frame", None, False)

        if not (math.isfinite(frame.left_torque_nm) and math.isfinite(frame.right_torque_nm)):
            return ValidationResult(False, "non_finite_torque", frame, False)

        if (
            abs(frame.left_torque_nm) > self.max_torque_nm
            or abs(frame.right_torque_nm) > self.max_torque_nm
        ):
            return ValidationResult(False, "torque_out_of_range", frame, False)

        if frame.session_id != self.expected_session_id:
            return ValidationResult(False, "session_mismatch", frame, False)

        if self.last_sequence is not None:
            delta = (frame.sequence - self.last_sequence) & _UINT32_MASK
            if delta == 0:
                return ValidationResult(False, "duplicate_sequence", frame, False)
            if delta >= _UINT32_HALF:
                return ValidationResult(False, "stale_sequence", frame, False)

        # Hard ESTOP bypasses clock-synced valid_until_ns checks (valid_until_ns == 0 is valid)
        # and immediately revokes any active torque execution.
        if frame.mode == McuMode.ESTOP:
            self.last_sequence = frame.sequence
            self.last_valid_rx_ns = now
            self.active_valid_until_ns = 0
            self.active_frame = frame
            return ValidationResult(True, "estop_accepted", frame, False)

        # Half-open validity interval [t_accept, valid_until_ns) in MCU clock domain
        if now >= frame.valid_until_ns:
            return ValidationResult(False, "command_expired", frame, False)

        if self.max_horizon_ns is not None and (frame.valid_until_ns - now) > self.max_horizon_ns:
            return ValidationResult(False, "horizon_exceeded", frame, False)

        self.last_sequence = frame.sequence
        self.last_valid_rx_ns = now
        self.active_valid_until_ns = frame.valid_until_ns
        self.active_frame = frame
        return ValidationResult(True, "ok", frame, True)


@dataclass(frozen=True)
class McuTelemetryFrame:
    """STM32H7 -> Pi telemetry packet.

    Contains dual thigh 6-axis IMU ``(2, 6)`` [left, right], bilateral joint
    encoders (position rad, velocity rad/s), measured torque (N m), handheld
    state & edge bitmasks, and optional FSR readings for logging/evaluation ONLY.
    """

    session_id: int
    sequence: int
    mcu_time_ns: int
    imu: np.ndarray
    encoder_pos_rad: np.ndarray
    encoder_vel_rad_s: np.ndarray
    measured_torque_nm: np.ndarray
    handheld_state: int = HANDHELD_NONE
    handheld_edges: int = EDGE_NONE
    status_flags: int = TEL_FLAG_IMU_VALID
    fsr_newton: np.ndarray | None = None
    version: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        _check_uint32(self.session_id, "session_id")
        _check_uint32(self.sequence, "sequence")
        _check_uint8(self.handheld_state, "handheld_state")
        _check_uint8(self.handheld_edges, "handheld_edges")
        _check_uint16(self.status_flags, "status_flags")
        _check_uint8(self.version, "version")
        object.__setattr__(self, "mcu_time_ns", int(ns(self.mcu_time_ns)))

        imu = np.array(self.imu, dtype=np.float32, copy=True)
        if imu.shape != (2, 6) or not np.isfinite(imu).all():
            raise ValueError(f"imu must be finite shape (2, 6), got {imu.shape}")
        imu.setflags(write=False)
        object.__setattr__(self, "imu", imu)

        for name in ("encoder_pos_rad", "encoder_vel_rad_s", "measured_torque_nm"):
            arr = np.array(getattr(self, name), dtype=np.float32, copy=True)
            if arr.shape != (2,) or not np.isfinite(arr).all():
                raise ValueError(f"{name} must be finite shape (2,), got {arr.shape}")
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

        if self.fsr_newton is not None:
            fsr = np.array(self.fsr_newton, dtype=np.float32, copy=True)
            if fsr.shape != (2,) or not np.isfinite(fsr).all():
                raise ValueError(f"fsr_newton must be finite shape (2,), got {fsr.shape}")
            fsr.setflags(write=False)
            object.__setattr__(self, "fsr_newton", fsr)
            object.__setattr__(self, "status_flags", self.status_flags | TEL_FLAG_FSR_PRESENT)
        else:
            object.__setattr__(self, "status_flags", self.status_flags & ~TEL_FLAG_FSR_PRESENT)

    @property
    def imu_valid(self) -> bool:
        return bool(self.status_flags & TEL_FLAG_IMU_VALID)

    @property
    def fault_latched(self) -> bool:
        return bool(self.status_flags & TEL_FLAG_FAULT_LATCHED)

    @property
    def estop_active(self) -> bool:
        return bool(self.handheld_estop or (self.status_flags & TEL_FLAG_ESTOP_ACTIVE))

    @property
    def handheld_enable(self) -> bool:
        return bool(self.handheld_state & HANDHELD_ENABLE)

    @property
    def handheld_withdraw(self) -> bool:
        return bool(self.handheld_state & HANDHELD_WITHDRAW)

    @property
    def handheld_withdraw_edge(self) -> bool:
        return bool(self.handheld_edges & EDGE_WITHDRAW_RISING)

    @property
    def handheld_estop(self) -> bool:
        return bool(self.handheld_state & HANDHELD_ESTOP)

    @property
    def handheld_estop_edge(self) -> bool:
        return bool(self.handheld_edges & EDGE_ESTOP_RISING)

    def pack(self) -> bytes:
        fsr_vals = (
            (float(self.fsr_newton[0]), float(self.fsr_newton[1]))
            if self.fsr_newton is not None
            else (0.0, 0.0)
        )
        body = _TEL_BODY_STRUCT.pack(
            TEL_MAGIC,
            self.version,
            self.handheld_state,
            self.handheld_edges,
            0,
            self.status_flags,
            self.session_id,
            self.sequence,
            self.mcu_time_ns,
            *[float(v) for v in self.imu.reshape(12)],
            float(self.encoder_pos_rad[0]),
            float(self.encoder_pos_rad[1]),
            float(self.encoder_vel_rad_s[0]),
            float(self.encoder_vel_rad_s[1]),
            float(self.measured_torque_nm[0]),
            float(self.measured_torque_nm[1]),
            fsr_vals[0],
            fsr_vals[1],
        )
        return body + _CRC_STRUCT.pack(crc16_ccitt(body))

    @classmethod
    def unpack(cls, raw: bytes) -> "McuTelemetryFrame":
        if len(raw) != TEL_FRAME_SIZE:
            raise ProtocolError(f"expected {TEL_FRAME_SIZE} bytes, got {len(raw)}")
        body = raw[:-2]
        (expected_crc,) = _CRC_STRUCT.unpack(raw[-2:])
        actual_crc = crc16_ccitt(body)
        if actual_crc != expected_crc:
            raise ProtocolError(
                f"CRC mismatch: expected 0x{expected_crc:04X}, got 0x{actual_crc:04X}"
            )
        unpacked = _TEL_BODY_STRUCT.unpack(body)
        magic = unpacked[0]
        version = unpacked[1]
        handheld_state = unpacked[2]
        handheld_edges = unpacked[3]
        # unpacked[4] is reserved
        status_flags = unpacked[5]
        session_id = unpacked[6]
        sequence = unpacked[7]
        mcu_time_ns = unpacked[8]
        if magic != TEL_MAGIC:
            raise ProtocolError(f"invalid telemetry magic: {magic!r}")
        if version != PROTOCOL_VERSION:
            raise ProtocolError(f"unsupported protocol version: {version}")

        imu = np.array(unpacked[9:21], dtype=np.float32).reshape(2, 6)
        enc_pos = np.array(unpacked[21:23], dtype=np.float32)
        enc_vel = np.array(unpacked[23:25], dtype=np.float32)
        meas_torque = np.array(unpacked[25:27], dtype=np.float32)
        fsr_raw = np.array(unpacked[27:29], dtype=np.float32)
        fsr = fsr_raw if (status_flags & TEL_FLAG_FSR_PRESENT) else None
        return cls(
            session_id=session_id,
            sequence=sequence,
            mcu_time_ns=mcu_time_ns,
            imu=imu,
            encoder_pos_rad=enc_pos,
            encoder_vel_rad_s=enc_vel,
            measured_torque_nm=meas_torque,
            handheld_state=handheld_state,
            handheld_edges=handheld_edges,
            status_flags=status_flags,
            fsr_newton=fsr,
            version=version,
        )

    def to_controller_inputs(self, t_arrival_ns: int | None = None) -> dict[str, Any]:
        """Extract controller-safe inputs. Never includes evaluation-only FSR."""
        physical_estop = self.estop_active
        edge_estop_rising = self.handheld_estop_edge
        mcu_fault_latched = self.fault_latched
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "sequence": self.sequence,
            "mcu_time_ns": self.mcu_time_ns,
            "imu": self.imu.astype(float, copy=True),
            "imu_valid": self.imu_valid,
            "encoder_pos_rad": self.encoder_pos_rad.astype(float, copy=True),
            "encoder_vel_rad_s": self.encoder_vel_rad_s.astype(float, copy=True),
            "measured_torque_nm": self.measured_torque_nm.astype(float, copy=True),
            "handheld_enable": self.handheld_enable,
            "withdraw": self.handheld_withdraw or self.handheld_withdraw_edge,
            "physical_estop": physical_estop,
            "edge_estop_rising": edge_estop_rising,
            "mcu_fault_latched": mcu_fault_latched,
            "emergency": physical_estop or edge_estop_rising or mcu_fault_latched,
            "handheld_state": self.handheld_state,
            "handheld_edges": self.handheld_edges,
            "status_flags": self.status_flags,
        }
        if t_arrival_ns is not None:
            out["t_arrival_ns"] = int(ns(t_arrival_ns))
        return out

    def to_evaluation_labels(self) -> dict[str, Any]:
        """Extract evaluation/logging-only channels (e.g., FSR)."""
        if self.fsr_newton is None:
            return {}
        return {"fsr_newton": self.fsr_newton.astype(float, copy=True)}


def parse_telemetry_frame(raw: bytes) -> McuTelemetryFrame:
    """Convenience parser for STM32 -> Pi telemetry frames."""
    return McuTelemetryFrame.unpack(raw)
