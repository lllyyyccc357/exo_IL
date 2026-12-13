"""Pure CubeMars AK10-9 V3.0 KV60 Servo and MIT wire codecs."""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from exo_hardware.motor.base import MotorFeedback
from exo_hardware.motor.rs01_protocol import CanFrame

AK10_9_GEAR_RATIO = 9.0
AK10_9_POLE_PAIRS = 21
AK10_9_DEFAULT_KT_OUTPUT = 1.68
CAN_PACKET_SET_DUTY = 0
CAN_PACKET_SET_CURRENT = 1
CAN_PACKET_SET_CURRENT_BRAKE = 2
CAN_PACKET_SET_RPM = 3
CAN_PACKET_SET_POS = 4
CAN_PACKET_SET_ORIGIN_HERE = 5
CAN_PACKET_SET_POS_SPD = 6
MIT_EXTENDED_DISABLED = (
    "Unified V3 extended 0x08 MIT is disabled until verified with its kp/kd/p/v/t codec; "
    "use ak10_9_servo or standard 11-bit ak10_9_mit"
)
CAN_PACKET_SET_MIT = 8
CAN_PACKET_STATUS = 0x29
ERROR_CODES = {0: "none", 1: "motor_over_temp", 2: "over_current", 3: "over_voltage",
               4: "under_voltage", 5: "encoder_fault", 6: "mosfet_over_temp", 7: "motor_stall"}


def _positive(value: float) -> float:
    """Reject invalid physical conversion factors and limits."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError("conversion factors and limits must be positive and finite")
    return value


def _identifier(motor_id: int, packet_id: int, id_mode: str = "extended") -> tuple[int, bool]:
    """Validate an address and select standard or packet-based extended IDs."""
    if not isinstance(motor_id, int) or not 1 <= motor_id <= 255:
        raise ValueError("motor_id must be in 1..255")
    if id_mode not in ("standard", "extended"):
        raise ValueError("id_mode must be standard or extended")
    return ((packet_id << 8) | motor_id, True) if id_mode == "extended" else (motor_id, False)


def frame_servo_current(motor_id: int, current_a: float, max_current_a: float = 60.0) -> CanFrame:
    """Encode clamped signed current in big-endian milliamperes."""
    _positive(max_current_a)
    if not math.isfinite(current_a):
        raise ValueError("current must be finite")
    current = max(-max_current_a, min(max_current_a, current_a))
    identifier, extended = _identifier(motor_id, CAN_PACKET_SET_CURRENT)
    return CanFrame(identifier, struct.pack(">i", int(round(current * 1000.0))), extended)


def frame_servo_torque(motor_id: int, torque_nm: float, kt_output: float = 1.68,
                       max_torque_nm: float = 18.0) -> CanFrame:
    """Convert clamped output torque to current using configurable output Kt."""
    _positive(kt_output)
    _positive(max_torque_nm)
    if not math.isfinite(torque_nm):
        raise ValueError("torque must be finite")
    return frame_servo_current(motor_id, max(-max_torque_nm, min(max_torque_nm, torque_nm)) / kt_output)


def frame_servo_stop(motor_id: int) -> CanFrame:
    """Request zero current and freewheel, never a current-brake command."""
    return frame_servo_current(motor_id, 0.0)


def frame_servo_set_origin(motor_id: int, permanent: bool = False) -> CanFrame:
    """Set the current origin temporarily or permanently."""
    identifier, extended = _identifier(motor_id, CAN_PACKET_SET_ORIGIN_HERE)
    return CanFrame(identifier, bytes([int(permanent)]), extended)


def parse_servo_status_frame(can_id: int, data: bytes, *, extended: bool = True,
                             kt_output: float = 1.68, pole_pairs: int = 21,
                             gear_ratio: float = 9.0) -> MotorFeedback | None:
    """Decode position, electrical RPM, current, signed temperature and error."""
    if not extended or can_id >> 8 != CAN_PACKET_STATUS or not 1 <= can_id & 255 <= 255 or len(data) != 8:
        return None
    for value in (kt_output, pole_pairs, gear_ratio):
        _positive(value)
    pos, speed, current, temp, error = struct.unpack(">hhhbB", data)
    amps = current * 0.01
    return MotorFeedback(can_id & 255, math.radians(pos * 0.1),
                         speed * 10.0 / pole_pairs / gear_ratio * 2 * math.pi / 60,
                         amps * kt_output, float(temp), error, 0, amps,
                         ERROR_CODES.get(error, "unknown"))


@dataclass(frozen=True)
class MitLimits:
    """Finite, ordered MIT command and feedback ranges."""

    p_min: float = -12.5
    p_max: float = 12.5
    v_min: float = -50.0
    v_max: float = 50.0
    kp_min: float = 0.0
    kp_max: float = 500.0
    kd_min: float = 0.0
    kd_max: float = 5.0
    t_min: float = -65.0
    t_max: float = 65.0

    def __post_init__(self) -> None:
        """Validate every paired range before encoding any command."""
        for key in ("p", "v", "kp", "kd", "t"):
            low, high = getattr(self, key + "_min"), getattr(self, key + "_max")
            if not math.isfinite(low) or not math.isfinite(high) or low >= high:
                raise ValueError(f"invalid MIT {key} limits: require finite min < max")


def float_to_uint(value: float, lower: float, upper: float, bits: int) -> int:
    """Clamp then truncate using CubeMars reference unsigned quantization."""
    if not all(math.isfinite(v) for v in (value, lower, upper)) or lower >= upper or bits not in (12, 16):
        raise ValueError("invalid quantization value, range or bit width")
    return int((max(lower, min(upper, value)) - lower) * ((1 << bits) - 1) / (upper - lower))


def uint_to_float(raw: int, lower: float, upper: float, bits: int) -> float:
    """Convert a bounded unsigned wire value into physical units."""
    if bits not in (12, 16) or not isinstance(raw, int) or not 0 <= raw < (1 << bits):
        raise ValueError("invalid unsigned wire value or bit width")
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError("invalid quantization range")
    return raw * (upper - lower) / ((1 << bits) - 1) + lower


def _special(motor_id: int, code: int, id_mode: str) -> CanFrame:
    """Build a MIT lifecycle command in the selected identifier format."""
    if id_mode == "extended":
        raise ValueError(MIT_EXTENDED_DISABLED)
    identifier, extended = _identifier(motor_id, CAN_PACKET_SET_MIT, id_mode)
    return CanFrame(identifier, b"\xff" * 7 + bytes([code]), extended)


def frame_mit_enter(motor_id: int, id_mode: str = "standard") -> CanFrame:
    """Enter MIT control mode."""
    return _special(motor_id, 0xFC, id_mode)


def frame_mit_exit(motor_id: int, id_mode: str = "standard") -> CanFrame:
    """Exit MIT control mode."""
    return _special(motor_id, 0xFD, id_mode)


def frame_mit_zero(motor_id: int, id_mode: str = "standard") -> CanFrame:
    """Set the MIT mechanical zero."""
    return _special(motor_id, 0xFE, id_mode)


def frame_mit_control(motor_id: int, p_des: float, v_des: float, kp: float, kd: float,
                      t_ff: float, limits: MitLimits = MitLimits(), id_mode: str = "standard") -> CanFrame:
    """Pack the canonical p16/v12/kp12/kd12/t12 MIT command."""
    p, v, k, d, t = [float_to_uint(value, getattr(limits, key + "_min"), getattr(limits, key + "_max"), bits)
                     for value, key, bits in ((p_des, "p", 16), (v_des, "v", 12),
                                              (kp, "kp", 12), (kd, "kd", 12), (t_ff, "t", 12))]
    if id_mode == "extended":
        raise ValueError(MIT_EXTENDED_DISABLED)
    identifier, extended = _identifier(motor_id, CAN_PACKET_SET_MIT, id_mode)
    return CanFrame(identifier, bytes([p >> 8, p & 255, v >> 4, ((v & 15) << 4) | (k >> 8),
                                      k & 255, d >> 4, ((d & 15) << 4) | (t >> 8), t & 255]), extended)


def parse_mit_feedback_frame(can_id: int, data: bytes, *, extended: bool = False,
                             limits: MitLimits = MitLimits(), expected_id_mode: str = "standard",
                             temp_offset_c: float = 40.0) -> MotorFeedback | None:
    """Decode a six/eight-byte MIT reply with payload motor addressing.

    Standard replies may use host ID zero or the payload motor ID.
    Unified V3 extended MIT is disabled pending codec verification.
    """
    if expected_id_mode == "extended":
        raise ValueError(MIT_EXTENDED_DISABLED)
    if expected_id_mode not in ("standard", "extended"):
        raise ValueError("expected_id_mode must be standard or extended")
    if not math.isfinite(temp_offset_c):
        raise ValueError("temperature offset must be finite")
    if len(data) not in (6, 8) or not 1 <= data[0] <= 255:
        return None
    mid = data[0]
    if extended != (expected_id_mode == "extended"):
        return None
    valid_ids = ((CAN_PACKET_SET_MIT << 8) | mid,) if extended else (0, mid)
    if can_id not in valid_ids:
        return None
    p = (data[1] << 8) | data[2]
    v = (data[3] << 4) | (data[4] >> 4)
    t = ((data[4] & 15) << 8) | data[5]
    error = data[7] if len(data) == 8 else 0
    return MotorFeedback(mid, uint_to_float(p, limits.p_min, limits.p_max, 16),
                         uint_to_float(v, limits.v_min, limits.v_max, 12),
                         uint_to_float(t, limits.t_min, limits.t_max, 12),
                         data[6] - temp_offset_c if len(data) == 8 else 0.0,
                         error, 8, fault_name=ERROR_CODES.get(error, "unknown"))
