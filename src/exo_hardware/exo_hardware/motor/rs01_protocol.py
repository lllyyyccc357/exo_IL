#!/usr/bin/env python3
"""RobStride RS01 private CAN protocol helpers (extended frame)."""

from __future__ import annotations


import struct
import math
from dataclasses import dataclass, field

# Position / MIT ranges from RS01 manual
P_MIN, P_MAX = -12.57, 12.57
V_MIN, V_MAX = -44.0, 44.0
KP_MIN, KP_MAX = 0.0, 500.0
KD_MIN, KD_MAX = 0.0, 5.0
T_MIN, T_MAX = -17.0, 17.0

# Parameter indices (通信类型 18)
IDX_RUN_MODE = 0x7005
IDX_LOC_REF = 0x7016
IDX_LIMIT_SPD = 0x7017
IDX_LIMIT_CUR = 0x7018

# run_mode values
MODE_MOTION = 0  # 运控
MODE_PP = 1
MODE_SPEED = 2
MODE_CURRENT = 3
MODE_CSP = 5

MASTER_ID_DEFAULT = 0xFD


def float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    """Clamp and quantize a finite command to its unsigned wire value."""
    if not math.isfinite(x):
        raise ValueError("CAN command must be finite")
    x = max(x_min, min(x_max, x))
    span = x_max - x_min
    return int((x - x_min) * ((1 << bits) - 1) / span)


def uint_to_float(x: int, x_min: float, x_max: float, bits: int) -> float:
    """Convert a quantized unsigned wire value to physical units."""
    span = x_max - x_min
    return float(x) * span / ((1 << bits) - 1) + x_min


def pack_ext_id(comm_type: int, data16: int, motor_id: int) -> int:
    """29-bit extended CAN ID: [type:5 | data:16 | motor_id:8]."""
    return (
        ((comm_type & 0x1F) << 24)
        | ((data16 & 0xFFFF) << 8)
        | (motor_id & 0xFF)
    )


def unpack_ext_id(can_id: int) -> tuple[int, int, int]:
    """Return (comm_type, data16, motor_id_field)."""
    return ((can_id >> 24) & 0x1F), ((can_id >> 8) & 0xFFFF), (can_id & 0xFF)


@dataclass
class MotorFeedback:
    """Decoded RS01 feedback in SI units."""

    motor_id: int
    position: float  # rad
    velocity: float  # rad/s
    torque: float  # Nm
    temperature_c: float
    faults: int = 0
    mode: int = 0


def parse_feedback_frame(can_id: int, data: bytes) -> MotorFeedback | None:
    """
    通信类型 2/24：电机反馈数据.

    Reply ID layout (from bus captures + manual):
      type=2/24, data16 high bits = faults/mode, low byte = motor CAN ID,
      bit7..0 of ID = host (0xFD).
    """
    comm, data16, host = unpack_ext_id(can_id)
    if comm not in (0x2, 0x18):
        return None
    if len(data) < 8:
        return None
    motor_id = data16 & 0xFF
    faults = (data16 >> 8) & 0x3F
    mode = (data16 >> 14) & 0x3
    pos_u = (data[0] << 8) | data[1]
    vel_u = (data[2] << 8) | data[3]
    tau_u = (data[4] << 8) | data[5]
    temp_u = (data[6] << 8) | data[7]
    return MotorFeedback(
        motor_id=motor_id,
        position=uint_to_float(pos_u, P_MIN, P_MAX, 16),
        velocity=uint_to_float(vel_u, V_MIN, V_MAX, 16),
        torque=uint_to_float(tau_u, T_MIN, T_MAX, 16),
        temperature_c=temp_u / 10.0,
        faults=faults,
        mode=mode,
    )


@dataclass
class CanFrame:
    """Classic CAN identifier and up to eight payload bytes."""

    can_id: int
    data: bytes  # len 0..8
    # Preserve legacy identifier/payload equality; inspect extended explicitly.
    extended: bool = field(default=True, compare=False)

    def __post_init__(self) -> None:
        """Post init."""
        if not isinstance(self.can_id, int) or not 0 <= self.can_id <= (0x1FFFFFFF if self.extended else 0x7FF):
            raise ValueError("CAN identifier out of range for frame format")
        if len(self.data) > 8:
            raise ValueError("CAN data max 8 bytes")
        self.data = bytes(self.data)


def frame_enable(
    motor_id: int, master_id: int = MASTER_ID_DEFAULT
) -> CanFrame:
    """通信类型 3：电机使能运行."""
    return CanFrame(pack_ext_id(0x3, master_id, motor_id), bytes(8))


def frame_stop(
    motor_id: int,
    master_id: int = MASTER_ID_DEFAULT,
    clear_fault: bool = False,
) -> CanFrame:
    """通信类型 4：电机停止运行."""
    data = bytearray(8)
    if clear_fault:
        data[0] = 1
    return CanFrame(pack_ext_id(0x4, master_id, motor_id), bytes(data))


def frame_set_zero(
    motor_id: int, master_id: int = MASTER_ID_DEFAULT
) -> CanFrame:
    """通信类型 6：设置机械零位."""
    data = bytearray(8)
    data[0] = 1
    return CanFrame(pack_ext_id(0x6, master_id, motor_id), bytes(data))


def frame_write_param_u8(
    motor_id: int, index: int, value: int, master_id: int = MASTER_ID_DEFAULT
) -> CanFrame:
    """通信类型 18：写 uint8 参数（如 run_mode）."""
    data = bytearray(8)
    data[0:2] = struct.pack("<H", index)
    data[4] = value & 0xFF
    return CanFrame(pack_ext_id(0x12, master_id, motor_id), bytes(data))


def frame_write_param_f32(
    motor_id: int, index: int, value: float, master_id: int = MASTER_ID_DEFAULT
) -> CanFrame:
    """通信类型 18：写 float 参数（loc_ref / limit_spd）."""
    if not math.isfinite(value):
        raise ValueError("parameter value must be finite")
    data = bytearray(8)
    data[0:2] = struct.pack("<H", index)
    data[4:8] = struct.pack("<f", float(value))
    return CanFrame(pack_ext_id(0x12, master_id, motor_id), bytes(data))


def frame_motion_control(
    motor_id: int,
    position: float,
    velocity: float = 0.0,
    kp: float = 20.0,
    kd: float = 1.0,
    torque: float = 0.0,
) -> CanFrame:
    """通信类型 1：运控模式（也可用于位置：Kp 跟踪 p_set）."""
    p = float_to_uint(position, P_MIN, P_MAX, 16)
    v = float_to_uint(velocity, V_MIN, V_MAX, 16)
    kp_i = float_to_uint(kp, KP_MIN, KP_MAX, 16)
    kd_i = float_to_uint(kd, KD_MIN, KD_MAX, 16)
    t = float_to_uint(torque, T_MIN, T_MAX, 16)
    data = bytes(
        [
            (p >> 8) & 0xFF,
            p & 0xFF,
            (v >> 8) & 0xFF,
            v & 0xFF,
            (kp_i >> 8) & 0xFF,
            kp_i & 0xFF,
            (kd_i >> 8) & 0xFF,
            kd_i & 0xFF,
        ]
    )
    # torque lives in ID data16 field for type 1
    return CanFrame(pack_ext_id(0x1, t, motor_id), data)


def frame_active_report(
    motor_id: int, master_id: int = MASTER_ID_DEFAULT
) -> CanFrame:
    """Enable type 2/24 feedback using the captured RS01 request payload."""
    return CanFrame(
        pack_ext_id(0x18, master_id, motor_id), bytes([1, 2, 3, 4, 5, 6, 1, 0])
    )


def frame_report_rate(
    motor_id: int, hz: float = 50.0, master_id: int = MASTER_ID_DEFAULT
) -> CanFrame:
    """Set EPScan_time (0x7026), in 10 + (code - 1) * 5 ms units."""
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("report rate must be positive and finite")
    code = max(1, min(65535, round((1000.0 / hz - 10.0) / 5.0) + 1))
    return CanFrame(
        pack_ext_id(0x12, master_id, motor_id),
        struct.pack("<H2xH2x", 0x7026, code),
    )


def decode_feedback_frame(can_id: int, data: bytes) -> MotorFeedback | None:
    """Decode a classic extended RS01 feedback frame with strict wire bounds."""
    if not 0 <= can_id <= 0x1FFFFFFF or len(data) != 8:
        return None
    return parse_feedback_frame(can_id, data)
