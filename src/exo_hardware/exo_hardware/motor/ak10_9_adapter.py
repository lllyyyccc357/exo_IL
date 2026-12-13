"""CubeMars Servo and MIT implementations of the common motor interface."""
from __future__ import annotations

import math
from typing import Any
from exo_hardware.motor.base import MotorFeedback, MotorProtocolAdapter, MOTOR_PARAMETER_DEFAULTS
from exo_hardware.motor.rs01_protocol import CanFrame
from exo_hardware.motor import ak10_9_protocol as ak


class AK109Adapter(MotorProtocolAdapter):
    """Configure conversion factors once and keep all frame generation pure."""

    def __init__(self, motor_type: str, params: dict[str, Any]) -> None:
        """Validate the selected AK profile before opening any transport."""
        if motor_type not in ("ak10_9_servo", "ak10_9_mit"):
            raise ValueError("invalid AK motor type")
        self.motor_type = motor_type
        self.p = dict(MOTOR_PARAMETER_DEFAULTS, **params)
        for key in ("ak_kt_output", "ak_gear_ratio", "ak_pole_pairs"):
            ak._positive(self.p[key])
        self.id_mode = self.p["ak_mit_id_mode"]
        if self.id_mode == "extended":
            raise ValueError(ak.MIT_EXTENDED_DISABLED)
        if self.id_mode not in ("standard", "extended"):
            raise ValueError("ak_mit_id_mode must be standard or extended")
        if not math.isfinite(self.p["ak_mit_temp_offset_c"]):
            raise ValueError("ak_mit_temp_offset_c must be finite")
        self.limits = ak.MitLimits(**{key: self.p["ak_" + key] for key in ak.MitLimits.__dataclass_fields__})
        if motor_type == "ak10_9_mit" and any(
            not getattr(self.limits, key + "_min") <= 0 <= getattr(self.limits, key + "_max")
            for key in ("p", "v", "kp", "kd", "t")
        ):
            raise ValueError("pure torque MIT limits must include zero for all fields")
        self.needs_probe_to_arm = motor_type == "ak10_9_mit"
        self.needs_standard_can = motor_type == "ak10_9_mit" and self.id_mode == "standard"

    def startup_frames(self, motor_id: int) -> list[CanFrame]:
        """Initialize Servo at zero current or leave MIT control mode."""
        return [ak.frame_servo_stop(motor_id)] if self.motor_type == "ak10_9_servo" else [ak.frame_mit_exit(motor_id, self.id_mode)]

    def enable_frames(self, motor_id: int) -> list[CanFrame]:
        """Servo accepts current directly; MIT requires an enter command."""
        return [] if self.motor_type == "ak10_9_servo" else [ak.frame_mit_enter(motor_id, self.id_mode)]

    def torque_frame(self, motor_id: int, torque_nm: float) -> CanFrame:
        """Encode pure output torque with no position or velocity gains."""
        if self.motor_type == "ak10_9_servo":
            return ak.frame_servo_torque(motor_id, torque_nm, self.p["ak_kt_output"])
        return ak.frame_mit_control(motor_id, 0, 0, 0, 0, torque_nm, self.limits, self.id_mode)

    def probe_frame(self, motor_id: int) -> CanFrame:
        """Request MIT feedback with zero gains and zero feedforward torque."""
        return self.torque_frame(motor_id, 0.0)

    def stop_frames(self, motor_id: int) -> list[CanFrame]:
        """Freewheel Servo; send zero then exit for MIT."""
        if self.motor_type == "ak10_9_servo":
            return [ak.frame_servo_stop(motor_id)]
        return [self.torque_frame(motor_id, 0), ak.frame_mit_exit(motor_id, self.id_mode)]

    def parse_feedback(self, frame: CanFrame, allowed_ids: tuple[int, ...]) -> MotorFeedback | None:
        """Decode the selected protocol and filter payload motor addresses."""
        if self.motor_type == "ak10_9_servo":
            fb = ak.parse_servo_status_frame(frame.can_id, frame.data, extended=frame.extended,
                                             kt_output=self.p["ak_kt_output"], pole_pairs=self.p["ak_pole_pairs"],
                                             gear_ratio=self.p["ak_gear_ratio"])
        else:
            fb = ak.parse_mit_feedback_frame(frame.can_id, frame.data, extended=frame.extended,
                                             limits=self.limits, expected_id_mode=self.id_mode,
                                             temp_offset_c=self.p["ak_mit_temp_offset_c"])
        return fb if fb is not None and fb.motor_id in allowed_ids else None
