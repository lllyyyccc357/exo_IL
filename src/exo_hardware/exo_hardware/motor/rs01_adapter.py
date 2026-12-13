"""Thin RS01 adapter preserving the existing wire codec and lifecycle."""
from __future__ import annotations

from typing import Any
from exo_hardware.motor.base import MotorFeedback, MotorProtocolAdapter
from exo_hardware.motor import rs01_protocol as rs


class RS01Adapter(MotorProtocolAdapter):
    """Retain RS01 host addressing, initialization order and pure torque."""

    motor_type = "rs01"

    def __init__(self, params: dict[str, Any]) -> None:
        """Capture the existing host address and feedback rate."""
        self.master_id = params.get("master_id", rs.MASTER_ID_DEFAULT)
        self.report_hz = params.get("report_hz", 50.0)

    def startup_frames(self, motor_id: int) -> list[rs.CanFrame]:
        """Stop, select motion mode, and configure active reporting."""
        return [rs.frame_stop(motor_id, self.master_id),
                rs.frame_write_param_u8(motor_id, rs.IDX_RUN_MODE, rs.MODE_MOTION, self.master_id),
                rs.frame_report_rate(motor_id, self.report_hz, self.master_id),
                rs.frame_active_report(motor_id, self.master_id)]

    def enable_frames(self, motor_id: int) -> list[rs.CanFrame]:
        """Encode the existing RS01 enable command."""
        return [rs.frame_enable(motor_id, self.master_id)]

    def torque_frame(self, motor_id: int, torque_nm: float) -> rs.CanFrame:
        """Encode pure torque with all position gains zero."""
        return rs.frame_motion_control(motor_id, 0.0, 0.0, 0.0, 0.0, torque_nm)

    def stop_frames(self, motor_id: int) -> list[rs.CanFrame]:
        """Send zero torque followed by the RS01 stop command."""
        return [self.torque_frame(motor_id, 0.0), rs.frame_stop(motor_id, self.master_id)]

    def parse_feedback(self, frame: rs.CanFrame, allowed_ids: tuple[int, ...]) -> MotorFeedback | None:
        """Decode only extended RS01 feedback addressed to this host."""
        if not frame.extended or frame.can_id & 255 != self.master_id:
            return None
        fb = rs.decode_feedback_frame(frame.can_id, frame.data)
        if fb is None or fb.motor_id not in allowed_ids:
            return None
        return MotorFeedback(fb.motor_id, fb.position, fb.velocity, fb.torque,
                             fb.temperature_c, fb.faults, fb.mode)
