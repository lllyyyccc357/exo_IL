"""ROS-independent motor interface and profile factory."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
from exo_hardware.motor.rs01_protocol import CanFrame


@dataclass(frozen=True)
class MotorFeedback:
    """Motor measurements at the output shaft, in SI units."""

    motor_id: int
    position: float
    velocity: float
    torque: float
    temperature_c: float
    faults: int
    mode: int
    raw_current_a: float = 0.0
    fault_name: str = ""


MOTOR_PARAMETER_DEFAULTS = dict(
    motor_type="rs01", ak_kt_output=1.68, ak_gear_ratio=9.0, ak_pole_pairs=21,
    ak_mit_id_mode="standard", ak_p_min=-12.5, ak_p_max=12.5,
    ak_v_min=-50.0, ak_v_max=50.0, ak_kp_min=0.0, ak_kp_max=500.0,
    ak_kd_min=0.0, ak_kd_max=5.0, ak_t_min=-65.0, ak_t_max=65.0,
    ak_mit_temp_offset_c=40.0,
)


class MotorProtocolAdapter(ABC):
    """Translate lifecycle, torque and feedback without owning a transport."""

    motor_type: str
    needs_standard_can: bool = False
    needs_probe_to_arm: bool = False

    def probe_frame(self, motor_id: int) -> CanFrame:
        """Reject probing for protocols that do not require a handshake."""
        raise NotImplementedError("this protocol does not require an arming probe")

    @abstractmethod
    def startup_frames(self, motor_id: int) -> list[CanFrame]:
        """Return safe initialization frames."""

    @abstractmethod
    def enable_frames(self, motor_id: int) -> list[CanFrame]:
        """Return frames required to enter torque control."""

    @abstractmethod
    def torque_frame(self, motor_id: int, torque_nm: float) -> CanFrame:
        """Encode output shaft torque."""

    @abstractmethod
    def stop_frames(self, motor_id: int) -> list[CanFrame]:
        """Return zero torque and protocol stop frames."""

    @abstractmethod
    def parse_feedback(self, frame: CanFrame, allowed_ids: tuple[int, ...]) -> MotorFeedback | None:
        """Decode only feedback belonging to the selected motor set."""


def create_motor_adapter(motor_type: str, params: dict[str, Any]) -> MotorProtocolAdapter:
    """Construct an explicitly selected motor protocol or reject its name."""
    if motor_type == "rs01":
        from exo_hardware.motor.rs01_adapter import RS01Adapter
        return RS01Adapter(params)
    if motor_type in ("ak10_9_servo", "ak10_9_mit"):
        from exo_hardware.motor.ak10_9_adapter import AK109Adapter
        return AK109Adapter(motor_type, params)
    raise ValueError(f"Unknown motor_type {motor_type!r}; use rs01, ak10_9_servo or ak10_9_mit")
