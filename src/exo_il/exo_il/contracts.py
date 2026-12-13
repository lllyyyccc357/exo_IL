"""Runtime contracts. Time: signed int64 nanoseconds; torque: N m;
IMU channels: acceleration m/s² then angular velocity rad/s, legs [left, right].
Phase and phase offsets are cycles (one cycle = 2*pi radians).
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping
from types import MappingProxyType
import numpy as np


def ns(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError("timestamp must be an integer number of nanoseconds")
    if not -(2**63) <= int(value) < 2**63:
        raise OverflowError("timestamp outside int64")
    return np.int64(value)


def array(value, shape):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"expected finite array {shape}, got {result.shape}")
    result.setflags(write=False)
    return result


def freeze(value):
    """Own immutable copies so recorded observations cannot change retroactively."""
    if isinstance(value, np.ndarray):
        result = value.copy()
        result.setflags(write=False)
        return result
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value


class GateState(str, Enum):
    IDLE = "IDLE"
    PREPARE = "PREPARE"
    ACTIVE = "ACTIVE"
    WITHDRAW = "WITHDRAW"
    RECOVER = "RECOVER"
    FAULT = "FAULT"


@dataclass(frozen=True)
class SensorPacket:
    packet_id: str
    t_sample: int
    t_ready: int
    clock_domain: str
    values: Any
    valid: bool = True
    dependencies: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ("t_sample", "t_ready"):
            object.__setattr__(self, name, ns(getattr(self, name)))
        if not self.clock_domain or not self.packet_id:
            raise ValueError("packet ID and clock domain required")
        if self.t_ready < self.t_sample:
            raise ValueError("ready precedes sample in the same clock domain")
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
        object.__setattr__(self, "values", freeze(self.values))


@dataclass(frozen=True)
class FeaturePacket(SensorPacket):
    """Feature readiness includes computation completion and every dependency."""


@dataclass(frozen=True)
class ObservationSnapshot:
    t_now: int
    controller_inputs: Mapping[str, Any]
    evaluation_labels: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "t_now", ns(self.t_now))
        object.__setattr__(self, "controller_inputs", freeze(self.controller_inputs))
        object.__setattr__(self, "evaluation_labels", freeze(self.evaluation_labels))


@dataclass(frozen=True)
class GaitEstimate:
    t_ready: int
    phase_unit: np.ndarray
    toe_off_probability: np.ndarray
    motion_logits: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "t_ready", ns(self.t_ready))
        for name, shape in (("phase_unit", (2, 2)), ("toe_off_probability", (2,)), ("motion_logits", (5,))):
            object.__setattr__(self, name, array(getattr(self, name), shape))
        if not np.allclose(np.linalg.norm(self.phase_unit, axis=-1), 1, atol=1e-5):
            raise ValueError("phase must be a unit vector")
        if np.any((self.toe_off_probability < 0) | (self.toe_off_probability > 1)):
            raise ValueError("invalid probability")


@dataclass(frozen=True)
class CandidatePlan:
    plan_id: str
    t_anchor: int
    t_ready: int
    t_expire: int
    control_times_ns: np.ndarray
    candidates: np.ndarray  # [lead left/right, 4 knots, joint left/right, (w,a,d,r)]
    evidence_id: str
    clock_domain: str = "virtual"
    evidence_time_ns: int | None = None
    evidence_dependencies: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ("t_anchor", "t_ready", "t_expire"):
            object.__setattr__(self, name, ns(getattr(self, name)))
        if self.evidence_time_ns is not None:
            ev_t = ns(self.evidence_time_ns)
            if ev_t > self.t_anchor:
                raise ValueError("evidence_time_ns cannot follow plan t_anchor")
            object.__setattr__(self, "evidence_time_ns", ev_t)
        object.__setattr__(self, "evidence_dependencies", tuple(self.evidence_dependencies))
        times = np.array([ns(x) for x in self.control_times_ns], dtype=np.int64)
        if times.shape != (4,) or np.any(times[1:] <= times[:-1]):
            raise ValueError("four strictly increasing absolute control times required")
        if not self.t_anchor <= self.t_ready < self.t_expire or times[0] != self.t_anchor or times[-1] < self.t_expire:
            raise ValueError("inconsistent plan time horizon")
        if not self.plan_id or not self.evidence_id:
            raise ValueError("plan and evidence IDs required")
        times.setflags(write=False)
        object.__setattr__(self, "control_times_ns", times)
        object.__setattr__(self, "candidates", array(self.candidates, (2, 4, 2, 4)))

    def valid_at(self, t_now, clock_domain="virtual"):
        if clock_domain != self.clock_domain:
            raise ValueError("clock mapping required")
        return bool(self.t_ready <= ns(t_now) < self.t_expire)

    def parameters(self, t_now, lead):
        if lead not in (0, 1) or not self.valid_at(t_now):
            raise ValueError("invalid lead or expired/unready plan")
        # Subtract integer origin before float conversion to preserve ns precision.
        x = (self.control_times_ns - self.t_anchor).astype(float)
        return np.array([[np.interp(int(t_now)-int(self.t_anchor), x, self.candidates[lead, :, j, k])
                          for k in range(4)] for j in range(2)])


@dataclass(frozen=True)
class GateDecision:
    t_now: int
    state: GateState
    gate: tuple[float, float]
    plan_id: str | None
    lead: int | None
    reason: str

    def __post_init__(self):
        object.__setattr__(self, "t_now", ns(self.t_now))
        if len(self.gate) != 2 or not all(0 <= g <= 1 for g in self.gate):
            raise ValueError("invalid bilateral gate")


@dataclass(frozen=True)
class TorqueCommand:
    t_now: int
    torque_nm: np.ndarray
    reason: str = "ok"

    def __post_init__(self):
        object.__setattr__(self, "t_now", ns(self.t_now))
        object.__setattr__(self, "torque_nm", array(self.torque_nm, (2,)))
