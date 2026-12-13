"""ROS-independent torque mapping and driver interlocks."""

from __future__ import annotations

from typing import Sequence

import math


def finite_positive(
    name: str, value: float, allow_zero: bool = False
) -> float:
    """Validate a finite positive or explicitly nonnegative setting."""
    value = float(value)
    if (
        not math.isfinite(value)
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        raise ValueError(
            f"{name} must be finite and "
            f'{"nonnegative" if allow_zero else "positive"}'
        )
    return value


def clamp(value: float, lower: float, upper: float) -> float:
    """Clamp a scalar to the inclusive bounds."""
    return max(lower, min(upper, value))


def map_stick_to_torque(
    stick_y: float,
    max_torque_nm: float,
    deadzone: float = 0.05,
    invert: bool = False,
) -> float:
    """Map positive Y to negative torque; the driver applies mounting signs."""
    if not math.isfinite(stick_y):
        raise ValueError("stick value must be finite")
    finite_positive("max_torque_nm", max_torque_nm)
    if not math.isfinite(deadzone) or not 0 <= deadzone < 1:
        raise ValueError("deadzone must be in [0, 1)")
    value = clamp(stick_y, -1.0, 1.0)
    if abs(value) <= deadzone:
        return 0.0
    torque_coefficient = min(max_torque_nm, 17.0)
    return (-1 if not invert else 1) * value * torque_coefficient


def slew_limit(
    target: float, previous: float, max_rate_nm_s: float, elapsed_s: float
) -> float:
    """Rate zero explicitly disables the limiter."""
    if max_rate_nm_s == 0:
        return target
    step = max_rate_nm_s * max(0.0, elapsed_s)
    return clamp(target, previous - step, previous + step)


class TorqueGuard:
    """Atomic dual command, neutral arming, watchdog and latched faults."""

    def __init__(
        self,
        limit: float = 0.5,
        slew: float = 2.0,
        timeout: float = 0.2,
        auto_enable: bool = True,
    ) -> None:
        """Initialize configuration and owned resources."""
        self.limit = finite_positive("torque_limit_nm", limit)
        if self.limit > 17.0:
            raise ValueError("torque_limit_nm exceeds RS01 range 17 Nm")
        self.slew = finite_positive("slew_rate", slew, True)
        self.timeout = finite_positive("command_timeout_s", timeout)
        self.requested = auto_enable
        self.armed = False
        self.fault = ""
        self.command = None
        self.received = None
        self.output = (0.0, 0.0)

    def update(self, values: Sequence[float], now: float) -> None:
        """Accept an atomic dual-motor command at a monotonic timestamp."""
        if len(values) != 2 or not all(math.isfinite(v) for v in values):
            self.invalidate("invalid_command")
            return
        self.command = tuple(
            clamp(float(v), -self.limit, self.limit) for v in values
        )
        self.received = now

    def invalidate(self, reason: str) -> None:
        """Discard the command and latch a fault if already armed."""
        if self.armed:
            self.trip(reason)
        self.command = None
        self.received = None
        self.output = (0.0, 0.0)

    def trip(self, reason: str) -> None:
        """Latch a fault and immediately zero both outputs."""
        self.fault = reason
        self.armed = False
        self.output = (0.0, 0.0)

    def request(self, enabled: bool) -> None:
        """Reset the guard for a new manual enable or disable request."""
        self.requested = enabled
        self.armed = False
        self.fault = ""
        self.command = None
        self.received = None
        self.output = (0.0, 0.0)

    def step(
        self,
        now: float,
        dt: float,
        feedback_ready: bool = True,
        feedback_fault: bool = False,
    ) -> tuple[float, float]:
        """Apply freshness, feedback, neutral arming and slew interlocks."""
        if feedback_fault:
            self.trip("motor_fault")
        if self.armed and not feedback_ready:
            self.trip("feedback_timeout")
        fresh = (
            self.received is not None
            and 0 <= now - self.received <= self.timeout
        )
        if not fresh:
            self.invalidate("command_timeout")
            return self.output
        if self.fault or not self.requested:
            self.output = (0.0, 0.0)
            return self.output
        if not self.armed:
            # Require a new, exactly neutral pair before enabling (also after
            # recovery).
            if feedback_ready and all(abs(v) <= 1e-6 for v in self.command):
                self.armed = True
            return self.output
        self.output = tuple(
            slew_limit(t, p, self.slew, min(dt, self.timeout))
            for t, p in zip(self.command, self.output)
        )
        return self.output
