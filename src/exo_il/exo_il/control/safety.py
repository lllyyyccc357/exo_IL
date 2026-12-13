import numpy as np
from ..contracts import TorqueCommand, ns
from ..config import Config


class IndependentSafetyLayer:
    """Independent of policy. Watchdogs ramp toward zero. Emergency/nonfinite
    commands hard cut to zero and latch fault; hard cuts override slew limits.
    Reset requires explicit reset_fault=True while the triggering input is safe.
    """
    def __init__(self, config=None):
        self.config = config or Config()
        self.previous = np.zeros(2)
        self.last_time = None
        self.fault_latched = False

    def apply(self, requested, t_now, *, last_imu_ns, last_slow_ns, emergency=False, reset_fault=False):
        now = int(ns(t_now))
        if self.last_time is not None and now <= self.last_time:
            raise ValueError("safety timestamps must strictly increase")
        dt = 0. if self.last_time is None else (now-self.last_time)*1e-9
        requested = np.asarray(requested, dtype=float)
        if requested.shape != (2,):
            raise ValueError("torque must have two joints")
        bad = not np.isfinite(requested).all()
        if emergency or bad:
            self.fault_latched = True
        elif reset_fault:
            self.fault_latched = False
        reason = 'ok'
        if self.fault_latched:
            out = np.zeros(2)
            reason = 'emergency' if emergency else 'fault'
        else:
            stale_imu = last_imu_ns is None or not 0 <= now-int(ns(last_imu_ns)) <= self.config.imu_timeout_ns
            stale_slow = last_slow_ns is None or not 0 <= now-int(ns(last_slow_ns)) <= self.config.slow_timeout_ns
            target = requested
            if stale_imu or stale_slow:
                target = np.zeros(2)
                reason = 'imu_timeout' if stale_imu else 'slow_timeout'
            target = np.clip(target, -self.config.torque_limit_nm, self.config.torque_limit_nm)
            delta = self.config.rate_limit_nm_s*dt
            out = self.previous + np.clip(target-self.previous, -delta, delta)
        self.previous, self.last_time = out.copy(), now
        return TorqueCommand(now, out, reason)
