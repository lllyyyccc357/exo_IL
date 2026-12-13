from dataclasses import dataclass, asdict
import json
import math


@dataclass(frozen=True)
class Config:
    fast_period_ns: int = 10_000_000
    slow_period_ns: int = 100_000_000
    slow_latency_ns: int = 20_000_000
    plan_lifetime_ns: int = 300_000_000
    imu_timeout_ns: int = 50_000_000
    slow_timeout_ns: int = 250_000_000
    torque_limit_nm: float = 12.0
    rate_limit_nm_s: float = 60.0
    residual_limit_nm: float = 1.0
    flow_steps: int = 8
    seed: int = 7

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name.endswith('_ns') or name in ('flow_steps', 'seed'):
                if type(value) is not int or value < (0 if name in ('seed', 'slow_latency_ns') else 1):
                    raise ValueError(f"invalid {name}")
            elif not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {name}")
        if self.slow_latency_ns >= self.plan_lifetime_ns:
            raise ValueError("plan expires before computation finishes")

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls(**json.load(f))

    def to_json(self, path):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)
