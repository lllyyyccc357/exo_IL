from dataclasses import dataclass
import numpy as np
from ..contracts import ns


@dataclass(frozen=True)
class Timestamp:
    value: int
    domain: str

    def __post_init__(self):
        object.__setattr__(self, 'value', ns(self.value))

    def __sub__(self, other):
        if self.domain != other.domain:
            raise ValueError("cannot subtract different clock domains")
        return ns(int(self.value) - int(other.value))


class VirtualClock:
    domain = 'virtual'

    def __init__(self):
        self.now = ns(0)

    def advance_to(self, value):
        value = ns(value)
        if value < self.now:
            raise ValueError("clock cannot move backwards")
        self.now = value
        return self.now


class ClockMapper:
    """Fit paired synchronization events: target = origin_y + scale*(source-origin_x).
    Offset/drift are estimates, not proof of synchronization or network latency.
    """
    def __init__(self, source, target):
        if source == target:
            raise ValueError("mapping requires distinct domains")
        self.source, self.target = source, target
        self.pairs = []

    def observe(self, source: Timestamp, target: Timestamp):
        if (source.domain, target.domain) != (self.source, self.target):
            raise ValueError("incorrect synchronization domains")
        self.pairs.append((int(source.value), int(target.value)))
        self.x0, self.y0 = self.pairs[0]
        x = np.array([p[0]-self.x0 for p in self.pairs], dtype=float)
        y = np.array([p[1]-self.y0 for p in self.pairs], dtype=float)
        if len(set(x)) >= 2:
            self.scale, self.intercept = np.linalg.lstsq(np.column_stack((x, np.ones_like(x))), y, rcond=None)[0]
        else:
            self.scale, self.intercept = 1.0, 0.0
        if self.scale <= 0:
            raise ValueError("nonmonotonic clock mapping")

    @property
    def drift_ppm(self):
        return (self.scale - 1) * 1e6

    @property
    def offset_ns(self):
        return self.y0 - self.x0 + self.intercept

    def map(self, timestamp):
        if not self.pairs:
            raise RuntimeError("clock mapper has no synchronization observations")
        if timestamp.domain != self.source:
            raise ValueError("incorrect source domain")
        value = self.y0 + round(self.scale*(int(timestamp.value)-self.x0) + self.intercept)
        return Timestamp(ns(value), self.target)
