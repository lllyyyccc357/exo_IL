import numpy as np
from .templates import PeriodicSplineTemplate


class AssistanceDecoder:
    def __init__(self, residual_limit_nm=1.0):
        self.flat, self.stair = PeriodicSplineTemplate.flat(), PeriodicSplineTemplate.stair()
        self.rho = np.broadcast_to(np.asarray(residual_limit_nm, float), (2,)).copy()
        if not np.isfinite(self.rho).all() or np.any(self.rho < 0):
            raise ValueError("nonnegative finite residual limits required")

    def decode(self, phase, parameters, gate):
        phase, p, g = np.asarray(phase), np.asarray(parameters), np.asarray(gate)
        if phase.shape != (2,) or p.shape != (2, 4) or g.shape != (2,):
            raise ValueError("invalid decoder dimensions")
        if not all(np.isfinite(v).all() for v in (phase, p, g)):
            raise ValueError("nonfinite decoder input")
        if np.any((g < 0) | (g > 1)) or np.any((p[:, 0] < 0) | (p[:, 0] > 1)) or np.any(p[:, 1] < 0):
            raise ValueError("invalid gate, mixture or amplitude")
        w, a, d, r = p.T
        return g*(a*((1-w)*self.flat(phase+d)+w*self.stair(phase+d))+self.rho*np.tanh(r))
