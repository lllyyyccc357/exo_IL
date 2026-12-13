import numpy as np


class PeriodicSplineTemplate:
    """Periodic cubic Hermite spline with centered periodic slopes (C1).
    Dimensionless illustrative profiles, not clinically calibrated torque curves.
    """
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)
        if self.values.ndim != 1 or len(self.values) < 4 or not np.isfinite(self.values).all():
            raise ValueError("at least four finite periodic knots required")
        self.slopes = (np.roll(self.values, -1)-np.roll(self.values, 1))/2

    @classmethod
    def flat(cls):
        return cls([0, .5, 1, .4, 0, -.5, -.7, -.3])

    @classmethod
    def stair(cls):
        return cls([.2, .9, 1, .7, .1, -.6, -.9, -.4])

    def __call__(self, phase):
        x = np.mod(phase, 1)*len(self.values)
        i = np.floor(x).astype(int) % len(self.values)
        u = x-np.floor(x)
        j = (i+1) % len(self.values)
        return ((2*u**3-3*u**2+1)*self.values[i] + (u**3-2*u**2+u)*self.slopes[i]
                + (-2*u**3+3*u**2)*self.values[j] + (u**3-u**2)*self.slopes[j])

    def boundary_error(self, eps=1e-6):
        value = abs(float(self(eps)-self(1-eps)))
        derivative = abs(float((self(eps)-self(0))/eps-(self(1)-self(1-eps))/eps))
        return value, derivative
