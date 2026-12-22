"""Read grip and downforce off the corners.

At the slowest point of a corner the car is neither braking nor accelerating, so all the
grip is used sideways and

    m v^2 |curvature| = mu(load) * load,     load = m g + 1/2 rho ClA v^2

Slow corners fix the tyre grip mu, fast corners fix the downforce ClA.
"""
import numpy as np
from scipy.optimize import least_squares

from .sim import Car, corner_limit


def apexes(lap, window=60.0, top_speed=75.0):
    """Points where the measured speed has a local minimum: (index, slice of nearby indices)."""
    n, w = len(lap.v), int(round(window / lap.track.ds))
    v = np.convolve(np.r_[lap.v[-2:], lap.v, lap.v[:2]], np.ones(5) / 5, "valid")
    out = []
    for i in range(n):
        near = np.arange(i - w, i + w + 1) % n
        if v[i] == v[near].min() and v[i] < top_speed and v[near].max() > v[i] + 3:
            out.append((i, near))
    return out


def identify_grip(laps):
    """Fit mu and ClA so the corner speed limit matches measured apex speeds. Robust to outliers."""
    points = [(lap, i, near) for lap in laps for i, near in apexes(lap)]

    def residual(x):
        limit = {lap.key: corner_limit(lap.track, Car(mass=lap.mass, mu=x[0], cla=x[1]), lap.rho) for lap in laps}
        return [np.log(limit[lap.key][near].min() / lap.v[near].min()) for lap, _, near in points]

    s = least_squares(residual, [1.8, 6.0], bounds=([1.0, 1.0], [3.0, 14.0]), loss="soft_l1", f_scale=0.05,
                      diff_step=1e-3)
    return float(s.x[0]), float(s.x[1]), len(points)
