"""Calibrate one car on many laps.

1. Power, drag and the DRS effect come from the straights (straights.py).
2. Tyre grip and downforce come from the slowest point of each corner (corners.py).
3. How much of that grip the driver uses to accelerate and to brake is then fitted to whole laps.
"""
import numpy as np
from scipy.optimize import least_squares

from .corners import identify_grip
from .sim import Car, simulate
from .straights import identify

FREE = {  # name: (start, low, high)
    "traction": (0.6, 0.2, 1.0),
    "braking": (0.8, 0.4, 1.0),
}


def predict(lap, params):
    """Simulate a lap; returns speed (m/s), corner speed limit (m/s) and lap time (s)."""
    v, corner, t = simulate(lap.track, Car(mass=lap.mass, **params), lap.rho)
    return dict(v=v, corner=corner, time=t)


def fit(laps, max_nfev=30):
    """One car for all `laps`. Residuals: speed trace in m/s, lap time with 1 % counted as 5 m/s."""
    power, areas, cut = identify(laps)
    cda = float(np.mean([closed for closed, _ in areas.values()]))
    mu, cla, _ = identify_grip(laps)
    names = list(FREE)
    x0, lo, hi = (np.array([FREE[n][i] for n in names]) for i in range(3))

    def unpack(u):
        return dict(zip(names, map(float, lo + u * (hi - lo))), power=float(power), mu=mu, cla=cla, cda=cda, drs=cut)

    def residual(u):
        out = []
        for lap in laps:
            r = predict(lap, unpack(u))
            out.append((r["v"] - lap.v) / np.sqrt(len(lap.v)))
            out.append([500 * (r["time"] / lap.time - 1)])
        return np.concatenate(out) / np.sqrt(len(laps))

    s = least_squares(residual, (x0 - lo) / (hi - lo), bounds=(0, 1), diff_step=0.003,
                      max_nfev=max_nfev, xtol=1e-5, ftol=1e-6)
    return unpack(s.x), areas
