"""Read power and drag straight off the telemetry.

On a full-throttle straight the force balance is

    m * a = P / v  -  1/2 rho CdA v^2  -  rolling resistance  -  weight along the slope

so P and CdA follow from a linear least-squares fit, with no lap simulation involved.
P is shared by every car (2024/2025 engines are within a few per cent); CdA is per lap,
once with DRS closed and once open.
"""
import numpy as np

from .sim import G, Car

ROLL_CLA = 7.0  # m2, rough downforce, used only for the small rolling-resistance term


def samples(lap, half_window=0.6, step=0.25):
    """(speed, dynamic pressure, drs open, net force) at full throttle on near-straight track."""
    c = Car(mass=lap.mass)
    t, v, throttle, drs, dist = lap.channels
    out = []
    for x in np.arange(half_window, t[-1] - half_window, step):
        w = np.abs(t - x) < half_window
        if w.sum() < 5 or throttle[w].min() < 98 or drs[w].min() != drs[w].max():
            continue
        a, u = np.polyfit(t[w] - x, v[w], 1)
        i = int(np.interp(x, t, dist) / dist[-1] * len(lap.v)) % len(lap.v)
        if u < 45 or abs(lap.track.kappa[i]) * u * u > 10:
            continue  # below 160 km/h grip limits the car; above 1 g it is cornering
        q = 0.5 * lap.rho * u * u
        force = c.mass * (a + G * lap.track.slope[i]) + c.c_roll * (c.mass * G + q * ROLL_CLA)
        out.append((u, q, drs[w].all(), force))
    return np.array(out, float)


def identify(laps):
    """Returns power (W), {lap key: (CdA closed, CdA open)} and the fraction of drag DRS removes."""
    rows, force = [], []
    for k, lap in enumerate(laps):
        for u, q, is_open, f in samples(lap):
            r = np.zeros(1 + 2 * len(laps))
            r[0] = 1 / u
            r[1 + 2 * k + int(is_open)] = -q
            rows.append(r)
            force.append(f)
    x = np.linalg.lstsq(np.array(rows), np.array(force), rcond=None)[0]
    cda = {lap.key: (x[1 + 2 * k], x[2 + 2 * k]) for k, lap in enumerate(laps)}
    cut = np.median([1 - o / c for c, o in cda.values() if o > 0 and c > 0])
    return x[0], cda, float(cut)
