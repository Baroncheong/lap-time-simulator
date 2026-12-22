"""Quasi-steady-state point-mass lap time simulation.

The car is one mass on a fixed racing line. At every point of the line we know the
largest force the tyres can make, so the fastest lap follows from three steps:

1. corner limit : the speed at which cornering alone uses all the grip
2. forward pass : from each corner exit, accelerate with whatever grip and power is left
3. backward pass: into each corner, brake with whatever grip is left

The lowest of the three speeds at each point is the fastest possible lap.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit

G = 9.81
V_MAX = 120.0  # m/s, numerical cap only


@dataclass(frozen=True)
class Car:
    # Fixed by the 2024/2025 technical regulations
    mass: float = 808.0          # kg: minimum mass with driver (798 in 2024) + about 10 kg fuel
    # Fixed from the TUM F1 car file (Heilmeier et al.)
    c_roll: float = 0.03         # rolling resistance coefficient
    load_sens: float = 0.027     # fractional grip loss per extra 1000 N on each tyre
    # Calibrated on telemetry
    mu: float = 1.8              # tyre grip at 3000 N per tyre
    power: float = 700e3         # W: engine plus electric power reaching the road
    cda: float = 1.2             # m2: drag area, DRS closed
    traction: float = 0.65       # share of the total grip that can be used to accelerate (rear axle only)
    braking: float = 0.8         # share of the total grip that drivers use under braking
    drs: float = 0.3             # fraction of drag removed with DRS open
    cla: float = 7.0             # m2: effective downforce area

    def vector(self):
        return np.array([self.mass, self.power, self.c_roll, self.load_sens,
                         self.mu, self.cla, self.cda, self.traction, self.braking, self.drs])


@dataclass(frozen=True)
class Track:
    name: str
    ds: float              # m between points
    kappa: np.ndarray      # 1/m
    slope: np.ndarray      # rise / run
    drs: np.ndarray        # True where DRS may be open


@njit(cache=True)
def _grip(v, c, q):
    """Total tyre force available (N) and tyre load (N) at speed v; q is half the air density."""
    load = c[0] * G + q * c[5] * v * v
    mu = c[4] * (1.0 - c[3] * (load / 4.0 - 3000.0) / 1000.0)
    return max(mu, 0.3) * load, load


@njit(cache=True)
def _corner(kappa, c, rho):
    out = np.empty(len(kappa))
    for i in range(len(kappa)):  # bisection on speed
        lo, hi = 3.0, V_MAX
        for _ in range(26):
            v = 0.5 * (lo + hi)
            if c[0] * v * v * abs(kappa[i]) <= _grip(v, c, 0.5 * rho)[0]:
                lo = v
            else:
                hi = v
        out[i] = lo
    return out


@njit(cache=True)
def _solve(kappa, slope, drs, ds, c, rho):
    m, power, c_roll, _, _, _, cda, traction, braking, drs_cut = c
    n = len(kappa)
    q = 0.5 * rho
    corner = _corner(kappa, c, rho)  # 1. corner limit
    start = int(np.argmin(corner))  # the slowest corner is always corner-limited
    v = corner.copy()
    for step in range(n):  # 2. forward: accelerate
        i = (start + step) % n
        j = (i + 1) % n
        u = v[i]
        f, load = _grip(u, c, q)
        spare = np.sqrt(max(1.0 - (m * u * u * kappa[i] / f) ** 2, 0.0))  # friction circle
        drive = min(power / u, traction * f * spare)
        drag = q * cda * (1.0 - drs_cut * drs[i]) * u * u + c_roll * load
        a = (drive - drag) / m - G * slope[i]
        v[j] = min(corner[j], np.sqrt(max(u * u + 2 * a * ds, 9.0)))

    for step in range(n):  # 3. backward: brake
        i = (start - step) % n
        j = (i - 1) % n
        u = v[i]
        f, load = _grip(u, c, q)
        spare = np.sqrt(max(1.0 - (m * u * u * kappa[i] / f) ** 2, 0.0))
        a = (braking * f * spare + q * cda * u * u + c_roll * load) / m + G * slope[j]
        v[j] = min(v[j], np.sqrt(u * u + 2 * max(a, 0.0) * ds))

    t = 0.0
    for i in range(n):
        t += 2 * ds / (v[i] + v[(i + 1) % n])
    return v, corner, t


def corner_limit(track, car, rho=1.18):
    """Highest speed (m/s) the tyres can hold at each point, ignoring acceleration and braking."""
    return _corner(track.kappa, car.vector(), rho)


def simulate(track, car, rho=1.18):
    """Run one flying lap. Returns speed (m/s), corner speed limit (m/s) and lap time (s)."""
    return _solve(track.kappa, track.slope, track.drs.astype(np.float64), track.ds, car.vector(), rho)
