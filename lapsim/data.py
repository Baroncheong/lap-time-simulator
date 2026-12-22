"""Turn the raw downloads into tracks and measured laps on a common distance axis."""
import json, pathlib
from dataclasses import dataclass

import numpy as np

from .geometry import closed_line, register
from .sim import Track

R_AIR = 287.05
REG_MASS = {2024: 798.0, 2025: 800.0}  # kg, minimum car + driver
FUEL = 10.0      # kg, assumed for a qualifying lap
MAX_RESIDUAL = 10.0  # m, 95th percentile: beyond this the circuit has been rebuilt since the TUM survey


@dataclass
class Lap:
    track: Track
    year: int
    driver: str
    compound: str
    time: float
    v: np.ndarray      # measured speed at each track point, m/s
    rho: float         # air density from the session weather data
    xy: np.ndarray
    residual: float
    mass: float        # kg
    channels: tuple    # raw time, speed (m/s), throttle, drs, distance

    @property
    def key(self):
        return f"{self.track.name} {self.year}"

    @property
    def dry(self):
        return self.compound in ("SOFT", "MEDIUM", "HARD")


def _periodic(s, y, grid, length):
    o = np.argsort(s)
    s, y = s[o], y[o]
    return np.interp(grid, np.r_[s - length, s, s + length], np.r_[y, y, y])


def load_lap(raw, name, year, ds=4.0):
    raw = pathlib.Path(raw)
    d = json.loads((raw / f"{name}_{year}.json").read_text())
    tel, w = d["tel"], d["weather"]
    x, y, kappa, length = closed_line(np.loadtxt(raw / f"{name}.csv", delimiter=","), ds)
    n, h = len(x), length / len(x)
    pts = np.c_[tel["x"], tel["y"]].astype(float) / 10  # position feed is in 1/10 m
    _, idx, dist, _ = register(np.c_[x, y], pts)
    # The feed's own distance is integrated speed, which drifts by up to 20 m a lap. Correct it
    # with the position fix, smoothed over 300 m because single position samples are noisy.
    s = np.array(tel["distance"], float)
    s = idx[0] * h + (s - s[0]) * length / (s[-1] - s[0])
    drift = np.unwrap(idx * h, period=length) - s
    drift = np.array([np.average(drift, weights=np.exp(-0.5 * ((s - a) / 150) ** 2)) for a in s])
    s = s + drift
    s0, s = s[0], s % length
    grid = np.arange(n) * h
    v = _periodic(s, np.array(tel["speed"], float) / 3.6, grid, length)
    z = _periodic(s, np.array(tel["z"], float) / 10, grid, length)
    k = 2 * np.pi * np.fft.fftfreq(n, h)
    slope = np.fft.ifft(1j * k * np.fft.fft(z) * np.exp(-0.5 * (k * 40.0) ** 2)).real
    drs = _periodic(s, np.array([float(q) for q in tel["drs"]]), grid, length) > 0.5
    # start the lap at the timing line
    r = int(round(s0 / h)) % n
    roll = lambda a: np.roll(a, -r, axis=0)
    mean = lambda key: float(np.mean([float(q) for q in w[key]]))
    rho = mean("wP") * 100 / (R_AIR * (mean("wAT") + 273.15))
    track = Track(name, h, roll(kappa), roll(slope), roll(drs))
    return Lap(track, year, d["driver"], d["compound"], d["time"], roll(v), rho,
               roll(np.c_[x, y]), float(np.quantile(dist, 0.95)), REG_MASS[year] + FUEL,
               (np.array(tel["time"], float), np.array(tel["speed"], float) / 3.6,
                np.array([float(q) for q in tel["throttle"]]), np.array([float(q) for q in tel["drs"]]),
                np.array(tel["distance"], float)))
