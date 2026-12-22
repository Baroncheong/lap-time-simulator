"""Checks against answers that can be worked out by hand."""
import numpy as np
import pytest

from lapsim.geometry import closed_line, register
from lapsim.sim import G, Car, Track, simulate

FLAT = dict(load_sens=0.0, c_roll=0.0)


def track(kappa, ds=4.0, slope=0.0, drs=False):
    n = len(kappa)
    return Track("test", ds, np.asarray(kappa, float), np.full(n, slope), np.full(n, drs))


def test_circle_without_downforce():
    """m v^2 / R = mu m g, so v = sqrt(mu g R)."""
    car = Car(cla=0.0, cda=0.0, mu=1.5, **FLAT)
    v, _, t = simulate(track(np.full(200, 1 / 50)), car)
    expected = np.sqrt(1.5 * G * 50)
    assert v == pytest.approx(expected, rel=1e-5)
    assert t == pytest.approx(200 * 4 / expected, rel=1e-5)


def test_circle_with_downforce():
    """v^2 (m/R - mu rho ClA / 2) = mu m g."""
    car = Car(cla=5.0, cda=0.0, mu=1.5, power=1e9, traction=1.0, **FLAT)
    R, rho = 80.0, 1.2
    expected = np.sqrt(1.5 * car.mass * G / (car.mass / R - 1.5 * 0.5 * rho * 5.0))
    _, corner, _ = simulate(track(np.full(200, 1 / R)), car, rho)
    assert corner == pytest.approx(expected, rel=1e-5)


def test_top_speed():
    """On an endless straight P / v = 1/2 rho CdA v^2."""
    car = Car(power=500e3, cda=1.2, cla=0.0, **FLAT)
    kappa = np.zeros(8000)
    kappa[:5] = 1 / 30
    v, _, _ = simulate(track(kappa), car, 1.2)
    assert v.max() == pytest.approx((2 * 500e3 / (1.2 * 1.2)) ** (1 / 3), rel=1e-3)


def test_braking_distance():
    """Constant grip and no air: v^2 = v0^2 + 2 mu g d back from the corner."""
    car = Car(cla=0.0, cda=0.0, mu=1.5, braking=1.0, power=1e9, traction=1.0, **FLAT)
    kappa = np.zeros(400)
    kappa[200] = 1 / 20
    v, _, _ = simulate(track(kappa, ds=1.0), car)
    assert v[150] ** 2 == pytest.approx(v[200] ** 2 + 2 * 1.5 * G * 50, rel=2e-2)


@pytest.mark.parametrize("change, faster", [
    (dict(power=650e3), True), (dict(mu=1.8), True),
    (dict(mass=850.0), False), (dict(cda=1.4), False)])
def test_direction_of_each_parameter(change, faster):
    kappa = np.zeros(1000)
    kappa[100:130], kappa[500:540] = 1 / 30, 1 / 120
    base = dict(mass=808.0, power=578e3, mu=1.63, cla=9.0, cda=1.24)
    t0 = simulate(track(kappa), Car(**base))[2]
    t1 = simulate(track(kappa), Car(**{**base, **change}))[2]
    assert (t1 < t0) == faster


def test_curvature_of_a_circle():
    a = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    _, _, kappa, length = closed_line(100 * np.c_[np.cos(a), np.sin(a)])
    assert kappa == pytest.approx(1 / 100, rel=0.01)
    assert length == pytest.approx(200 * np.pi, rel=0.01)


def test_register_recovers_rotation_and_shift():
    a = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    r = 500 + 150 * np.cos(2 * a) + 80 * np.sin(3 * a)
    line = np.c_[r * np.cos(a), r * np.sin(a)]
    c, s = np.cos(1.1), np.sin(1.1)
    pts = np.roll(line, -120, axis=0) @ np.array([[c, s], [-s, c]]) + [900, -300]
    _, idx, dist, direction = register(line, pts)
    assert direction == 1 and np.quantile(dist, 0.95) < 2 and abs(idx[0] - 120) < 3


@pytest.mark.parametrize("corner_radius, faster", [(100, True), (100000, False)])
def test_downforce_helps_corners_and_costs_straights(corner_radius, faster):
    """Downforce raises corner speed, but it also loads the tyres and so adds rolling resistance."""
    kappa = np.full(1000, 1 / corner_radius)
    kappa[100:130] = 1 / 30
    base = dict(power=578e3, mu=1.63, cda=1.24)
    t0 = simulate(track(kappa), Car(cla=9.0, **base))[2]
    t1 = simulate(track(kappa), Car(cla=11.0, **base))[2]
    assert (t1 < t0) == faster
