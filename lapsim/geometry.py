"""Racing line geometry: smooth curvature, and registration of car positions onto the line."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


def closed_line(xy, ds=4.0, smooth=6.0):
    """Resample a closed line at about `ds` metres and low-pass it over `smooth` metres.

    Returns x, y, curvature (1/m, positive = left) and total length.
    Filtering in Fourier space keeps the line perfectly periodic.
    """
    xy = np.asarray(xy, float)
    if np.hypot(*(xy[0] - xy[-1])) < 0.5:
        xy = xy[:-1]
    p = np.vstack([xy, xy[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    spl = CubicSpline(s, p, bc_type="periodic")
    n = int(round(s[-1] / ds))
    q = spl(np.linspace(0, s[-1], n, endpoint=False))
    z = q[:, 0] + 1j * q[:, 1]
    k = 2 * np.pi * np.fft.fftfreq(n, s[-1] / n)
    Z = np.fft.fft(z) * np.exp(-0.5 * (k * smooth) ** 2)
    z, d1, d2 = np.fft.ifft(Z), np.fft.ifft(1j * k * Z), np.fft.ifft(-(k**2) * Z)
    kappa = (d1.real * d2.imag - d1.imag * d2.real) / np.abs(d1) ** 3
    length = np.abs(d1).sum() * s[-1] / n
    return z.real, z.imag, kappa, length


def register(line, pts):
    """Rigid transform (rotation + shift, no scaling) putting `pts` on closed `line`.

    Both are (n, 2) arrays in metres. Returns transformed points, index of the nearest
    line point for each, and the residual distances.
    """
    def even(p, n=400):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        t = np.linspace(0, s[-1], n, endpoint=False)
        return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])] @ [1, 1j]

    best = None
    a = even(pts)
    for direction in (1, -1):
        ln = line[::direction]
        b = even(np.vstack([ln, ln[:1]]))
        a0, b0 = a - a.mean(), b - b.mean()
        # circular cross-correlation: best start offset, with the optimal rotation built in
        c = np.fft.ifft(np.fft.fft(b0) * np.conj(np.fft.fft(a0)))
        i = np.argmax(np.abs(c))
        if best is None or np.abs(c[i]) > best[0]:
            best = (np.abs(c[i]), direction, c[i] / np.abs(c[i]), a.mean(), b.mean())
    _, direction, rot, ca, cb = best
    ln = line[::direction] @ [1, 1j]
    p = (pts @ [1, 1j] - ca) * rot + cb
    dense = np.interp(np.arange(0, len(ln), 0.1), np.arange(len(ln) + 1), np.r_[ln, ln[0]])
    tree = cKDTree(np.c_[dense.real, dense.imag])
    for _ in range(40):  # iterative closest point refinement
        d, j = tree.query(np.c_[p.real, p.imag])
        ok = d <= np.quantile(d, 0.9)
        u, v = p[ok], dense[j[ok]]
        r = np.sum(np.conj(u - u.mean()) * (v - v.mean()))
        p = (p - u.mean()) * r / abs(r) + v.mean()
    d, j = tree.query(np.c_[p.real, p.imag])
    return p, j * 0.1, d, direction
