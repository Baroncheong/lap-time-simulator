// JavaScript copy of lapsim/sim.py. tests/test_parity.py checks both give the same lap time.
const G = 9.81, V_MAX = 120;

function grip(v, car, q) {
  const load = car.mass * G + q * car.cla * v * v;
  const mu = car.mu * (1 - car.load_sens * (load / 4 - 3000) / 1000);
  return [Math.max(mu, 0.3) * load, load];
}

function simulate(track, car, rho) {
  const { kappa, slope, drs, ds } = track, n = kappa.length, q = rho / 2, m = car.mass;
  // 1. corner limit
  const corner = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let lo = 3, hi = V_MAX;
    for (let k = 0; k < 26; k++) {
      const v = (lo + hi) / 2;
      if (m * v * v * Math.abs(kappa[i]) <= grip(v, car, q)[0]) lo = v; else hi = v;
    }
    corner[i] = lo;
  }
  let start = 0;
  for (let i = 1; i < n; i++) if (corner[i] < corner[start]) start = i;
  const v = Float64Array.from(corner);
  const spare = (u, i, f) => Math.sqrt(Math.max(1 - (m * u * u * kappa[i] / f) ** 2, 0));
  // 2. forward: accelerate
  for (let s = 0; s < n; s++) {
    const i = (start + s) % n, j = (i + 1) % n, u = v[i], [f, load] = grip(u, car, q);
    const drive = Math.min(car.power / u, car.traction * f * spare(u, i, f));
    const drag = q * car.cda * (1 - car.drs * drs[i]) * u * u + car.c_roll * load;
    const a = (drive - drag) / m - G * slope[i];
    v[j] = Math.min(corner[j], Math.sqrt(Math.max(u * u + 2 * a * ds, 9)));
  }
  // 3. backward: brake
  for (let s = 0; s < n; s++) {
    const i = (start - s + n) % n, j = (i - 1 + n) % n, u = v[i], [f, load] = grip(u, car, q);
    const a = (car.braking * f * spare(u, i, f) + q * car.cda * u * u + car.c_roll * load) / m + G * slope[j];
    v[j] = Math.min(v[j], Math.sqrt(u * u + 2 * Math.max(a, 0) * ds));
  }
  let time = 0;
  for (let i = 0; i < n; i++) time += 2 * ds / (v[i] + v[(i + 1) % n]);
  return { v, corner, time };
}

if (typeof module !== "undefined") module.exports = { simulate };
