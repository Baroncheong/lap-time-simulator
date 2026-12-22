"""Calibrate on 2024, test on circuits left out, then test on 2025. Writes docs/validation.json and docs/data.json.

Usage: python scripts/validate.py [raw_dir]
"""
import json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from fetch_data import TRACKS
from lapsim.calibrate import fit, predict
from lapsim.data import MAX_RESIDUAL, load_lap

RAW = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "raw")


def score(lap, r):
    e = r["v"] - lap.v
    return dict(circuit=lap.track.name, year=lap.year, driver=lap.driver, real=lap.time, sim=round(r["time"], 3),
                error_pct=round(100 * (r["time"] / lap.time - 1), 3),
                speed_rmse_kmh=round(3.6 * float(np.sqrt(np.mean(e**2))), 2),
                speed_corr=round(float(np.corrcoef(r["v"], lap.v)[0, 1]), 4))


def summary(rows, key="error_pct"):
    e = np.array([r[key] for r in rows])
    return dict(n=len(e), mean_abs=round(float(np.abs(e).mean()), 2), bias=round(float(e.mean()), 2),
                worst=round(float(np.abs(e).max()), 2))


def loop(laps, i):
    train = [l for j, l in enumerate(laps) if j != i]
    r = score(laps[i], predict(laps[i], fit(train)[0]))
    # Baseline with no physics: average speed of the other circuits
    length = lambda l: l.track.ds * len(l.v)
    speed = np.mean([length(l) / l.time for l in train])
    r["baseline_pct"] = round(float(100 * (length(laps[i]) / speed / laps[i].time - 1)), 2)
    return r


def main():
    every = {(t, y): load_lap(RAW, t, y) for y in (2024, 2025) for t in TRACKS}
    ok = lambda l: l.dry and l.residual < MAX_RESIDUAL
    excluded = [dict(circuit=l.track.name, year=l.year, reason="wet" if not l.dry else
                     f"circuit rebuilt since survey ({l.residual:.0f} m mismatch)") for l in every.values() if not ok(l)]
    a = [l for l in every.values() if ok(l) and l.year == 2024]
    b = [l for l in every.values() if ok(l) and l.year == 2025]
    with ProcessPoolExecutor(4) as ex:
        left_out = list(ex.map(loop, [a] * len(a), range(len(a))))
    car, areas = fit(a)
    fitted = [score(l, predict(l, car)) for l in a]
    future = [score(l, predict(l, car)) for l in b]
    seen = {r["circuit"]: r for r in fitted}
    for r in future:
        s = seen.get(r["circuit"])
        r["new_circuit"] = s is None
        if s:  # does the model add anything to simply repeating last year's time?
            r["repeat_2024_pct"] = round(100 * (s["real"] / r["real"] - 1), 2)
            r["corrected_pct"] = round(100 * (r["sim"] * s["real"] / s["sim"] / r["real"] - 1), 2)
    base = next(l for l in a if l.track.name == "Silverstone")
    t0 = predict(base, car)["time"]
    changes = {"mass +10 kg": dict(mass=base.mass + 10), "power +1 %": dict(power=car["power"] * 1.01),
               "drag +5 %": dict(cda=car["cda"] * 1.05), "downforce +5 %": dict(cla=car["cla"] * 1.05),
               "tyre grip +1 %": dict(mu=car["mu"] * 1.01), "no DRS": dict(drs=0.0)}
    from lapsim.sim import Car, simulate
    sens = {k: round(simulate(base.track, Car(**{"mass": base.mass, **car, **c}), base.rho)[2] - t0, 3)
            for k, c in changes.items()}
    grid = {ds: round(predict(load_lap(RAW, "Silverstone", 2024, ds), car)["time"], 3) for ds in (1.0, 2.0, 4.0, 8.0)}
    out = dict(car=car, drag_areas={k: [round(float(x), 2) for x in v] for k, v in areas.items()},
               left_out=left_out, left_out_summary=summary(left_out), baseline_summary=summary(left_out, "baseline_pct"),
               fitted=fitted, fitted_summary=summary(fitted), test_2025=future, test_2025_summary=summary(future),
               test_2025_new_circuits=summary([r for r in future if r["new_circuit"]]),
               repeat_2024_summary=summary([r for r in future if not r["new_circuit"]], "repeat_2024_pct"),
               corrected_2025_summary=summary([r for r in future if not r["new_circuit"]], "corrected_pct"),
               excluded=excluded, sensitivity_silverstone_s=sens, grid_silverstone_s=grid)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/validation.json").write_text(json.dumps(out, indent=1))
    web = dict(car=car, laps=[])
    held = {(r["circuit"], r["year"]): r for r in left_out + future}
    for l in a + b:
        web["laps"].append(dict(
            circuit=l.track.name, gp=TRACKS[l.track.name], year=l.year, driver=l.driver, time=l.time, ds=round(l.track.ds, 5),
            rho=round(l.rho, 4), mass=l.mass, kappa=[round(float(k), 5) for k in l.track.kappa],
            slope=[round(float(k), 3) for k in l.track.slope], drs="".join("1" if k else "0" for k in l.track.drs),
            v=[round(float(k) * 3.6) for k in l.v], xy=[[round(float(p)) for p in q] for q in l.xy[::3]],
            blind=held[(l.track.name, l.year)]["error_pct"], sim=predict(l, car)["time"]))
    (ROOT / "docs/data.json").write_text(json.dumps(web, separators=(",", ":")))
    for name in ("left_out", "test_2025"):
        print(name, out[name + "_summary"])
        for r in out[name]:
            print("  ", {k: v for k, v in r.items()})
    for k in ("car", "drag_areas", "baseline_summary", "fitted_summary", "test_2025_new_circuits", "repeat_2024_summary",
              "excluded", "sensitivity_silverstone_s", "grid_silverstone_s"):
        print(k, out[k])


if __name__ == "__main__":
    main()
