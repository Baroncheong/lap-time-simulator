"""Download fastest dry qualifying laps (F1 timing data, mirrored as JSON) and TUM racing lines.

Usage: python scripts/fetch_data.py [raw_dir]
"""
import json, pathlib, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

RAW = "https://raw.githubusercontent.com"
TRACKS = {  # TUM racing line name -> Grand Prix name in the telemetry repository
    "Sakhir": "Bahrain Grand Prix", "Melbourne": "Australian Grand Prix", "Suzuka": "Japanese Grand Prix",
    "Shanghai": "Chinese Grand Prix", "Montreal": "Canadian Grand Prix", "Catalunya": "Spanish Grand Prix",
    "Spielberg": "Austrian Grand Prix", "Silverstone": "British Grand Prix", "Budapest": "Hungarian Grand Prix",
    "Spa": "Belgian Grand Prix", "Zandvoort": "Dutch Grand Prix", "Monza": "Italian Grand Prix",
    "Austin": "United States Grand Prix", "MexicoCity": "Mexico City Grand Prix",
    "SaoPaulo": "São Paulo Grand Prix", "YasMarina": "Abu Dhabi Grand Prix",
}


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def lap(year, gp, out):
    base = f"{RAW}/TracingInsights/{year}/main/{urllib.parse.quote(gp)}/Qualifying"
    drivers = [d["driver"] for d in json.loads(get(f"{base}/drivers.json"))["drivers"]]
    laps = []
    for d in drivers:
        try:
            t = json.loads(get(f"{base}/{d}/laptimes.json"))
        except Exception:
            continue
        for i, x in enumerate(t["time"]):
            deleted = str(t.get("del", [False] * len(t["time"]))[i]).lower() == "true"
            if isinstance(x, (int, float)) and not deleted:
                laps.append((x, d, int(t["lap"][i]), t["compound"][i]))
    laps.sort()
    x, d, n, c = laps[0]
    tel = json.loads(get(f"{base}/{d}/{n}_tel.json"))
    rec = dict(year=year, gp=gp, driver=d, lap=n, compound=c, time=x, tel=tel.get("tel", tel),
               weather=json.loads(get(f"{base}/weather.json")))
    out.write_text(json.dumps(rec))
    return f"{year} {gp}: {x:.3f} {d} lap {n} {c}"


def main():
    raw = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "raw")
    raw.mkdir(parents=True, exist_ok=True)
    for t in TRACKS:
        (raw / f"{t}.csv").write_bytes(get(f"{RAW}/TUMFTM/racetrack-database/master/racelines/{t}.csv"))
    jobs = [(y, t, gp) for y in (2024, 2025) for t, gp in TRACKS.items()]

    def run(j):
        y, t, gp = j
        try:
            return lap(y, gp, raw / f"{t}_{y}.json")
        except Exception as e:
            return f"{y} {gp}: FAILED {e!r}"
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(run, jobs):
            print(r)


if __name__ == "__main__":
    main()
