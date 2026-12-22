# Lap time simulator

A quasi-steady-state, point-mass simulation of a Formula 1 car, checked against the fastest real qualifying laps of 2024 and 2025. The interactive version is in [`docs/`](docs/): choose a circuit, change the car, and see what it is worth in seconds.

## Results

| Test | Laps | Mean absolute error | Worst |
|---|---|---|---|
| 2024, each circuit left out of calibration | 11 | 2.22 % | 3.94 % |
| 2025, predicted by the 2024 car | 13 | 2.00 % | 3.31 % |
| Baseline for the first row: circuit length ÷ average speed elsewhere | 11 | 7.79 % | 19.2 % |

An early version of the model was also run on the 2025 laps before the method was final, so the 2024 row is the stricter test. Where last year's lap is known, repeating it is a better predictor (1.05 % on 11 circuits). The model is useful for circuits it has no lap for, and for "what if" questions. At Silverstone, 10 kg costs 0.30 s and 1 % more power gains 0.18 s.

Every number is in [`docs/validation.json`](docs/validation.json).

## Method

1. **Straights** (`lapsim/straights.py`): `m a = P/v − ½ρ CdA v² − rolling − slope` is fitted to full-throttle telemetry. Result: 578 kW at the road, average drag area 1.24 m², 25 % less drag with DRS open.
2. **Corners** (`lapsim/corners.py`): at the slowest point of a corner all grip is lateral. Slow corners give tyre grip (1.63), fast corners give effective downforce area (10.1 m²).
3. **Lap** (`lapsim/sim.py`): corner speed limit, then a forward pass for acceleration and a backward pass for braking, within a friction circle.
4. **Driver** (`lapsim/calibrate.py`): only two numbers are fitted to whole laps, the share of grip used to accelerate (0.40) and to brake (0.88).

Vehicle mass is the regulation minimum plus an assumed 10 kg of fuel. Tyre load sensitivity and rolling resistance come from TUM's published F1 car file.

## Known limits

- Every corner is treated as flat, so banked corners (Zandvoort) are probably too slow.
- The racing line has minimum curvature, not minimum time. The fitted downforce partly compensates, so it is an effective value, not a measurement of the real car.
- One average car is used everywhere, although teams change wings between circuits.
- No gear shifts, tyre temperature, weight transfer or battery limit.
- DRS zones and elevation are taken from the telemetry of the lap being compared. Speed is not.
- Halving the 4 m grid changes the Silverstone lap by 0.13 s.
- Left out: wet sessions (Spa and São Paulo 2024), and Melbourne, Barcelona and Abu Dhabi, where the car positions miss the surveyed line by more than 10 m because the layout changed.

## Run it

```
pip install -e ".[test]"
python scripts/fetch_data.py raw
python scripts/validate.py raw
pytest
python -m http.server -d docs
```

The tests check the simulator against hand calculations, and check that the JavaScript in the web page gives the same lap times as the Python.

## Sources

- Telemetry: Formula 1 live timing collected with FastF1, from the TracingInsights [2024](https://github.com/TracingInsights/2024) (MIT) and [2025](https://github.com/TracingInsights/2025) (Apache-2.0) archives.
- Racing lines: [TUMFTM/racetrack-database](https://github.com/TUMFTM/racetrack-database), LGPL-3.0. `docs/data.json` contains smoothed versions of these lines.
- Car constants: [TUMFTM/laptime-simulation](https://github.com/TUMFTM/laptime-simulation). Method background: Heilmeier et al., [10.1080/00423114.2019.1631455](https://doi.org/10.1080/00423114.2019.1631455).

Independent student project, not associated with Formula 1 or the FIA.
