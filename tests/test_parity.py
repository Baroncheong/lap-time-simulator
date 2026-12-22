"""The web page's JavaScript must agree with the Python model on every lap."""
import json, pathlib, shutil, subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
JS = """
const {simulate}=require('./docs/sim.js'),D=require('./docs/data.json');
console.log(JSON.stringify(D.laps.map(l=>simulate({ds:l.ds,kappa:l.kappa,slope:l.slope,drs:[...l.drs].map(Number)},
  {c_roll:.03,load_sens:.027,...D.car,mass:l.mass},l.rho).time)))"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_javascript_matches_python():
    js = json.loads(subprocess.check_output(["node", "-e", JS], cwd=ROOT))
    laps = json.loads((ROOT / "docs/data.json").read_text())["laps"]
    for t, lap in zip(js, laps, strict=True):
        assert t == pytest.approx(lap["sim"], abs=0.05), f"{lap['circuit']} {lap['year']}"
