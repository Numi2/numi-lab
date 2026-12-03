"""Regression controls for the engineering workbench, runnable without a window."""

import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

exe = Path(sys.argv[1]).resolve()


def run(*args, ok=True):
    result = subprocess.run([exe, *args], capture_output=True, text=True)
    assert (result.returncode == 0) == ok, (args, result.stderr)


def read(file):
    return json.loads(file.read_text())["lift"]


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    doc = root / "lift.numibench"
    run("--make-lift", doc)
    run("--verify-bench", doc)
    demo = read(doc)
    assert len(demo["predictions"]) == 2
    a, b = demo["predictions"]
    assert max(p["position"] for p in a) > 0.10
    assert a[-1]["winding"] > b[-1]["winding"] > demo["parameters"]["ambient"]
    run("--export-bench", doc, root / "export.csv")
    assert len((root / "export.csv").read_text().splitlines()) > len(a) + len(b)
    drive = root / "hold.csv"
    with drive.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "voltage_V", "position_m", "speed_m_s"])
        for i in range(101):
            w.writerow([i * 0.02, 0, 0, 0])
    hold = root / "zero.numibench"
    run("--import-lift-run", doc, drive, "test", hold)
    run("--verify-bench", hold)
    zero = read(hold)["predictions"][0]
    assert all(v["position"] == v["velocity"] == v["current"] == 0 for v in zero)
    d = json.loads(doc.read_text())
    d["lift"]["parameters"]["mass"] *= 2
    doc.write_text(json.dumps(d))
    run("--run-bench", doc, doc)
    heavy = read(doc)["predictions"][0]
    assert heavy[10]["position"] < a[10]["position"]
    d = json.loads(hold.read_text())
    d["lift"]["trials"][0]["samples"][25]["position"] = 10
    hold.write_text(json.dumps(d))
    run("--verify-bench", hold)
    d["lift"]["predictions"][0][10]["position"] = 7
    hold.write_text(json.dumps(d))
    run("--verify-bench", hold, ok=False)
    d["lift"]["parameters"]["ratio"] = 0
    hold.write_text(json.dumps(d))
    original = hold.read_bytes()
    run("--run-bench", hold, hold, ok=False)
    assert hold.read_bytes() == original
    # An ideal, held motor produces I²R heat. Heat passing between nodes cancels.
    p = demo["parameters"]
    p.update(dryFriction=1e6, copperAlpha=0, caseToAmbient=1e8)
    d["lift"] = {
        "parameters": p,
        "trials": [
            {
                "name": "Thermal equilibrium control",
                "calibration": False,
                "samples": [{"t": 0, "volts": 1}, {"t": 2, "volts": 1}],
            }
        ],
        "predictions": [],
    }
    hold.write_text(json.dumps(d))
    run("--run-bench", hold, hold)
    state = read(hold)["predictions"][0][-1]
    stored = (state["winding"] - p["ambient"]) * p["windingCapacity"] + (
        state["housing"] - p["ambient"]
    ) * p["caseCapacity"]
    assert state["position"] == 0 and math.isclose(
        stored, 2 / p["resistance"], rel_tol=1e-8
    )
print(
    "Lift duty, load, floor, holdout isolation, tamper rejection and thermal balance passed."
)
