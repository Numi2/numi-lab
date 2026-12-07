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
    sparse_csv = root / "mixed sensors.csv"
    sparse_csv.write_text("time_s,voltage_V,position_m,current_A\n12,1,0,\n12.01,1,,.4\n12.02,0,0.003,\n")
    mixed = root / "mixed.numibench"
    run("--import-lift-run", doc, sparse_csv, "test", mixed)
    imported = read(mixed)["trials"][0]
    assert imported["source"]["timeOrigin"] == 12 and imported["source"]["file"] == sparse_csv.name
    assert [r.get("position") for r in imported["samples"]] == [0, None, .003]
    assert [r.get("current") for r in imported["samples"]] == [None, .4, None]
    run("--verify-bench", mixed)
    sparse_csv.write_text("time_s,voltage_V,position_m\n0,1,0\n.01,,.01\n")
    run("--import-lift-run", doc, sparse_csv, "test", mixed, ok=False)
    sparse_csv.write_text("time_s,voltage_V,position_m\n0,1,0\n.01,1,no-data\n")
    run("--import-lift-run", doc, sparse_csv, "test", mixed, ok=False)
    sparse_csv.write_text("time_s,voltage_V\n0,1\n.01,0\n")
    run("--import-lift-run", doc, sparse_csv, "test", mixed)
    run("--import-lift-run", mixed, sparse_csv, "test", mixed)
    assert len(read(mixed)["trials"]) == 2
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
    # Known terminal-voltage response on an irregular clock, with independent
    # encoder speeds. Only the calibration run may contribute to the fit.
    p = demo["parameters"].copy()
    p["copperAlpha"] = 0
    ratio = p["ratio"]/p["radius"]
    r, ke, tau = .032, .017, .034
    samples = []
    t = 0.
    for j in range(180):
        volts = 1.2*math.sin(.37*j) + math.cos(j*.13)
        speed = .05*math.sin(j*.22) - .1*math.cos(j*.15)
        target = (volts - ke*ratio*speed)/r
        if j:
            dt = .008 + .001*(j%7)
            t += dt
            gain = -math.expm1(-dt/tau)
            current += gain*(last-current) + (1-gain*tau/dt)*(target-last)
        else:
            current = target
        last = target
        samples.append(dict(t=t,volts=volts,velocity=speed,current=current))
    trials = [dict(name="Practice",calibration=True,samples=samples),dict(
        name="Unseen",calibration=False,samples=[{**row,"current":1000} for row in samples])]
    d["lift"] = dict(parameters=p,trials=trials,predictions=[])
    doc.write_text(json.dumps(d))
    run("--fit-lift-current",doc,hold)
    fit = read(hold)
    model = fit["currentResponse"]
    assert model["calibrationRuns"] == ["Practice"] and model["calibrationSamples"] == 180
    for key, truth in (("resistanceOhm",r),("backEMFVsPerRad",ke),("timeConstantS",tau)):
        assert math.isclose(model[key],truth,rel_tol=.002), (key,model[key],truth)
    original = fit["predictions"][1]
    trials[1]["samples"][20].update(current=-2000, velocity=1.5)
    del trials[1]["samples"][24]["velocity"]
    doc.write_text(json.dumps(d))
    run("--fit-lift-current",doc,hold)
    fit = read(hold)
    assert fit["currentResponse"] == model and fit["predictions"][1] == original
    run("--verify-bench",hold)
    run("--export-bench",hold,root/"signals.csv")
    with (root/"signals.csv").open() as f:
        diag = [v for v in csv.DictReader(f) if v["run"]=="Unseen" and v["signal"]=="encoder_speed_current_estimate_A"]
    assert len(diag) == 180 and diag[24]["predicted"] == "" and abs(float(diag[20]["predicted"])-samples[20]["current"]) > 1
    damaged = json.loads(hold.read_bytes())
    damaged["lift"]["predictions"][1][11]["reportedCurrent"] += .2
    hold.write_text(json.dumps(damaged))
    run("--verify-bench",hold,ok=False)
    for row in trials[0]["samples"]:
        row["velocity"] = 0
    doc.write_text(json.dumps(d))
    run("--fit-lift-current",doc,hold,ok=False)
print(
    "Lift duty, load, floor, holdout isolation, tamper rejection and thermal balance passed."
)

# End-stop current is an observation model. Switching it never changes the motion or heat.
example = Path(__file__).resolve().parents[1] / "packaging/macos/examples/Measured lift.numibench"
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    stored = json.loads(example.read_bytes())
    assert stored["version"] == 2
    run("--verify-bench", example)
    forecast = stored["lift"]["currentResponse"]["stopForecast"]
    assert len(forecast["weights"]) == 9 and forecast["calibrationSamples"] > 0
    def simulate(doc):
        src, dst = root / "input", root / "output"
        src.write_text(json.dumps(doc))
        run("--run-bench", src, dst)
        run("--verify-bench", dst)
        return json.loads(dst.read_bytes())
    electrical = json.loads(example.read_bytes())
    electrical["lift"]["currentResponse"]["stopForecastEnabled"] = False
    first = simulate(stored)["lift"]["predictions"][0]
    second = simulate(electrical)["lift"]["predictions"][0]
    for a, b in zip(first, second):
        assert all(a[k] == b[k] for k in a if k != "reportedCurrent")
    assert max(abs(a["reportedCurrent"] - b["reportedCurrent"]) for a, b in zip(first, second)) > 1
    altered = json.loads(example.read_bytes())
    for i, row in enumerate(altered["lift"]["trials"][0]["samples"][1:]):
        for field in ("position", "velocity", "current", "housing"):
            if i % 2:
                row.pop(field, None)
            else:
                row[field] = 950
    assert simulate(altered)["lift"]["predictions"][0] == first
    bad = root / "bad"
    altered["lift"]["currentResponse"]["stopForecast"]["weights"].pop()
    bad.write_text(json.dumps(altered))
    run("--verify-bench", bad, ok=False)
    # The training operator refuses data that contain no independent stop or speed changes.
    short = json.loads(example.read_bytes())
    trial = short["lift"]["trials"][0]
    trial["calibration"] = True
    trial["samples"] = [dict(t=i * .02, volts=0, position=0, velocity=0, current=0) for i in range(20)]
    short["lift"]["predictions"] = []
    bad.write_text(json.dumps(short))
    run("--fit-lift-stop-current", bad, root / "fit", ok=False)
print("End-stop calibration preserves physics, excludes evaluation measurements and rejects missing excitation.")
