import csv, json, hashlib, subprocess, sys, time
from pathlib import Path
import numpy as np

z, app, root = map(Path, sys.argv[1:4])
root.mkdir(exist_ok=True, parents=True)
exe = app / "Contents/MacOS/metalrobo_task_rollout"


def run(*args):
    with (root / "commands.log").open("a") as log:
        print([str(x) for x in args], file=log, flush=True)
        subprocess.run([exe, *args], check=True, stdout=log, stderr=subprocess.STDOUT)


summary = {}
for lab, train, test in [
    (
        "RustBelt",
        ["quasistatic-forward", "quasistatic-reverse"],
        ["dynamic-forward", "dynamic-reverse"],
    ),
    (
        "Team865",
        ["team865-auto", "team865-teleop"],
        [
            "team865-q2-auto",
            "team865-q2-teleop",
            "team865-q12-auto",
            "team865-q12-teleop",
            "team865-q19-auto",
            "team865-q19-teleop",
        ],
    ),
]:
    d = root / lab
    d.mkdir(exist_ok=True)
    doc = d / "Calibration.numibench"
    run("--make-lift", doc)
    raw = json.loads(doc.read_text())
    p = raw["lift"]["parameters"]
    if lab == "RustBelt":
        p.pop("lowerStop", None)
        p.pop("upperStop", None)
    else:
        # Two Kraken X60 FOC motors, team gearing, drum and stroke. Physical mass
        # is an explicit prior; the team's simulated plant uses identified gains.
        p.update(
            mass=8.0,
            motors=2.0,
            ratio=5.0,
            radius=0.048514 / 2,
            resistance=12 / 483,
            torqueConstant=9.37 / 483,
            backEMF=(12 - 2 * 12 / 483) / (5800 * 2 * np.pi / 60),
            currentLimit=80.0,
            ambient=21.0,
            lowerStop=0.0,
            upperStop=0.7366,
            dryFriction=15.0,
            equivalentMass=5.0,
        )
    doc.write_text(json.dumps(raw))
    for n in train:
        run("--import-lift-run", doc, z / (n + ".csv"), "fit", doc)
    run("--fit-lift", doc, doc)
    run("--verify-bench", doc)
    source = doc
    for n in test:
        dest = d / (n + ".numibench")
        run("--import-lift-run", source, z / (n + ".csv"), "test", dest)
        run("--verify-bench", dest)
        data = json.loads(dest.read_text())["lift"]
        it = data["trials"][-1]
        pred = data["predictions"][-1]
        r = {}
        for k in ["position", "velocity", "current", "winding", "housing"]:
            obs = np.array([x[k] for x in it["samples"] if k in x])
            calc = np.array([x[k] for x in pred])
            if not len(obs):
                continue
            err = calc - obs
            baseline = obs - obs[0] if k not in ("current", "velocity") else obs
            r[k] = dict(
                n=len(obs),
                rms=float(np.sqrt(np.mean(err**2))),
                max_abs=float(max(abs(err))),
                baseline_rms=float(np.sqrt(np.mean(baseline**2))),
                excursion=float(np.ptp(obs)),
                end_prediction=float(calc[-1]),
                end_observed=float(obs[-1]),
            )
        summary[n] = r
        print(
            n,
            {
                k: (round(v["rms"], 5), round(v["baseline_rms"], 5))
                for k, v in r.items()
            },
            flush=True,
        )
    (d / "parameters.json").write_text(
        json.dumps(json.loads(doc.read_text())["lift"]["parameters"], indent=2)
    )
    (root / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
