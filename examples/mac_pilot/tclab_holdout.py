"""Fit a one-node thermal model on 0–400 s and test an untouched later interval.

Input is the Notre Dame CBE 30338 recorded TCLab step at 50% and P1=200.
The caller downloads the published record. No experimental data are bundled.
"""
import argparse
from bisect import bisect_right
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

SOURCE = "https://raw.githubusercontent.com/jckantor/CBE30338-book/bec88ef9f6d9f8dcf1b24d87c52b5875fc1ffeb0/tclab/data/tclab-data.csv"
DIGEST = "fcbca9d3ce49f22f7f9edb2ef8c8d4afa7cf71fbc10c00630a624ba3dc7cd20a"

def run(exe, data, output):
    if hashlib.sha256(data.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the published TCLab step response at " + SOURCE)
    with data.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(float(r["Q1"]) == 50 and float(r["Q2"]) == 0 for r in rows)
    observed = [(float(r["Time"]),float(r["T1"])) for r in rows]
    fit = [(t,y) for t,y in observed if t <= 400]
    held = [(t,y) for t,y in observed if t > 400]
    t0 = observed[0][1]
    power = 0.00016 * 200 * 50  # W per range unit per percentage point
    # Profile out the linear steady-state gain. Search the time constant using
    # the calibration interval only; the held-out temperatures stay untouched.
    def fit_at(tau):
        x = [-math.expm1(-t/tau) for t,_ in fit]
        rise = sum(z*(y-t0) for z,(_,y) in zip(x,fit)) / sum(z*z for z in x)
        return sum((t0+rise*z-y)**2 for z,(_,y) in zip(x,fit)), rise
    taus = [10**(i/200) for i in range(0,801)]
    tau = min(taus,key=lambda v:fit_at(v)[0])
    resistance = fit_at(tau)[1]/power
    model = {"version":1,"domain":"thermal","duration":800,"steps":3200,
             "nodes":[{"id":"T1","name":"Heater 1","initial":t0,"capacity":tau/resistance,"source":power},
                      {"id":"ambient","name":"Ambient","initial":t0,"source":0}],
             "links":[{"from":"T1","to":"ambient","resistance":resistance}]}
    output.mkdir(parents=True,exist_ok=True)
    project = output/"Hardware step.numinet"
    readings = output/"TCLab T1 after 400 s.csv"
    study = output/"TCLab held-out measurement.numistudy"
    project.write_text(json.dumps(model))
    with readings.open("w",newline="") as f:
        w = csv.writer(f); w.writerow(["time (s)","value (°C)"]); w.writerows(held)
    subprocess.run([exe,"--make-study",project,study],check=True)
    subprocess.run([exe,"--study-measurement",study,readings,study],check=True)
    subprocess.run([exe,"--verify-study",study],check=True)
    result = json.loads(study.read_text())
    curve = result["runs"][0]["curve"]
    times, values = curve["time"], curve["value"]
    def predicted(t):
        if not times[0] <= t <= times[-1]:
            raise ValueError("Measurement is outside the simulation interval")
        j = min(len(times)-2,bisect_right(times,t)-1)
        w = (t-times[j])/(times[j+1]-times[j])
        return values[j] + w*(values[j+1]-values[j])
    delta = [predicted(t)-y for t,y in held]
    report = {"dataset":SOURCE,"sha256":DIGEST,"thermal_model":"one storage node, constant ambient and input",
              "fit_samples":len(fit),"holdout_samples":len(held),"power_w":power,"tau_s":tau,"resistance_K_per_W":resistance,
              "rms_C":math.sqrt(sum(x*x for x in delta)/len(delta)),"max_abs_C":max(map(abs,delta)),
              "measured_final_C":held[-1][1],"predicted_final_C":predicted(held[-1][0])}
    (output/"holdout.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path); p.add_argument("published_csv", type=Path); p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.executable.resolve(),args.published_csv,args.output)
