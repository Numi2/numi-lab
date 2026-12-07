"""Compare one frozen lift-current response against independent hardware trials."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("executable", type=Path)
parser.add_argument("reference", type=Path, help="Lift document supplying frozen mechanical parameters")
parser.add_argument("response", type=Path, help="Frozen current-response JSON object or calibrated lift document")
parser.add_argument("output", type=Path)
parser.add_argument("recordings", type=Path, nargs="+")
args = parser.parse_args()
exe = args.executable.resolve()
parameters = json.loads(args.reference.read_bytes())["lift"]["parameters"]
response = json.loads(args.response.read_bytes())
if "lift" in response:
    response = response["lift"]["currentResponse"]
args.output.mkdir(exist_ok=True, parents=True)
results = []
fields = {"time_s":"t", "voltage_V":"volts", "position_m":"position", "speed_m_s":"velocity",
          "current_A":"current", "case_C":"housing"}

def native(*parts):
    subprocess.run([exe, *parts], stdout=subprocess.DEVNULL, check=True)

def metric(residuals):
    i = max(range(len(residuals)), key=lambda j: abs(residuals[j]))
    return dict(rms_A=math.sqrt(math.fsum(e*e for e in residuals)/len(residuals)),
                peak_error_A=abs(residuals[i]), sample=i)

for path in args.recordings:
    with path.open(newline="") as file:
        samples = [{key:float(row[col]) for col,key in fields.items()} for row in csv.DictReader(file)]
    trial = dict(name=path.stem, calibration=False, samples=samples)
    source = dict(version=1, lift=dict(parameters=parameters, trials=[trial], predictions=[]))
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        work = Path(tmp)
        doc, old = work/"input", work/"baseline"
        doc.write_text(json.dumps(source))
        native("--run-bench", doc, old)
        baseline = json.loads(old.read_bytes())["lift"]["predictions"][0]
        source["lift"]["currentResponse"] = response
        doc.write_text(json.dumps(source))
        out = args.output/(path.stem+".numibench")
        native("--run-bench", doc, out)
        native("--verify-bench", out)
        prediction = json.loads(out.read_bytes())["lift"]["predictions"][0]
        if len(prediction) != len(baseline) or any(
                {k:v for k,v in x.items() if k!="reportedCurrent"} != b
                for x,b in zip(prediction,baseline)):
            raise ValueError("Mechanical or thermal prediction changed")
        electrical = None
        if response.get("stopForecast") is not None:
            source["lift"]["currentResponse"] = dict(response, stopForecastEnabled=False)
            doc.write_text(json.dumps(source))
            native("--run-bench", doc, old)
            electrical = [r["reportedCurrent"] for r in json.loads(old.read_bytes())["lift"]["predictions"][0]]
        native("--export-bench", out, work/"signals.csv")
        with (work/"signals.csv").open(newline="") as f:
            diagnostic = [float(r["predicted"]) for r in csv.DictReader(f)
                          if r["signal"]=="encoder_speed_current_estimate_A"]
    values = {"drive":[y["current"] for y in prediction],
              "forward":[y["reportedCurrent"] for y in prediction], "encoder":diagnostic}
    if electrical is not None:
        values["electrical"] = electrical
    report = dict(trial=path.stem, samples=len(samples), sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    for name, trace in values.items():
        if len(trace) != len(samples):
            raise ValueError(f"Incomplete {name} trace")
        score = metric([v-s["current"] for v,s in zip(trace,samples)])
        i = score["sample"]
        score.update(time_s=samples[i]["t"], predicted_A=trace[i], measured_A=samples[i]["current"])
        report[name] = score
    results.append(report)
(args.output/"scores.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")