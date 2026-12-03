"""Check exports against the source tables from the installed app."""

import base64
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

app = Path(sys.argv[1]).resolve() / "Contents"
exe = app / "MacOS/metalrobo_task_rollout"
effort = app / "Resources/Examples/Mounted Panda.numieffort"
doc = json.loads(effort.read_text())


def rows(document, output):
    subprocess.run([exe, "--export-results", document, output], check=True)
    with output.open() as f:
        return list(csv.DictReader(f))


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    output = root / "results.csv"
    exported = rows(effort, output)
    for key, role in [("result", "prediction"), ("measurements", "measurement")]:
        records = list(csv.DictReader(io.StringIO(base64.b64decode(doc[key]).decode())))
        for field in records[0]:
            if field == "time_s":
                continue
            signal = field.replace("measured_Nm.", "torque_Nm.")
            actual = [
                (float(r["time_s"]), float(r["value"]))
                for r in exported
                if r["source"] == role and r["signal"] == signal
            ]
            assert actual == [(float(r["time_s"]), float(r[field])) for r in records]
    study = root / "heater.numistudy"
    network = root / "heater.numinet"
    subprocess.run([exe, "--new-network", "electrothermal", network], check=True)
    subprocess.run([exe, "--make-study", network, study], check=True)
    design = json.loads(study.read_text())
    exported = rows(study, output)
    for i, run in enumerate(design["runs"]):
        name = "baseline" if i == 0 else f"alternative {i}"
        actual = [
            r
            for r in exported
            if r["run"] == name
            and r["source"] == "prediction"
            and r["signal"] == design["channel"]
        ]
        assert [float(r["time_s"]) for r in actual] == run["curve"]["time"]
        assert [float(r["value"]) for r in actual] == run["curve"]["value"]
        assert all(float(r["parameter_value"]) == run["setting"] for r in actual)
    before = output.read_bytes()
    study.write_text("{}")
    assert subprocess.run(
        [exe, "--export-results", study, output], stderr=subprocess.PIPE
    ).returncode
    assert output.read_bytes() == before
print(
    "Exported measured and simulated effort, design settings and original time samples."
)
