"""Compare the installed Mac measurement-folder export against the reference authoring tool."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from towel_force_trial import export


def verify(app, recording, work):
    cli = app / "Contents/MacOS/metalrobo_task_rollout"
    native = work / "Native kit"
    def run(source, destination):
        return subprocess.run([cli, "--export-towel-measurement", source, destination], capture_output=True)

    run(recording, native).check_returncode()
    if (native / "fold.numicloth").read_bytes() != recording.read_bytes():
        raise ValueError("Saved recording changed")
    plan = json.loads((native / "fold-trial.template.json").read_bytes())
    identity = json.loads((native / "reference/reference.json").read_bytes())["recording_sha256"]
    if plan["reference_recording_sha256"] != identity or plan["trial_kind"] != "hardware":
        raise ValueError("The exported acquisition plan does not identify the reference fold")
    if not (native / "finish_daq_fold.py").is_file():
        raise ValueError("The raw acquisition comparator is missing")
    survey = json.loads((native / "towel_marker_survey.template.json").read_bytes())
    if survey["format"] != "numi.marker-survey.v1":
        raise ValueError("The marker survey template is missing")
    config = json.loads((native / "towel_daq.template.json").read_bytes())
    if config["rate_Hz"] != 10000 or plan.get("timing_check") is not None:
        raise ValueError("Expected a 10 kHz rig and an optional bench check")
    check = subprocess.run([sys.executable, native / "check_clock_alignment.py", native / "example-generated-scope.csv",
                            "--pulses", "3", "--thresholds-v", "1.65", "1.65", "1.65", "--budget-us", "60"],
                           capture_output=True, text=True, check=True)
    if not json.loads(check.stdout)["withinBudget"]:
        raise ValueError("The supplied timing example failed its expected 60 µs bound")
    independent = work / "Independent reference"
    export(recording, independent)
    ref = native / "reference"
    if (ref / "reference-actions.f32").read_bytes() != (independent / "reference-actions.f32").read_bytes():
        raise ValueError("Applied control stream changed")
    if json.loads((ref / "reference.json").read_bytes()) != json.loads((independent / "reference.json").read_bytes()):
        raise ValueError("Reference identities or physical settings changed")
    with (ref / "reference-motion.csv").open() as a, (independent / "reference-motion.csv").open() as b:
        left, right = csv.reader(a), csv.reader(b)
        if next(left) != next(right):
            raise ValueError("Motion channel names changed")
        rows = 0
        for x, y in zip(left, right, strict=True):
            if list(map(float, x)) != list(map(float, y)):
                raise ValueError(f"Motion differs at frame {rows}")
            rows += 1
        if rows != 1401:
            raise ValueError("Incomplete fold")

    sentinel = native / "existing-trial.txt"
    sentinel.write_text("keep")
    if run(recording, native).returncode == 0 or sentinel.read_text() != "keep":
        raise ValueError("Existing measurement directory was replaced")
    raw = json.loads(recording.read_bytes())
    raw["frames"][2]["action"][0] += 0.1
    bad = work / "invalid.numicloth"
    bad.write_text(json.dumps(raw))
    rejected = work / "rejected"
    if run(bad, rejected).returncode == 0 or rejected.exists() or list(work.glob(".numi-trial-*")):
        raise ValueError("Invalid control interval left a measurement folder")
    return {"frames": rows, "controls": 350, "channels": 16, "sameReference": True,
            "existingDirectoryPreserved": True, "inconsistentControlsRejected": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--work-parent", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work_parent) as tmp:
        print(json.dumps(verify(args.app.resolve(), args.recording.resolve(), Path(tmp)), indent=2))
