"""Verify substep sensor peaks in the installed Mac inspector and its CSV export."""
import argparse
import copy
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path


def artifact(path):
    return dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def make_trial(fold, work, comparator):
    frames, dt, actions, identity = comparator.reference(fold)
    controls, events, samples, setup = (work / name for name in
                                        ("actions.f32", "events.csv", "samples.csv", "setup.txt"))
    controls.write_bytes(actions)
    setup.write_text("Generated test signals. No physical instrument.\n")
    with events.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "t_s"))
        writer.writerows((i, i * 4 * dt) for i in range(350))
    with samples.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_s", *(f"{side}_{axis}_{unit}" for side in ("left", "right")
                                   for unit in ("m", "N") for axis in "xyz")])
        for sample in range(14001):
            frame, tenth = divmod(sample, 10)
            t = frame * dt + tenth * dt / 10
            row = [t]
            for jaw in (0, 1):
                start = frames[frame]["pads"][jaw]
                end = frames[min(frame + 1, 1400)]["pads"][jaw]
                row.extend(start[i] + tenth / 10 * (end[i] - start[i]) for i in range(3))
                force = (0, 0, 0)
                if jaw == 0 and sample == 2001:
                    force = (3, 4, 0)
                elif jaw == 1 and sample == 4000:
                    force = (0, -7, 0)
                row.extend(force)
            writer.writerow(row)
    manifest = dict(trial_id="Bilateral pulse timing", trial_kind="synthetic_fixture",
                    robot_model="Franka Panda", robot_serial="fixture", specimen_id="fixture",
                    sync_trigger_id="generated clock", trigger_s=0, force_convention="world_N_on_jaw",
                    reference_recording_sha256=identity, applied_controls=artifact(controls),
                    control_events=artifact(events), samples=artifact(samples), setup_record=artifact(setup),
                    sensors={side: dict(serial=side, calibration_id="fixture") for side in ("left", "right")},
                    limits=dict(max_pad_position_error_m=0.001, force_vector_rms_error_N=1,
                                peak_magnitude_error_N=1, impulse_vector_error_Ns=1))
    path = work / "trial.json"
    path.write_text(json.dumps(manifest))
    return comparator.score(fold, path, include_trace=True), dt


def verify(app, fold, work):
    resources = app / "Contents/Resources"
    # Mirror the app's python3 -B invocation. A bytecode cache inside
    # Resources invalidates the signed bundle after a successful test.
    previous = sys.dont_write_bytecode
    sys.path.insert(0, str(resources / "NeuralCloth/Measurement"))
    try:
        sys.dont_write_bytecode = True
        import towel_force_trial
    finally:
        sys.dont_write_bytecode = previous
        sys.path.pop(0)
    if fold is None:
        fold = work / "fold.numicloth"
        subprocess.run([app / "Contents/Helpers/numi-panda-cloth", resources,
                        resources / "Examples/Panda Tabletop.numiproject", "fold", "350", fold],
                       capture_output=True, check=True)
    report, dt = make_trial(fold, work, towel_force_trial)
    viewer = app / "Contents/MacOS/metalrobo_task_rollout"

    def inspect(name, data, valid=True):
        path = work / (name + ".json")
        image = work / (name + ".png")
        path.write_text(json.dumps(data, allow_nan=False))
        run = subprocess.run([viewer, "--check-towel-forces", fold, path, image],
                             capture_output=True, text=True)
        if not valid:
            assert run.returncode != 0 and not image.exists(), (name, run.stdout, run.stderr)
            return
        if run.returncode or not image.is_file():
            raise RuntimeError(f"{name} could not render: {run.stderr}")
        return json.loads(run.stdout.strip().splitlines()[-1])

    native = inspect("pulses", report)
    assert native["source"] == "Synthetic fixture"
    with (work / "pulses.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1401
    for side, frame, time, force, mean in (
        ("left", 201, 200 * dt + dt / 10, (3, 4, 0), 0.5),
        ("right", 400, 400 * dt, (0, -7, 0), 0.35),
    ):
        finger = native["fingers"][side.title()]
        peak = finger["samplePeak"]
        assert peak["frame"] == frame and peak["time_s"] == time
        assert peak["vector_N"] == list(force) and peak["magnitude_N"] == math.hypot(*force)
        assert math.isclose(finger["intervalPeakN"], mean, abs_tol=1e-10)
        prefix = side + "_sample_peak_"
        hits = [row for row in rows if row[prefix + "time_s"]]
        assert len(hits) == 1 and int(hits[0]["frame"]) == frame
        assert float(hits[0][prefix + "time_s"]) == time
        assert [float(hits[0][prefix + axis + "_N"]) for axis in "xyz"] == list(force)
    legacy = copy.deepcopy(report)
    for side in ("left", "right"):
        del legacy["fingers"][side]["measured_sample_peak"]
    older = inspect("legacy", legacy)
    assert all("samplePeak" not in finger for finger in older["fingers"].values())
    with (work / "legacy.csv").open() as stream:
        assert not any("_sample_peak_" in key for key in next(csv.reader(stream)))
    single = copy.deepcopy(legacy)
    single["fingers"]["right"]["measured_sample_peak"] = report["fingers"]["right"]["measured_sample_peak"]
    one = inspect("one-sensor-peak", single)["fingers"]
    assert "samplePeak" not in one["Left"] and one["Right"]["samplePeak"]["frame"] == 400
    for key, value in (("time_s", -0.001), ("time_s", 1400 * dt + 0.01),
                       ("magnitude_N", 0.1), ("vector_N", [1, 2])):
        altered = copy.deepcopy(report)
        altered["fingers"]["left"]["measured_sample_peak"][key] = value
        inspect("invalid-" + key, altered, valid=False)
    print(json.dumps(native, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("--fold", type=Path)
    parser.add_argument("--output", type=Path, help="Keep the generated inputs, reports and rendered inspector")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        verify(args.app.resolve(), args.fold, args.output)
    else:
        with tempfile.TemporaryDirectory() as temp:
            verify(args.app.resolve(), args.fold, Path(temp))
