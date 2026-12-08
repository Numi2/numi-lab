"""Export a Panda fold reference or score simultaneous bilateral hardware measurements."""
import argparse
import bisect
import csv
import hashlib
import json
import io
import math
import struct
from pathlib import Path

from check_clock_alignment import check as check_timing

SIDES = ("left", "right")
AXES = "xyz"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference(path):
    raw = path.read_bytes()
    capture = json.loads(raw)
    frames = capture["frames"]
    substeps = capture["controlSubsteps"]
    require(capture["scene"] == "panda-fold" and substeps == 4 and len(frames) == 1401
            and math.isfinite(capture["dt"]) and abs(capture["dt"] - 0.005) < 1e-8,
            "Expected the complete 350-control Panda towel fold")
    require(all(f["steps"] == i and f["status"] == 0 and len(f["pads"]) == 2
                for i, f in enumerate(frames)), "Invalid physical steps or fingertip channels")
    controls = bytearray()
    for first in range(1, len(frames), substeps):
        action = frames[first]["action"]
        require(len(action) == 9 and all(math.isfinite(v) for v in action)
                and all(f["action"] == action for f in frames[first:first+substeps]),
                "Incomplete or inconsistent control interval")
        controls.extend(struct.pack("<9f", *action))
    return frames, capture["dt"], bytes(controls), digest(raw)


def stock_hand_travel(frames, dt):
    require(math.isfinite(dt) and dt > 0 and all(len(f["q"]) == 9 and
            all(math.isfinite(x) for x in f["q"]) for f in frames), "Invalid finger travel or time step")
    rating = 0.05  # Franka Hand product manual, travel speed per finger in m/s.
    result = {"rated_per_finger_m_s": rating}
    for joint, side in enumerate(SIDES, start=7):
        speeds = [abs(y["q"][joint] - x["q"][joint]) / dt for x, y in zip(frames, frames[1:])]
        result[side] = dict(peak_m_s=max(speeds), intervals_above_rating=sum(v > rating for v in speeds))
    result["within_travel_speed"] = all(result[s]["intervals_above_rating"] == 0 for s in SIDES)
    return result


def limit_jaw_commands(recording, destination, speed):
    frames, dt, actions, _ = reference(recording)
    require(math.isfinite(speed) and 0 < speed <= 0.05, "Choose a jaw target speed above zero and at most 0.05 m/s")
    # NumiTowelTrajectory.hpp maps each finger target from metres to a normalized command.
    # The simulation integrates motor dynamics, so inspect the resulting recorded travel as well.
    max_delta = speed * dt * 4 / 0.04
    previous = [(q - 0.0195) / 0.04 for q in frames[0]["q"][7:9]]
    require(len(previous) == 2 and all(math.isfinite(x) for x in previous), "Invalid initial finger positions")
    result = bytearray()
    for row in struct.iter_unpack("<9f", actions):
        for side, target in enumerate(row[7:9]):
            previous[side] += max(-max_delta, min(max_delta, target - previous[side]))
        result.extend(struct.pack("<9f", *row[:7], *previous))
    with destination.open("xb") as stream:
        stream.write(result)


def export(path, directory):
    frames, dt, actions, source = reference(path)
    travel = stock_hand_travel(frames, dt)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "reference-actions.f32").write_bytes(actions)
    with (directory / "reference-motion.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_s", *(f"q{i}" for i in range(1, 10)),
                         *(f"{s}_{a}_m" for s in SIDES for a in AXES)])
        for i, frame in enumerate(frames):
            writer.writerow([i * dt, *frame["q"], *frame["pads"][0][:3], *frame["pads"][1][:3]])
    manifest = dict(stock_hand_travel=travel, recording_sha256=source, normalized_controls_sha256=digest(actions),
                    control_count=350, substeps=4, duration_s=(len(frames)-1)*dt,
                    reference_motion="Numi simulation", specimen_width_m=0.4, specimen_length_m=0.4,
                    initial_upright_hem_m=0.08, pad_radius_m=frames[0]["pads"][0][3])
    (directory / "reference.json").write_text(json.dumps(manifest, indent=2) + "\n")


def linear(times, rows, t, column):
    i = max(0, min(len(times) - 2, bisect.bisect_right(times, t) - 1))
    weight = (t-times[i])/(times[i+1]-times[i])
    return rows[i][column] + weight*(rows[i+1][column]-rows[i][column])


def score(recording, manifest_path, *, include_trace=False):
    frames, dt, actions, source = reference(recording)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    require(manifest["reference_recording_sha256"] == source, "Reference recording differs")
    for field in ("trial_id", "robot_serial", "specimen_id", "sync_trigger_id"):
        require(isinstance(manifest.get(field), str) and manifest[field].strip(), "Missing " + field)
    require(manifest["robot_model"] == "Franka Panda" and
            manifest["force_convention"] == "world_N_on_jaw", "Expected world-frame reaction on each Panda jaw")
    def artifact(key):
        item = manifest[key]
        data = (manifest_path.parent / item["path"]).read_bytes()
        require(digest(data) == item["sha256"], key + " checksum differs")
        return data
    require(artifact("setup_record").strip(), "Empty physical setup record")
    zero = float(manifest["trigger_s"])
    schedule = list(csv.DictReader(io.StringIO(artifact("control_events").decode("utf-8-sig"))))
    require(len(schedule) == 350 and all(int(row["index"]) == i and
            abs((float(row["t_s"])-zero)-i*4*dt) <= dt/2 for i,row in enumerate(schedule)),
            "Executed control times differ from the reference clock")
    require(artifact("applied_controls") == actions, "Executed controls differ from the reference fold")
    sensors = manifest["sensors"]
    require(len({sensors[s]["serial"] for s in SIDES}) == 2 and
            all(sensors[s]["serial"].strip() and sensors[s]["calibration_id"].strip() for s in SIDES),
            "Two individually calibrated sensors are required")
    columns = [f"{s}_{a}_{unit}" for s in SIDES for unit in ("m", "N") for a in AXES]
    reader = csv.DictReader(io.StringIO(artifact("samples").decode("utf-8-sig")))
    require(all(c in (reader.fieldnames or []) for c in ["t_s", *columns]), "Missing measured channel")
    times, rows = [], []
    for row in reader:
        t = float(row["t_s"])-zero
        values = {c: float(row[c]) for c in columns}
        require(math.isfinite(t) and (not times or t > times[-1]) and
                all(math.isfinite(v) for v in values.values()), "Invalid sample or clock")
        times.append(t)
        rows.append(values)
    stop = dt*(len(frames)-1)
    require(len(times) >= 2 and times[0] <= 0 and times[-1] >= stop, "Incomplete trial coverage")
    start_index = max(0, bisect.bisect_right(times, 0)-1)
    end_index = min(len(times)-1, bisect.bisect_left(times, stop))
    require(max(times[i+1]-times[i] for i in range(start_index,end_index)) <= 1.01*dt,
            "Missing samples in the fold or sample rate below the simulation rate")
    result = {"trial_id": manifest["trial_id"], "reference_sha256": source,
              "samples_sha256": manifest["samples"]["sha256"], "fingers": {}}
    if manifest.get("timing_check") is not None:
        timing = manifest["timing_check"]
        require(timing["source"] in ("measured", "generated") and
                (manifest.get("trial_kind") != "hardware" or timing["source"] == "measured"),
                "Identify a measured bench capture for a hardware trial")
        check = check_timing(manifest_path.parent / timing["path"], timing["thresholds_V"],
                             timing["pulses"], timing["budget_us"])
        require(check["inputSHA256"] == timing["sha256"], "Bench timing capture checksum differs")
        result["timing_check"] = dict(check, source=timing["source"])
    limits = manifest["limits"]
    metrics = ("max_pad_position_error_m", "force_vector_rms_error_N", "peak_magnitude_error_N",
               "impulse_vector_error_Ns")
    require(all(math.isfinite(limits[k]) and limits[k] > 0 for k in metrics), "Invalid declared limits")
    if include_trace:
        kind = manifest.get("trial_kind", "unspecified")
        require(kind in ("hardware", "synthetic_fixture", "unspecified"), "Unknown trial kind")
        result.update(format="numi.fingertip-trial.v1", trial_kind=kind, trial_manifest_sha256=digest(manifest_bytes), limits={k: limits[k] for k in metrics}, traces={})
    for j, side in enumerate(SIDES):
        if include_trace:
            trace = {"pad_positions_m": [], "interval_forces_N": []}
            result["traces"][side] = trace
        # Keep brief measured transients visible alongside the solver-interval comparison.
        force_columns = [f"{side}_{axis}_N" for axis in AXES]
        in_fold = range(bisect.bisect_left(times, 0), bisect.bisect_right(times, stop))
        peak_index = max(in_fold, key=lambda i: math.hypot(*(rows[i][c] for c in force_columns)))
        peak_vector = [rows[peak_index][c] for c in force_columns]
        sample_peak = dict(time_s=times[peak_index], vector_N=peak_vector, magnitude_N=math.hypot(*peak_vector))
        max_pos = square = sim_peak = hw_peak = 0.0
        impulse = [0.0]*3
        for i, frame in enumerate(frames):
            t = i*dt
            pad = frame["pads"][j]
            pos = [linear(times, rows, t, f"{side}_{a}_m") for a in AXES]
            if include_trace:
                trace["pad_positions_m"].append(pos)
            max_pos = max(max_pos, math.dist(pos, pad[:3]))
            if i == 0:
                continue
            # Integrate measured signed force over each accepted solver interval.
            last = (i-1)*dt
            begin, end = bisect.bisect_right(times, last), bisect.bisect_left(times, t)
            interior = rows[begin:end]
            knots = [last, *times[begin:end], t]
            mean = []
            for a in AXES:
                column = f"{side}_{a}_N"
                # Interior knots are the original ADC readings. Only interpolate the two solver boundaries.
                f = [linear(times, rows, last, column), *(row[column] for row in interior),
                     linear(times, rows, t, column)]
                mean.append(sum((b-a)*(x+y)*0.5 for a,b,x,y in zip(knots,knots[1:],f,f[1:]))/dt)
            if include_trace:
                trace["interval_forces_N"].append(mean)
            delta = [p-q for p,q in zip(pad[4:7],mean)]
            square += sum(x*x for x in delta)
            sim_peak = max(sim_peak, math.dist(pad[4:7], (0,0,0)))
            hw_peak = max(hw_peak, math.dist(mean, (0,0,0)))
            for k, v in enumerate(delta):
                impulse[k] += v*dt
        values = dict(zip(metrics, (max_pos, math.sqrt(square/(len(frames)-1)), abs(sim_peak-hw_peak),
                                    math.dist(impulse,(0,0,0)))))
        result["fingers"][side] = dict(**values, measured_sample_peak=sample_peak, measured_interval_peak_N=hw_peak,
                                       simulated_peak_N=sim_peak, signed_impulse_error_Ns=impulse,
                                       within_limits=all(values[k] <= limits[k] for k in metrics))
    result["within_limits"] = all(v["within_limits"] for v in result["fingers"].values())
    if "timing_check" in result:
        result["within_limits"] = result["within_limits"] and result["timing_check"]["withinBudget"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for verb, second in (("export","directory"), ("compare","manifest")):
        cmd = commands.add_parser(verb)
        cmd.add_argument("recording", type=Path)
        cmd.add_argument(second, type=Path)
        if verb == "compare":
            cmd.add_argument("--report", type=Path, help="Write the per-finger comparison for the Mac workbench")
    limited = commands.add_parser("limit-jaw-commands", help="Create alternative simulation inputs for the stock hand")
    limited.add_argument("recording", type=Path)
    limited.add_argument("destination", type=Path)
    limited.add_argument("--speed-m-s", type=float, default=0.032, help="Maximum target travel per finger")
    args = parser.parse_args()
    if args.command == "export":
        export(args.recording, args.directory)
    elif args.command == "limit-jaw-commands":
        limit_jaw_commands(args.recording, args.destination, args.speed_m_s)
    else:
        if args.report and args.report.exists():
            parser.error("Choose a new comparison report filename")
        result = score(args.recording, args.manifest, include_trace=args.report is not None)
        if args.report:
            encoded = json.dumps(result, allow_nan=False, separators=(",", ":"))
            with args.report.open("x", encoding="utf-8") as output:
                output.write(encoded + "\n")
            result = {k: v for k, v in result.items() if k != "traces"}
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["within_limits"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
