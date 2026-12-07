"""Check installed fingertip transducers with signed, independently known loads."""
import argparse
import itertools
import json
import math
from pathlib import Path
from capture_towel_daq import SIDES, bridge_samples, ensure, file_id, read_config

AXES = "xyz"
METRICS = ("loaded_error_N", "opposite_pad_N", "zero_return_N", "noise_rms_N")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def check(plan_path, *, synthetic=False):
    plan = json.loads(plan_path.read_text())
    limits = plan["limits"]
    ensure(all(positive(limits[k]) for k in METRICS), "Declare a positive limit for each metric")
    ensure(isinstance(plan["load_reference"], str) and plan["load_reference"].strip(),
           "Identify the independent load reference")
    windows = plan["windows_s"]
    ensure(len(windows) == 3 and all(len(w) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in w)
           and w[0] >= 0 and w[1] - w[0] >= 0.1 for w in windows)
           and all(b[0] >= a[1] for a,b in zip(windows,windows[1:])),
           "Supply three ordered baseline, load and return windows of at least 0.1 seconds")
    required = set(itertools.product(SIDES, AXES, (-1, 1)))
    covered, captures, setups, results = set(), set(), set(), []
    for trial in plan["trials"]:
        side, axis, force = trial["side"], trial["axis"], trial["force_N"]
        ensure(side in SIDES and axis in tuple(AXES) and type(force) in (int, float)
               and math.isfinite(force) and force != 0,
               "Specify a finger, sensor axis and signed reference force in newtons")
        uncertainty = trial["reference_uncertainty_N"]
        ensure(positive(uncertainty) and uncertainty < abs(force), "Supply independent load uncertainty")
        folder = plan_path.parent / trial["capture"]
        receipt = json.loads((folder / "capture.json").read_text())
        source = "synthetic_fixture" if synthetic else "NI-DAQmx"
        ensure(receipt["source"] == source and receipt["device_serial"], "Unexpected acquisition source or missing DAQ serial")
        config, _ = read_config(folder / "rig.json")
        raw = folder / "bridge.csv"
        raw_hash = file_id(raw)
        ensure(raw_hash == receipt["bridge_sha256"] and file_id(folder / "rig.json") == receipt["rig_sha256"],
               "Capture or calibration differs from receipt")
        ensure(raw_hash not in captures, "A static capture was used more than once")
        captures.add(raw_hash)
        setups.add((receipt["rig_sha256"], receipt["device_serial"]))
        ensure(len(setups) == 1, "All load checks must use the same rig and acquisition device")
        rate = receipt["rate_Hz"]
        ensure(positive(rate) and rate >= 2000, "Sample the bridge channels at 2 kHz or faster")
        blocks = [[] for _ in windows]
        ranges = [(math.ceil(a*rate), math.ceil(b*rate)) for a,b in windows]
        samples = 0
        for i, _, loads in bridge_samples(raw, config):
            samples = i+1
            for block,(start,stop) in zip(blocks,ranges):
                if start <= i < stop:
                    block.append(loads)
        ensure(samples == receipt["samples"] and all(len(block) == stop-start for block,(start,stop)
               in zip(blocks,ranges)), "Missing samples in the static windows")
        means = [[math.fsum(column)/len(block) for column in zip(*block)] for block in blocks]
        base, loaded, end = means
        delta = [b-a for a,b in zip(base,loaded)]
        j = 3*SIDES.index(side)
        k = 3-j
        expected = [force if label == axis else 0 for label in AXES]
        noise = max(math.sqrt(math.fsum(math.dist(r[offset:offset+3], m[offset:offset+3])**2
                        for r in block)/len(block))
                    for block,m in zip(blocks,means) for offset in (0,3))
        metrics = dict(loaded_error_N=math.dist(delta[j:j+3],expected) + uncertainty,
                       opposite_pad_N=math.hypot(*delta[k:k+3]),
                       zero_return_N=max(math.dist(base[o:o+3],end[o:o+3]) for o in (0,3)),
                       noise_rms_N=noise)
        results.append(dict(side=side, axis=axis, force_N=force, reference_uncertainty_N=uncertainty,
                            measured_N=delta[j:j+3], opposite_N=delta[k:k+3], raw_sha256=raw_hash,
                            **metrics, passed=all(metrics[m] <= limits[m] for m in METRICS)))
        covered.add((side,axis,1 if force>0 else -1))
    ensure(covered == required, "Challenge both signs of all three axes on each finger")
    rig, serial = next(iter(setups))
    return dict(passed=all(r["passed"] for r in results), source=source, rig_sha256=rig,
                device_serial=serial, plan_sha256=file_id(plan_path), trials=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--synthetic-fixture", action="store_true")
    args = cli.parse_args()
    report = check(args.plan, synthetic=args.synthetic_fixture)
    with args.report.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print("Mounted load checks passed." if report["passed"] else "Mounted load checks exceeded the declared limits.")
    raise SystemExit(0 if report["passed"] else 1)
