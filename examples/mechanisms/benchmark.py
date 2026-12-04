"""Alternate independent Numi and MuJoCo rollouts on the qualified MJCF corpus."""

import argparse
import json
from pathlib import Path
import random
import subprocess
import time


def helper(app):
    return app / "Contents/Helpers/metalrobo_mechanism"


def measure(binary, model, backend, mode, steps, drive):
    start = time.perf_counter_ns()
    result = subprocess.run(
        [
            binary,
            f"--{mode}-mechanism",
            model,
            "/dev/null",
            backend,
            str(steps),
            str(drive),
            "0",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    duration = (time.perf_counter_ns() - start) * 1e-6
    values = dict(field.split("=") for field in result.stdout.split() if "=" in field)
    return {**{k: float(v) for k, v in values.items()}, "process_ms": duration}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("app", type=Path)
    p.add_argument(
        "models", type=Path, help="Directory of compiled .mjb files from qualify.py"
    )
    p.add_argument("output", type=Path)
    p.add_argument(
        "--baseline",
        type=Path,
        help="Optional prior application for the 100-step recorded test",
    )
    p.add_argument("--blocks", type=int, default=31)
    args = p.parse_args()
    if args.blocks < 1:
        p.error("blocks must be positive")
    names = [
        n
        for f in ("models.json", "supplement.json")
        for n in json.loads(Path(__file__).with_name(f).read_text())
    ]
    randomizer = random.Random(7429)
    report = {}
    for name in names:
        cases = {}
        report[name] = cases
        for mode, steps, drive in [
            ("run", 100, 0.08),
            ("time", 100, 0.08),
            ("time", 250, 0.17),
            ("time", 1000, 0.3),
        ]:
            backends = ["projected", "mujoco"]
            if mode == "run" and args.baseline:
                backends.append("old")
            samples = {k: [] for k in backends}
            for block in range(args.blocks + 1):
                randomizer.shuffle(backends)
                for k in backends:
                    binary = helper(args.baseline if k == "old" else args.app)
                    data = measure(
                        binary,
                        args.models / (name + ".mjb"),
                        "projected" if k == "old" else k,
                        mode,
                        steps,
                        drive,
                    )
                    if block:
                        samples[k].append(data)
            cases[f"{mode}-{steps}"] = samples
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(name, flush=True)
