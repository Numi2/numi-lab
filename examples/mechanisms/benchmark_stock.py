"""Measure stock model integration in a packaged Mac app against its pinned MuJoCo."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import plistlib
import random
import statistics
import subprocess
import tempfile


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def measure(app, models, pairs, seed, workspace, *, steps=100, drive=0.08, selected=()):
    binary = app / "Contents/Helpers/metalrobo_mechanism"
    reference = app / "Contents/Frameworks/libmujoco.4.1.0.dylib"
    engines = {"numi": "projected", "previous": "projected-v4", "mujoco": "mujoco"}
    names = sorted(models.glob("*.mjb"))
    if selected:
        missing = set(selected) - {model.stem for model in names}
        if missing:
            raise ValueError("Compiled models missing: " + ", ".join(sorted(missing)))
        names = [model for model in names if model.stem in selected]
    if not names:
        raise ValueError("Supply a directory containing compiled .mjb models.")
    order = []
    rows = []
    rng = random.Random(seed)
    for block in range(pairs + 1):
        rng.shuffle(names)
        for model in names:
            arms = list(engines)
            rng.shuffle(arms)
            for arm in arms:
                if any(c in str(model) for c in "\r\n\t"):
                    raise ValueError("Timing suite model paths must fit a single TSV field.")
                rows.append(f"{engines[arm]}\t{steps}\t{drive}\t{model.resolve()}")
                order.append((model.stem, block, arm))
    with tempfile.TemporaryDirectory(dir=workspace) as tmp:
        plan = Path(tmp) / "timing.tsv"
        plan.write_text("\n".join(rows) + "\n")
        run = subprocess.run([binary, "--time-suite", plan], capture_output=True, text=True, check=True)
    samples = {model.stem: [{} for _ in range(pairs + 1)] for model in names}
    for (name, block, arm), line in zip(order, run.stdout.splitlines(), strict=True):
        backend, *fields = line.split()
        if backend != engines[arm]:
            raise ValueError(f"Unexpected backend in {name}, block {block}: {backend}")
        row = dict(field.split("=", 1) for field in fields)
        if int(row["steps"]) != steps:
            raise ValueError(f"Unexpected step count for {name} in block {block}.")
        value = float(row["step_ms"])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid timing in {name}, block {block}.")
        samples[name][block][arm] = value
    with (app / "Contents/Info.plist").open("rb") as file:
        version = plistlib.load(file)
    report = {"build": version["CFBundleVersion"], "revision": version["NumiSourceRevision"],
              "helper_sha256": digest(binary), "reference_sha256": digest(reference),
              "seed": seed, "steps": steps, "drive": drive, "order": order, "models": {}}
    bootstrap = random.Random(seed + 1)
    for model in sorted(names):
        blocks = samples[model.stem]
        ratios = [b["mujoco"] / b["numi"] for b in blocks[1:]]
        distribution = sorted(statistics.median(bootstrap.choices(ratios, k=pairs)) for _ in range(4999))
        report["models"][model.stem] = {
            "mjb_sha256": digest(model), "warmup_ms": blocks[0], "pairs_ms": blocks[1:],
            "paired_speedup": statistics.median(ratios),
            "paired_interval_95": [distribution[124], distribution[4873]]
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("app", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=int, default=21)
    p.add_argument("--seed", type=int, default=8411)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--drive", type=float, default=0.08)
    p.add_argument("--model", action="append", default=[], help="Select a compiled model by its filename stem. Repeat for multiple models.")
    p.add_argument("--require-faster", action="store_true",
                   help="Require each model's lower paired interval to exceed parity.")
    args = p.parse_args()
    if args.pairs < 2:
        p.error("At least two measured pairs are required.")
    if not 1 <= args.steps <= 10000 or not -1 <= args.drive <= 1:
        p.error("Use 1 to 10000 steps and a finite drive amplitude between -1 and 1.")
    report = measure(args.app, args.models, args.pairs, args.seed, args.output.parent,
                     steps=args.steps, drive=args.drive, selected=args.model)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.require_faster:
        failures = [name for name, row in report["models"].items() if row["paired_interval_95"][0] <= 1]
        if failures:
            p.exit(1, "Speed advantage unconfirmed for " + ", ".join(failures) + "\n")
