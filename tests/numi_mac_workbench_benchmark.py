"""Compare two packaged Mac workbenches on the same revision-5 study inputs.

Each sample opens a new process. The embedded clock starts at the first
Run request after document decode. Compare and the three-point sweep use
the loaded session. Alternate builds and preserve raw reports for inspection.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import geometric_mean, median
import subprocess


def digest(path):
    with path.open("rb") as source:
        value = hashlib.sha256()
        for chunk in iter(lambda: source.read(1 << 20), b""):
            value.update(chunk)
        return value.hexdigest()


def measure(exe, doc, output, seed, runs):
    env = dict(os.environ)
    env.pop("NUMI_BENCHMARK_SWEEPS", None)
    subprocess.run(
        [exe, "--benchmark-workbench", doc, output, str(runs), str(seed)],
        check=True, env=env,
    )
    data = json.loads(output.read_text())
    if data["loads"] != 1 or data["seed"] != seed or len(data["pairs_ms"]) != runs:
        raise ValueError(f"Wrong model load count, seed or number of pairs in {output}")
    return data


def inputs(data):
    keys = ("steps", "drive", "numi_csv_bytes", "mujoco_csv_bytes", "pose_bytes")
    return tuple(data[k] for k in keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "candidate", "studies", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=8901)
    parser.add_argument("--run-pairs", type=int, default=2, help="Resident Run pairs per process")
    parser.add_argument("--min-run-speedup", type=float)
    parser.add_argument("--min-sweep-speedup", type=float)
    args = parser.parse_args()
    if not 2 <= args.run_pairs <= 500:
        parser.error("Use 2 to 500 resident Run pairs.")
    if args.pairs < 2 or args.pairs % 2 or args.seed < 1:
        parser.error("Use an even positive pair count and a positive seed.")
    docs = sorted(args.studies.glob("*.numibench"))
    if not docs:
        parser.error("No workbenches found.")
    apps = [app / "Contents" for app in (args.previous, args.candidate)]
    clients = [app / "MacOS/metalrobo_task_rollout" for app in apps]
    manifest = {
        "clients": [digest(exe) for exe in clients],
        "helpers": [digest(app / "Helpers/metalrobo_mechanism") for app in apps],
        "documents": {doc.name: digest(doc) for doc in docs},
        "pairs": args.pairs,
        "run_pairs": args.run_pairs,
        "seed": args.seed,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    metrics = {
        "first_run": lambda x: x["cold_ms"]["projected"],
        "resident_run": lambda x: median(p["projected"] for p in x["pairs_ms"]),
        "compare": lambda x: x["compare_ms"],
        "three_drive": lambda x: x["three_drive_sweep_ms"],
    }
    print("Model", *metrics)
    table = {}
    for doc in docs:
        samples = [[], []]
        for i in range(args.pairs):
            seed = args.seed + i
            for k in ((0, 1) if i % 2 == 0 else (1, 0)):
                report = args.output / f"{doc.stem}-{seed}-{k}.json"
                samples[k].append(measure(clients[k], doc, report, seed, args.run_pairs))
            if inputs(samples[0][-1]) != inputs(samples[1][-1]):
                raise ValueError(f"Unmatched workload or output size for {doc.name}")
        row = {}
        for name, field in metrics.items():
            a, b = (median(map(field, batch)) for batch in samples)
            row[name] = {"before_ms": a, "after_ms": b, "speedup": a / b}
        table[doc.stem] = row
        print(doc.stem, *(round(row[k]["speedup"], 3) for k in metrics), flush=True)
    means = {k: geometric_mean(row[k]["speedup"] for row in table.values()) for k in metrics}
    print(means)
    result = {"geometric_means": means, "studies": table}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")

    for key, floor in (("resident_run", args.min_run_speedup),
                       ("three_drive", args.min_sweep_speedup)):
        if floor is not None and means[key] < floor:
            raise SystemExit(f"{key} geometric mean {means[key]:.3f} below {floor:.3f}")


if __name__ == "__main__":
    main()
