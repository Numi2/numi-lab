"""Interleave full recorded Panda folds using the same world and shared contact/Newton code."""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--max-recorded-ms", type=float)
    args = parser.parse_args()
    if args.rounds < 3:
        parser.error("Use at least three rounds")
    contents = args.app.resolve() / "Contents"
    resources = contents / "Resources"
    modes = [("tangent", 1), ("lbfgs", 4), ("neural", 1), ("lbfgs", 1)]
    runs = {f"{m}-{i}": [] for m, i in modes}
    with tempfile.TemporaryDirectory() as work:
        for index in range(args.rounds):
            order = modes[index % len(modes) :] + modes[: index % len(modes)]
            if index % 2:
                order = order[::-1]
            for mode, iterations in order:
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith("NUMI_TOWEL_")
                }
                env["NUMI_TOWEL_MODE"] = mode
                cmd = [
                    contents / "Helpers/numi-panda-cloth",
                    resources,
                    resources / "Examples/Panda Tabletop.numiproject",
                    "fold",
                    "350",
                    Path(work) / "record.json",
                    "11",
                    str(iterations),
                ]
                r = json.loads(subprocess.check_output(cmd, env=env, text=True))
                if (
                    r["completedTicks"] != 350
                    or r["clothSteps"] != 1400
                    or r["worldStatus"]
                    or r["clothStatus"]
                ):
                    raise RuntimeError(f"Incomplete {mode} fold")
                runs[f"{mode}-{iterations}"].append(
                    {
                        k: r[k]
                        for k in (
                            "device",
                            "p95TickMs",
                            "p95RecordedTickMs",
                            "p95GpuMs",
                            "coldTickMs",
                            "peakPadForceN",
                        )
                    }
                )
    med = {
        k: {
            field: statistics.median(r[field] for r in records)
            for field in ("p95TickMs", "p95RecordedTickMs", "p95GpuMs", "coldTickMs")
        }
        for k, records in runs.items()
    }
    winner = med["tangent-1"]
    comparisons = {
        k: med[k]["p95RecordedTickMs"] / winner["p95RecordedTickMs"]
        for k in med
        if k != "tangent-1"
    }
    summary = dict(medians=med, relativeToTangent=comparisons, runs=runs)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(dict(medians=med, relativeToTangent=comparisons)))
    if (
        args.max_recorded_ms
        and max(x["p95RecordedTickMs"] for x in runs["tangent-1"])
        >= args.max_recorded_ms
    ):
        raise RuntimeError("Recorded control tick exceeded the host budget")
    if min(comparisons[k] for k in ("lbfgs-1", "lbfgs-4")) <= 1:
        raise RuntimeError("Cached-tangent solver did not beat both L-BFGS budgets")


if __name__ == "__main__":
    main()
