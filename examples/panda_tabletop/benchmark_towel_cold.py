"""Measure the first real Panda fold control tick in paired fresh processes."""
import argparse
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path


def run(app, ticks, recording=os.devnull):
    root = app.resolve() / "Contents"
    resources = root / "Resources"
    arguments = [root / "Helpers/numi-panda-cloth", resources,
                 resources / "Examples/Panda Tabletop.numiproject", "fold", str(ticks), recording]
    env = {k:v for k,v in os.environ.items() if not k.startswith("NUMI_TOWEL_")}
    env["NUMI_MAC_PROFILE_PIPELINES"] = "1"
    start = time.monotonic_ns()
    proc = subprocess.run(arguments, capture_output=True, check=True, text=True, env=env)
    elapsed = (time.monotonic_ns()-start)/1e6
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    if (data["completedTicks"] != ticks or data["clothSteps"] != 4*ticks
            or data["worldStatus"] or data["clothStatus"]):
        raise RuntimeError("Incomplete fold")
    fields = ("device", "coldTickMs", "coldRecordedTickMs", "startupThroughFirstTickMs", "startupThroughFirstRecordedTickMs",
              "p95RecordedTickMs", "coldGpuMs", "coldSubmissionMs", "peakPadForceN",
              "gpuAllocatedMiB", "peakProcessMiB")
    row = {k:data[k] for k in fields if k in data}
    if not all(math.isfinite(v) for v in row.values() if isinstance(v,(float,int))):
        raise ValueError("Non-finite timing or force")
    hits = re.findall(r"^MetalWorld archive hits: (\d+)$", proc.stderr, re.MULTILINE)
    counts = re.search(r"^Cloth archive hits: (\d+)/(\d+) solver, (\d+)/(\d+) adapter$", proc.stderr, re.MULTILINE)
    if counts:
        solver_hits, solver_count, adapter_hits, adapter_count = map(int, counts.groups())
        row.update(clothSolverHits=solver_hits, clothSolverTotal=solver_count,
                   clothAdapterHits=adapter_hits, clothAdapterTotal=adapter_count)
    return dict(row, processElapsedMs=elapsed, precompiledWorldPipelines=sum(map(int, hits)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--idle-seconds", type=float, default=2)
    parser.add_argument("--target-ms", type=float, default=20)
    args = parser.parse_args()
    if args.rounds < 1 or not math.isfinite(args.idle_seconds) or args.idle_seconds < 0:
        parser.error("Invalid rounds or idle duration")
    rows = []
    for i in range(args.rounds):
        order = ["baseline","candidate"] if i%2==0 else ["candidate","baseline"]
        for kind in order:
            time.sleep(args.idle_seconds)
            rows.append(dict(build=kind, round=i+1, ticks=350, **run(getattr(args,kind),350)))
            args.output.write_text(json.dumps(dict(idleSeconds=args.idle_seconds, runs=rows), indent=2)+"\n")
    for kind in ("baseline","candidate"):
        time.sleep(args.idle_seconds)
        rows.append(dict(build=kind, round=0, ticks=1, **run(getattr(args,kind),1)))
    stats={}
    for kind in ("baseline","candidate"):
        group=[r for r in rows if r["build"]==kind and r["ticks"]==350]
        stats[kind]={k:{"min":min(values),"median":statistics.median(values),"max":max(values)}
                     for k in ("coldTickMs","coldRecordedTickMs","startupThroughFirstTickMs","p95RecordedTickMs",
                               "gpuAllocatedMiB","peakProcessMiB")
                     if (values:=[r[k] for r in group if k in r])}
    full_runs = [row for row in rows if row["build"] == "candidate" and row["ticks"] == 350]
    ticks_under = sum(row["coldTickMs"] < args.target_ms for row in full_runs)
    recorded_under = sum(row["coldRecordedTickMs"] < args.target_ms for row in full_runs)
    startup_improved = (stats["candidate"]["startupThroughFirstTickMs"]["median"] <
                        stats["baseline"]["startupThroughFirstTickMs"]["median"])
    passed = ticks_under == recorded_under == len(full_runs) and startup_improved
    result = dict(targetMs=args.target_ms, idleSeconds=args.idle_seconds,
                  allColdTicksAndLaunchImproved=ticks_under == len(full_runs) and startup_improved,
                  firstTicksUnderTarget=ticks_under, recordedFirstTicksUnderTarget=recorded_under,
                  candidateLaunches=len(full_runs), startupMedianImproved=startup_improved,
                  passed=passed, stats=stats, runs=rows)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(dict(passed=passed, firstTicksUnderTarget=ticks_under,
                          recordedFirstTicksUnderTarget=recorded_under, stats=stats)))
    return 0 if passed else 1


if __name__=="__main__":
    raise SystemExit(main())
