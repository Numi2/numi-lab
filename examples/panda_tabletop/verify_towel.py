"""Run an installed experimental Mac app through the Panda towel release gates."""
import argparse
import importlib.util
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

from verify_towel_tracking import verify_tracking


def mesh_budget(value):
    try:
        side, limit = value.split("=")
        side, limit = int(side), float(limit)
        if side < 2 or not math.isfinite(limit) or limit <= 0:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("Use SIDE=MS with a positive finite time limit") from None
    return side, limit


def check_mesh_budgets(report, limits):
    checks = {}
    for side, limit in limits.items():
        case = report["fold"] if side == 11 else report["meshFolds"][str(side)]
        measured = case["runtime"]["p95RecordedTickMs"]
        checks[str(side)] = {"limitMs": limit, "recordedP95Ms": measured,
                             "passed": math.isfinite(measured) and 0 < measured <= limit}
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("solver_tools", type=Path, help="directory with qualify.py and numi-cloth-audit")
    parser.add_argument("output", type=Path)
    parser.add_argument("--peer", type=Path, help="saved fold from the other Mac")
    parser.add_argument("--max-tick-ms", type=float, help="enforce a host-specific complete-tick p95")
    parser.add_argument("--mesh-budget", action="append", type=mesh_budget, default=[], metavar="SIDE=MS",
                        help="maximum p95 time to simulate and record one control at this mesh size (repeatable)")
    args = parser.parse_args()
    limits = dict(args.mesh_budget)
    if len(limits) != len(args.mesh_budget):
        parser.error("Specify each mesh budget once")
    args.output.mkdir(exist_ok=False, parents=True)
    root = args.app.resolve() / "Contents"
    resources = root / "Resources"
    tool = root / "Helpers" / "numi-panda-cloth"
    project = resources / "Examples" / "Panda Tabletop.numiproject"
    tools = args.solver_tools.resolve()
    spec = importlib.util.spec_from_file_location("cloth_metrics", tools / "qualify.py")
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    out = args.output.resolve()

    def run(*command):
        result = subprocess.run(list(map(str, command)), cwd=out, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"{command[0]} returned {result.returncode}\n{result.stdout}\n{result.stderr}")
        return json.loads(result.stdout.strip().splitlines()[-1])

    report = {}
    for scene in ("fold", "open", "low-friction", "rollback"):
        path = out / (scene + ".json")
        summary = run(tool, resources, project, scene, 1 if scene == "rollback" else 350, path)
        case = {"runtime": summary}
        report[scene] = case
        if scene == "rollback":
            if not (summary["rolledBackCloth"] and summary["rolledBackPanda"] and summary["clothSteps"] == 0):
                raise RuntimeError("Injected failure did not restore both bodies")
            continue
        if summary["clothSteps"] != 1400 or summary["failedTicks"]:
            raise RuntimeError(f"Incomplete {scene}")
        if json.loads(path.read_text())["solver"] != "tangent":
            raise RuntimeError("The default solver was not recorded for replay")
        case["physics"] = metrics.measure(path)[0]
        case["audit"] = run(tools / "numi-cloth-audit", path)
    closed, opened, slipping = [report[s]["physics"] for s in ("fold", "open", "low-friction")]
    if closed["peakEdgeCenterLiftM"] < .05 or closed["overlapFraction"] < .9 or max(closed["cornerErrorM"]) >= .02:
        raise RuntimeError("Fold was outside its placement tolerance")
    if opened["peakEdgeCenterLiftM"] >= .005 or slipping["graspMarkerSlipM"] <= closed["graspMarkerSlipM"] + .01:
        raise RuntimeError("Grip controls did not distinguish capture from slip")
    if args.max_tick_ms and report["fold"]["runtime"]["p95TickMs"] > args.max_tick_ms:
        raise RuntimeError("Complete-tick performance exceeded the host limit")
    for name, recording in (("repeat", out / "fold.json"), ("exchange", args.peer)):
        if recording:
            report[name] = run(tool, resources, project, "--replay", recording.resolve(), out / (name + ".json"))
    report["trackingChecks"] = verify_tracking(args.app, out / "fold.json")
    # A short user-authored motion makes falling back to the stock clip or duration observable.
    actions = out / "edited-controls.f32"
    commands = bytearray((project / "towel-fold.actions.f32").read_bytes()[:24 * 9 * 4])
    for tick in range(24):
        struct.pack_into("<f", commands, (tick * 9 + 7) * 4, 0.17 + tick * 0.0007)
    actions.write_bytes(commands)
    saved = out / "edited-fold.numicloth"
    run(tool, resources, project, "fold", 24, saved, 11, 5, 1.45, 0.35, actions, "tangent")
    report["savedRunSettings"] = run(root / "MacOS/metalrobo_task_rollout", "--check-saved-towel", saved)
    report["liveViewer"] = run(root / "MacOS/metalrobo_task_rollout", "--check-towel-live", out / "fold.json")
    report["viewer"] = run(root / "MacOS/metalrobo_task_rollout", "--check-towel-view", out / "fold.json", out / "lift.png")
    if report["viewer"].get("measuredPlatenLoads") != 5 or report["viewer"]["worstPlatenRelativeError"] >= .10:
        raise RuntimeError("Measured terry compression check failed in the installed viewer")
    # Exercise every mesh offered by the installed viewer, including contact transitions
    # that occur partway through the fold. The standard mesh was already checked above.
    meshes = report["viewer"]["pandaMeshSides"]
    if 11 not in meshes:
        raise RuntimeError("The Panda mesh menu is missing its standard resolution")
    unknown = limits.keys() - set(meshes)
    if unknown:
        raise ValueError(f"Mesh budgets reference sizes absent from the viewer: {sorted(unknown)}")
    report["meshFolds"] = {}
    for side in meshes:
        if side == 11:
            continue
        path = out / f"fold-{side}.numicloth"
        summary = run(tool, resources, project, "fold", 350, path, side)
        if summary["completedTicks"] != 350 or summary["clothSteps"] != 1400 or summary["failedTicks"]:
            raise RuntimeError(f"Incomplete Panda fold at {side} by {side}")
        replay = run(tool, resources, project, "--replay", path, out / f"replay-{side}.numicloth")
        if not replay["replay"] or replay["substeps"] != 1400:
            raise RuntimeError(f"Could not replay the {side} by {side} fold")
        report["meshFolds"][str(side)] = {"runtime": summary, "replay": replay}
    checks = check_mesh_budgets(report, limits)
    if checks:
        report["meshPerformance"] = checks
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    misses = [f"{side} × {side} took {row['recordedP95Ms']:.2f} ms (limit {row['limitMs']:g} ms)"
              for side, row in checks.items() if not row["passed"]]
    if misses:
        raise RuntimeError("Recorded control budget exceeded. " + ". ".join(misses))
    print(json.dumps(report))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as error:
        sys.exit(str(error))
