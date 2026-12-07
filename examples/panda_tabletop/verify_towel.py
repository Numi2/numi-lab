"""Run an installed experimental Mac app through the Panda towel release gates."""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from verify_towel_tracking import verify_tracking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("solver_tools", type=Path, help="directory with qualify.py and numi-cloth-audit")
    parser.add_argument("output", type=Path)
    parser.add_argument("--peer", type=Path, help="saved fold from the other Mac")
    parser.add_argument("--max-tick-ms", type=float, help="enforce a host-specific complete-tick p95")
    args = parser.parse_args()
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
    report["liveViewer"] = run(root / "MacOS/metalrobo_task_rollout", "--check-towel-live", out / "fold.json")
    report["viewer"] = run(root / "MacOS/metalrobo_task_rollout", "--check-towel-view", out / "fold.json", out / "lift.png")
    if report["viewer"].get("measuredPlatenLoads") != 5 or report["viewer"]["worstPlatenRelativeError"] >= .10:
        raise RuntimeError("Measured terry compression check failed in the installed viewer")
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as error:
        sys.exit(str(error))
