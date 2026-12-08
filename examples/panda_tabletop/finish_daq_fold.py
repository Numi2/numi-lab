"""Decode and compare a complete three-capture Panda fingertip trial from its raw files."""
import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

from align_towel_daq import align
from capture_towel_daq import SIDES, decode, ensure, file_id, read_config
from check_towel_mount import check
from towel_force_trial import score


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n")


def finish(fold, plan_path, destination, synthetic=None):
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    ensure(isinstance(plan, dict), "Select a raw fingertip trial plan")
    base = plan_path.parent
    kind = plan.get("trial_kind", "hardware")
    ensure(kind in ("hardware", "synthetic_fixture"), "Choose hardware or synthetic_fixture in trial_kind")
    if synthetic is None:
        synthetic = kind == "synthetic_fixture"
    elif "trial_kind" in plan:
        ensure(synthetic == (kind == "synthetic_fixture"), "Trial type disagrees with the plan")
    fold_hash = file_id(fold)
    ensure(plan.get("reference_recording_sha256") == fold_hash,
           "This plan must name the exact fold. Use the plan exported with this recording.")
    for field in ("trial_id", "robot_serial", "specimen_id", "sync_trigger_id"):
        ensure(isinstance(plan.get(field), str) and plan[field].strip(), "Enter " + field + " in the trial plan")
    source = "synthetic_fixture" if synthetic else "NI-DAQmx"
    ensure(not destination.exists(), "Choose a new result directory")
    captures = {role: base / plan[role]["capture"] for role in ("baseline", "blank", "loaded")}
    receipts = {role: json.loads((path / "capture.json").read_bytes()) for role, path in captures.items()}
    ensure(all(r["source"] == source for r in receipts.values()), "Capture source differs from the selected trial type")
    rig_hashes = {r["rig_sha256"] for r in receipts.values()}
    serials = {r.get("device_serial") for r in receipts.values()}
    ensure(len(rig_hashes) == len(serials) == 1 and (synthetic or all(serials)), "Captures must share the calibrated rig and DAQ serial")
    ensure(len({r["bridge_sha256"] for r in receipts.values()}) == 3, "Supply three independent raw acquisitions")
    budgets = {"pose_limits": ("m", "deg"), "blank_limits": ("rms_N", "peak_N"),
               "limits": ("max_pad_position_error_m", "force_vector_rms_error_N",
                          "peak_magnitude_error_N", "impulse_vector_error_Ns")}
    for group, keys in budgets.items():
        for key in keys:
            value = plan.get(group, {}).get(key)
            ensure(type(value) in (int, float) and math.isfinite(value) and value > 0,
                   "Declare a positive limit for " + group + "." + key)
    rig, _ = read_config(captures["loaded"] / "rig.json")
    mounted = check(base / plan["mount_plan"], synthetic=synthetic)
    ensure(mounted["rig_sha256"] in rig_hashes, "Mounted load checks used another rig")
    for challenge in mounted["trials"]:
        ensure(challenge["passed"],
               f'Mounted check failed on {challenge["side"]} {challenge["axis"]} '
               f'at {challenge["force_N"]:+g} N. Loaded error {challenge["loaded_error_N"]:.4g} N, '
               f'opposite pad {challenge["opposite_pad_N"]:.4g} N, zero return {challenge["zero_return_N"]:.4g} N, '
               f'noise RMS {challenge["noise_rms_N"]:.4g} N.')
    if not synthetic or next(iter(serials)) is not None:
        ensure(mounted["device_serial"] in serials, "Mounted load checks used another digitizer")
    poses = {role: base / plan[role]["poses"] for role in captures}
    ensure(len({p.resolve() for p in poses.values()}) == 3, "Supply each acquisition's original pose trace")
    ensure(destination.parent.is_dir(), "Create the destination parent directory")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".towel-trial-") as scratch:
        scratch = Path(scratch)
        decoded = {role: scratch / (role + "-decoded") for role in captures}
        for role, path in captures.items():
            decode(path, decoded[role])
        result = scratch / "result"
        result.mkdir()
        marker_survey = None
        if plan.get("marker_survey") is not None:
            marker_survey = result / "marker-survey.json"
            shutil.copyfile(base / plan["marker_survey"], marker_survey)
        def pair(role, out, **proof):
            def pose_events(which):
                name = plan[which].get("pose_acks")
                return base / name if name else None
            timing = plan.get("clock_limits", {}) if pose_events(role) or pose_events("baseline") else {}
            return align(decoded[role], decoded["baseline"], poses[role], poses["baseline"], out,
                         plan["pose_limits"]["m"], plan["pose_limits"]["deg"],
                         loaded_pose_events=pose_events(role), unloaded_pose_events=pose_events("baseline"),
                         marker_survey=marker_survey, **timing, **proof)
        blank = pair("blank", result / "blank", blank_limits=(plan["blank_limits"]["rms_N"], plan["blank_limits"]["peak_N"]))
        residual = blank["empty_repeat"]
        for side, error in residual["fingertips"].items():
            ensure(error["passed"],
                   f'Empty {side} fingertip exceeds its measurement budget. '
                   f'RMS {error["rms_N"]:.4g} N (limit {residual["rms_limit_N"]:.4g}), '
                   f'peak {error["peak_N"]:.4g} N (limit {residual["peak_limit_N"]:.4g}).')
        pair("loaded", result / "aligned", blank_check=result / "blank")
        write(result / "mounted.json", mounted)
        def artifact(path):
            return dict(path=str(path.relative_to(result)), sha256=file_id(path))
        setup = base / plan["setup_record"]
        saved_setup = result / ("setup-record" + setup.suffix)
        shutil.copyfile(setup, saved_setup)
        controls = result / "executed-controls.f32"
        shutil.copyfile(base / plan["executed_controls"], controls)
        manifest = dict(trial_id=plan["trial_id"], trial_kind=source if synthetic else "hardware",
                        robot_model="Franka Panda", robot_serial=plan["robot_serial"], specimen_id=plan["specimen_id"],
                        sync_trigger_id=plan["sync_trigger_id"], trigger_s=0., force_convention="world_N_on_jaw",
                        reference_recording_sha256=fold_hash, setup_record=artifact(saved_setup),
                        samples=artifact(result/"aligned/bilateral.csv"), control_events=artifact(result/"aligned/control-events.csv"),
                        applied_controls=artifact(controls), limits=plan["limits"],
                        sensors={s:{k:rig[s][k] for k in ("serial","calibration_id")} for s in SIDES})
        if plan.get("timing_check") is not None:
            timing = plan["timing_check"]
            raw_timing = result / "bench-timing.csv"
            shutil.copyfile(base / timing["capture"], raw_timing)
            manifest["timing_check"] = {**artifact(raw_timing), "source": timing["source"], "budget_us": timing["budget_us"],
                                        "thresholds_V": timing["thresholds_V"], "pulses": timing["pulses"]}
        write(result / "trial.json", manifest)
        report = score(fold, result / "trial.json", include_trace=True)
        write(result / "Fingertip comparison.json", report)
        write(result / "sources.json", dict(plan_sha256=file_id(plan_path), fold_sha256=fold_hash,
              capture_receipts={role:file_id(path/"capture.json") for role,path in captures.items()},
              source=source, raw_bridge_sha256={role:r["bridge_sha256"] for role,r in receipts.items()},
              poses_sha256={role:file_id(path) for role,path in poses.items()}, rig_sha256=file_id(captures["loaded"]/"rig.json")))
        ensure(plan_path.read_bytes() == plan_bytes, "Trial settings changed during the comparison")
        result.rename(destination)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fold", type=Path)
    cli.add_argument("plan", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--synthetic-fixture", action="store_true")
    args = cli.parse_args()
    try:
        report = finish(args.fold, args.plan, args.destination, True if args.synthetic_fixture else None)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        print("Cannot compare trial: " + str(error), file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(dict(source=report["trial_kind"], within_limits=report["within_limits"])))
    raise SystemExit(0 if report["within_limits"] else 2)
