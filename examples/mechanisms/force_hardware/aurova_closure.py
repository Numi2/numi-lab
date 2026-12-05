"""Check a camera-driven UR5e/2F-140 normal-force estimate against ten real grasps."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from recorded_slew import condition_recording, fixture_response, reconcile_recordings
from jaw_linkage import load_response
from drive_stop import DriveStop, load_profiles
from jaw_fixture import effort_fixture, oracle, replay

# This reduced fixture transmits inferred squeeze effort into a unilateral contact.
# Its controls contain no fingertip readings. Optical housing travel is normalized
# independently in each camera view and has no calibrated conversion to millimeters.
FIXTURE = effort_fixture("UR5e 2F-140 optical grip - estimated motor effort")


def digit_ceiling(path, grid):
    """Hold each tared, independent DIGIT estimate until its next captured frame."""
    table = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    if not {"time_s", "digit_estimated_normal_N"} <= set(table.dtype.names or ()):
        raise ValueError("Expected time_s and digit_estimated_normal_N")
    time, force = table["time_s"], table["digit_estimated_normal_N"]
    if (
        len(time) < 2
        or not np.all(np.isfinite(time))
        or not np.all(np.isfinite(force))
        or np.any(np.diff(time) <= 0)
        or time[0] > grid[0] + 1e-9
        or time[-1] < grid[-1] - 1e-9
    ):
        raise ValueError(
            "DIGIT timestamps must increase and span the entire grasp on the same clock"
        )
    if len(grid) < 26 or not np.allclose(np.diff(grid), 0.01):
        raise ValueError(
            "DIGIT conditioning requires 250 ms of open jaws on the 100 Hz simulation clock"
        )
    held = force[np.searchsorted(time, grid + 1e-9, side="right") - 1]
    base = np.median(held[:26])
    noise = 1.4826 * np.median(np.abs(held[:26] - base))
    above = np.maximum(0.0, held - base - 2 * noise)
    contact = np.maximum(0.0, held * (1 - np.exp(-above / max(0.4, 4 * noise))))
    contact[:26] = 0.0
    return contact


def infer_effort(closure, profile, *, digit_force=None, stop_profile=None):
    if digit_force is not None and (
        len(digit_force) != len(closure)
        or not np.all(np.isfinite(digit_force))
        or np.any(digit_force < 0)
    ):
        raise ValueError(
            "Expected one nonnegative optical force estimate per jaw sample"
        )
    stop = DriveStop(closure, stop_profile) if stop_profile is not None else None
    position = np.empty_like(closure)
    effort = np.empty_like(closure)
    filtered = baseline = float(closure[0])
    furthest = fastest = current = 0.0
    closing = loaded = False
    held_effort = 0.0
    for i, observed in enumerate(closure):
        filtered += 0.4 * (observed - filtered)
        position[i] = filtered
        velocity = (filtered - position[max(0, i - 10)]) / 0.10
        furthest = max(furthest, filtered)
        fastest = max(fastest, velocity)
        if filtered - baseline >= 0.022 and fastest > 0.09:
            closing = True
        retreat = furthest - filtered
        if (
            closing
            and not loaded
            and retreat <= profile["releaseHousingWidths"]
            and velocity < fastest * profile["stallSpeedFraction"]
        ):
            loaded = True
            held_effort = np.clip(
                profile["effortNPerHousingWidth"] * filtered,
                0.0,
                profile["effortLimitN"],
            )
        if loaded and (retreat > profile["releaseHousingWidths"] or velocity < -0.12):
            closing = loaded = False
            baseline = furthest = filtered
            fastest = 0.0
        rate_scale, ceiling_scale = (
            stop.update(i, loaded) if stop is not None else (1.0, 1.0)
        )
        if loaded:
            # Onward jaw travel relieves some spring compression as motor effort builds.
            advance = max(0.0, filtered - (position[i - 1] if i else filtered))
            increment = max(
                0.0,
                0.01 * profile["motorLoadingRateNPerS"] * rate_scale
                - profile["travelStiffnessNPerHousingWidth"] * advance,
            )
            current = min(held_effort * ceiling_scale, current + increment)
        else:
            current *= np.exp(-0.01 / 0.045)
        effort[i] = current
        if digit_force is not None:
            # The measured ceiling gains authority as motor load approaches stall.
            blend = np.clip((current / max(0.01, held_effort) - 0.5) / 0.2, 0.0, 1.0)
            effort[i] += blend * (min(current, digit_force[i]) - current)
    return effort


def rise(t, signal, *, sample_intervals=False):
    finite = np.isfinite(signal)
    if finite.sum() < 10:
        return None
    base = np.median(signal[finite][:10])
    peak = int(np.nanargmax(signal))
    amplitude = signal[peak] - base
    points = []
    intervals = []
    for fraction in (0.1, 0.9):
        threshold = base + fraction * amplitude
        crosses = np.flatnonzero(
            (signal[:peak] < threshold) & (threshold <= signal[1 : peak + 1])
        )
        if not len(crosses):
            return None
        k = crosses[0]
        if sample_intervals:
            intervals.append([float(t[k]), float(t[k + 1])])
        points.append(
            float(
                t[k]
                + (t[k + 1] - t[k])
                * (threshold - signal[k])
                / (signal[k + 1] - signal[k])
            )
        )
    duration = points[1] - points[0]
    if duration <= 0:
        return None
    result = {
        "t10": points[0],
        "t90": points[1],
        "riseS": duration,
        "meanLoadingRateNPerS": float(0.8 * amplitude / duration),
    }

    if sample_intervals:
        result["crossingSamplePairsS"] = intervals
        result["forceChange10To90N"] = float(0.8 * amplitude)
    return result


def check_sampled_rate(reference, predicted, limit_pct):
    """Vary each crossing within its two samples, keeping observed amplitude fixed."""
    if not np.isfinite(limit_pct) or limit_pct <= 0:
        raise ValueError("Rate tolerance must be positive and finite")
    if not reference or not predicted:
        return {"status": "unresolved", "limitPct": limit_pct, "reason": "missing rise"}
    early, late = reference["crossingSamplePairsS"]
    # Relative rate = predicted rate times plausible measured duration / force change.
    factor = predicted["meanLoadingRateNPerS"] / reference["forceChange10To90N"]
    low = factor * max(0.0, late[0] - early[1])
    high = factor * (late[1] - early[0])
    best = 100 * max(0.0, low - 1.0, 1.0 - high)
    worst = 100 * max(abs(low - 1.0), abs(high - 1.0))
    status = "unresolved"
    if worst < limit_pct:
        status = "pass"
    elif best >= limit_pct:
        status = "fail"
    return {
        "status": status,
        "limitPct": limit_pct,
        "bestErrorPct": best,
        "worstErrorPct": worst,
    }


TACTILE_HELP = (
    "Separate recorded optical force estimate on the same clock. "
    "Offline reconstruction uses the complete loading limb."
)


RECONCILE_HELP = "Use agreement between two recorded optical force estimates to correct peak or loading duration."


def recorded_effort(
    time,
    prior,
    recording,
    rms_n,
    *,
    reconcile=False,
    portable=None,
    cadence=None,
    linkage=None,
):
    if linkage is not None and not reconcile:
        raise ValueError("Linkage response requires paired tactile reconciliation")
    if reconcile and (recording is None or portable is None or cadence is None):
        raise ValueError(
            "Tactile rate reconciliation needs both force estimates and the original jaw sampling interval"
        )
    if (recording is None) != (rms_n is None):
        raise ValueError(
            "Supply both the recorded tactile estimate and its calibration RMS"
        )
    if recording is None:
        return prior, {}
    integrate = fixture_response(FIXTURE)
    result, evidence = condition_recording(
        time, prior, recording, rms_n, integrate, rise
    )
    details = {"recordedTactileSlew": evidence}
    if reconcile:
        result, details["recordedTactileAgreement"] = reconcile_recordings(
            time,
            result,
            recording,
            portable,
            rms_n,
            cadence,
            evidence["status"],
            integrate,
            rise,
            linkage,
        )
    return result, details


def run_trial(
    root,
    record,
    profile,
    cli,
    out,
    digit_estimates=None,
    stop_profile=None,
    recorded_tactile_slew=None,
    tactile_calibration_rms_n=None,
    reconcile_tactile_rates=False,
    linkage=None,
):
    file = root / record["file"]
    if hashlib.sha256(file.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Source mismatch in {file}")
    rows = np.genfromtxt(file, delimiter=",", names=True)
    t, x, other, measured = (
        rows[k]
        for k in (
            "elapsed_s",
            "closure_housing_widths",
            "check_closure_housing_widths",
            "measured_N",
        )
    )
    if (
        not np.allclose(np.diff(t), 0.01)
        or not np.isfinite(x).all()
        or not np.isfinite(other).all()
    ):
        raise ValueError(f"Invalid camera trajectory in {file}")
    contact = None if digit_estimates is None else digit_ceiling(digit_estimates, t)
    effort = infer_effort(x, profile, digit_force=contact, stop_profile=stop_profile)
    options = dict(
        linkage=linkage,
        reconcile=reconcile_tactile_rates,
        portable=digit_estimates,
        cadence=record.get("medianClockStepMs", 0.0) / 1000.0,
    )
    effort, recorded = recorded_effort(
        t, effort, recorded_tactile_slew, tactile_calibration_rms_n, **options
    )
    native, trace = replay(cli, out, FIXTURE, effort, actuator="squeeze", unit="N")
    comparison = oracle(FIXTURE, effort)
    if native.shape != t.shape or np.max(abs(native - comparison)) >= 1e-5:
        raise ValueError(f"Independent solver disagreement in {file}")
    # Each Apple workbench can inspect the physical reference up to its first
    # missing measurement. The full CSV keeps every later measured interval.
    missing = np.flatnonzero(~np.isfinite(measured))
    end = int(missing[0]) if len(missing) else len(t)
    if end >= 2:
        annotated, _ = replay(
            cli,
            out / "Measured contact",
            FIXTURE,
            effort[:end],
            measured[:end],
            actuator="squeeze",
            unit="N",
        )
        if not np.array_equal(annotated, native[:end]):
            raise ValueError("Adding a force observation changed the simulated trace")
    mask = (t >= 0.25) & np.isfinite(measured)
    peak = float(max(measured[mask]))
    predicted_peak = float(max(native[mask]))
    rms = float(np.sqrt(np.mean((native[mask] - measured[mask]) ** 2)))
    observed_rise = rise(t, np.where(mask, measured, np.nan))
    predicted_rise = rise(t, np.where(mask, native, np.nan))
    peak_error = abs(predicted_peak - peak)
    alternate_effort = infer_effort(
        other, profile, digit_force=contact, stop_profile=stop_profile
    )
    alternate_effort, _ = recorded_effort(
        t, alternate_effort, recorded_tactile_slew, tactile_calibration_rms_n, **options
    )
    alternative = oracle(FIXTURE, alternate_effort)
    np.savetxt(
        out / "comparison.csv",
        np.c_[t, x, effort, measured, native, comparison],
        delimiter=",",
        comments="",
        fmt="%.10g",
        header="time_s,optical_closure_housing_widths,inferred_motor_effort_N,measured_N,numi_N,mujoco_N",
    )
    return {
        **recorded,
        **(
            {
                "effortInput": "jaw motion and calibrated DIGIT force",
                "digitEstimatesSHA256": hashlib.sha256(
                    digit_estimates.read_bytes()
                ).hexdigest(),
            }
            if digit_estimates is not None
            else {}
        ),
        "object": record["name"],
        "split": record["split"],
        "samples": int(mask.sum()),
        "rmsN": rms,
        "measuredPeakN": peak,
        "predictedPeakN": predicted_peak,
        "peakAbsN": peak_error,
        "peakPct": 100 * peak_error / peak,
        "waveformPass": rms <= max(2.0, 0.15 * np.ptp(measured[mask])),
        "peakPass": peak_error <= max(3.0, 0.15 * peak),
        "measuredRise": observed_rise,
        "predictedRise": predicted_rise,
        "riseErrorPct": 100 * abs(predicted_rise["riseS"] / observed_rise["riseS"] - 1)
        if predicted_rise and observed_rise
        else None,
        "loadingRateErrorPct": 100
        * abs(
            predicted_rise["meanLoadingRateNPerS"]
            / observed_rise["meanLoadingRateNPerS"]
            - 1
        )
        if predicted_rise and observed_rise
        else None,
        "oracleMaxN": float(max(abs(native - comparison))),
        "alternateTrackingRmsChangeN": float(
            np.sqrt(np.mean((native[mask] - alternative[mask]) ** 2))
        ),
        "zeroRmsN": float(np.sqrt(np.mean(measured[mask] ** 2))),
        "trainingMeanRmsN": float(
            np.sqrt(np.mean((profile["trainingMeanN"] - measured[mask]) ** 2))
        ),
        "nativeTraceSHA256": trace,
        "workbenchMeasuredPrefixSamples": end,
    }


def load_chart_readings(path, manifest_path, records):
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    data = json.loads(path.read_text())
    if data["datasetManifestSHA256"] != digest or set(data["records"]) != set(records):
        raise ValueError(
            "Chart readings must match this dataset and cover every object"
        )
    for idx, entry in data["records"].items():
        views = entry["viewsNPerS"]
        if (
            entry["object"] != records[idx]["name"]
            or not isinstance(views, dict)
            or len(views) < 2
            or any(not np.isfinite(rate) or rate <= 0 for rate in views.values())
        ):
            raise ValueError(
                f"Expected two or more positive chart readings for object {idx}"
            )
    return data["records"]


def chart_agreement(views, predicted):
    low, high = min(views.values()), max(views.values())
    worst = None
    if predicted is not None:
        rate = predicted["meanLoadingRateNPerS"]
        worst = 100 * max(abs(rate / low - 1), abs(rate / high - 1))
    return {
        "count": len(views),
        "minNPerS": low,
        "maxNPerS": high,
        "minPossibleWorstErrorPct": 100 * (high - low) / (high + low),
        "worstErrorPct": worst,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("cli", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--object-held-out",
        action="store_true",
        help="Use the fit that excluded this entire object",
    )
    parser.add_argument(
        "--max-loading-rate-error-pct",
        type=float,
        metavar="PERCENT",
        help="Require every object to have less than this 10–90%% mean loading-rate error",
    )
    parser.add_argument(
        "--peak-error-limit",
        action="append",
        nargs=2,
        metavar=("OBJECT_ID", "PERCENT"),
        default=[],
        help="Require an object's peak error below this percentage (repeatable)",
    )
    parser.add_argument(
        "--chart-readings",
        type=Path,
        help="Also score every independent rendering of the same reference event",
    )
    parser.add_argument(
        "--digit-estimates",
        type=Path,
        help="Folder of timestamped DIGIT force estimates, one OBJECT_ID.csv per grasp",
    )
    parser.add_argument(
        "--detect-drive-stop",
        action="store_true",
        help="Use the stop model calibrated on the other objects",
    )
    parser.add_argument(
        "--recorded-tactile-slew",
        type=Path,
        metavar="DIRECTORY",
        help=TACTILE_HELP + " Supply one OBJECT_ID.csv per grasp.",
    )
    parser.add_argument(
        "--tactile-calibration-rms-n",
        type=float,
        help="Independent force calibration RMS in newtons",
    )
    parser.add_argument(
        "--reconcile-tactile-rates", action="store_true", help=RECONCILE_HELP
    )
    parser.add_argument(
        "--linkage-response", type=Path, help="Calibrated 2F-140 aperture response JSON"
    )
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    stops = None
    linkage = None
    if args.linkage_response is not None:
        if not args.object_held_out or not args.reconcile_tactile_rates:
            parser.error(
                "Benchmark linkage response requires object holdout and paired tactile reconciliation"
            )
        linkage = load_response(
            args.linkage_response, args.dataset / "manifest.json", manifest["records"]
        )
    if args.detect_drive_stop:
        if not args.object_held_out:
            parser.error("Drive-stop comparison requires --object-held-out")
        stops = load_profiles(
            args.dataset / "drive-stop.json",
            args.dataset / "manifest.json",
            manifest["records"],
        )["objectHeldOut"]
    chart = None
    if args.chart_readings is not None:
        chart = load_chart_readings(
            args.chart_readings, args.dataset / "manifest.json", manifest["records"]
        )
    peak_limits = {}
    for idx, raw in args.peak_error_limit:
        if idx not in manifest["records"] or idx in peak_limits:
            parser.error(f"Unknown or repeated peak target object: {idx}")
        try:
            peak_limits[idx] = float(raw)
        except ValueError:
            parser.error(f"Invalid peak error limit: {raw}")
    rate_limit = args.max_loading_rate_error_pct
    limits = list(peak_limits.values())
    if rate_limit is not None:
        limits.append(rate_limit)
    if any(not np.isfinite(limit) or limit <= 0 for limit in limits):
        parser.error("Percentage limits must be positive and finite")
    scores = {
        idx: run_trial(
            args.dataset,
            rec,
            (
                manifest["objectHeldOutProfiles"][idx]
                if args.object_held_out
                else manifest["profile"]
            ),
            args.cli,
            args.out / idx,
            args.digit_estimates / f"{idx}.csv"
            if args.digit_estimates is not None
            else None,
            stops[idx] if stops is not None else None,
            args.recorded_tactile_slew / f"{idx}.csv"
            if args.recorded_tactile_slew is not None
            else None,
            args.tactile_calibration_rms_n,
            args.reconcile_tactile_rates,
            (linkage["objectHeldOut"][idx], linkage["contactApertureMm"][idx])
            if linkage is not None
            else None,
        )
        for idx, rec in manifest["records"].items()
    }
    if linkage is not None:
        sha = hashlib.sha256(args.linkage_response.read_bytes()).hexdigest()
        for row in scores.values():
            row["linkageResponseSHA256"] = sha
    if stops is not None:
        for idx, row in scores.items():
            row["driveStopCalibration"] = stops[idx]
    if chart is not None:
        for idx, row in scores.items():
            row["chartAgreement"] = chart_agreement(
                chart[idx]["viewsNPerS"], row["predictedRise"]
            )
    if args.object_held_out:
        for row in scores.values():
            row["split"] = "object held out"
    (args.out / "scores.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False, default=lambda v: v.item())
    )

    if limits:
        checks = []
        for idx, row in scores.items():
            targets = [
                ("loadingRateErrorPct", rate_limit),
                ("peakPct", peak_limits.get(idx)),
            ]
            if chart is not None and rate_limit is not None:
                targets.append(("worstChartRateErrorPct", rate_limit))
            for metric, limit in targets:
                if limit is None:
                    continue
                value = (
                    row["chartAgreement"]["worstErrorPct"]
                    if metric == "worstChartRateErrorPct"
                    else row[metric]
                )
                checks.append(
                    {
                        "objectId": idx,
                        "object": row["object"],
                        "metric": metric,
                        "valuePct": value,
                        "limitPct": limit,
                        "passed": value is not None and value < limit,
                    }
                )
        passed = all(check["passed"] for check in checks)
        (args.out / "qualification.json").write_text(
            json.dumps({"passed": passed, "checks": checks}, indent=2, allow_nan=False)
        )
        if not passed:
            raise SystemExit("Grasp accuracy targets missed. See qualification.json.")


if __name__ == "__main__":
    main()
