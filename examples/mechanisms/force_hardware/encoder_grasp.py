"""Score a synchronized 2F-140 encoder/load-cell grasp with frozen calibration."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from aurova_closure import (
    TACTILE_HELP,
    RECONCILE_HELP,
    recorded_effort,
    FIXTURE,
    check_sampled_rate,
    digit_ceiling,
    infer_effort,
    rise,
)
from jaw_linkage import load_response
from drive_stop import load_profiles
from jaw_fixture import oracle, replay
from replay_aperture import read_samples


def encoder_motion(t, width, mm_per_housing_width):
    if not np.isfinite(mm_per_housing_width) or mm_per_housing_width <= 0:
        raise ValueError("The independently measured housing scale must be positive")
    if not 0.25 < t[-1] <= 100 or len(t[t <= 0.25]) < 10:
        raise ValueError(
            "Include 0.25 s at the open position and one grasp within 100 s"
        )
    grid = np.arange(int(np.floor(t[-1] * 100 + 1e-8)) + 1) * 0.01
    # Use the latest measured encoder sample (no future-width interpolation).
    ix = (np.searchsorted(t, grid + 1e-9, side="right") - 1).clip(0, len(t) - 1)
    opening = np.median(width[t <= 0.25])
    closure = (opening - width[ix]) / mm_per_housing_width
    if np.ptp(closure[grid <= 0.25]) >= 0.022:
        raise ValueError(
            "The jaws moved through the closing threshold during the open reference"
        )
    return grid, closure


def sample_signature(time, width, force):
    """Identify the same parsed samples across file renames, CSV formatting or clock origins."""
    channels = np.column_stack((time, width, force)).round(9).astype("<f8")
    channels[channels == 0] = 0.0
    return hashlib.sha256(channels.tobytes()).hexdigest()


def score(
    log,
    manifest,
    cli,
    out,
    mm_per_housing_width,
    max_bracketed_rate_error_pct=None,
    max_peak_error_pct=None,
    digit_estimates=None,
    drive_stop_profile=None,
    recorded_tactile_slew=None,
    tactile_calibration_rms_n=None,
    reconcile_tactile_rates=False,
    linkage_response=None,
):
    if max_bracketed_rate_error_pct is not None and (
        not np.isfinite(max_bracketed_rate_error_pct)
        or max_bracketed_rate_error_pct <= 0
    ):
        raise ValueError("Rate tolerance must be positive and finite")
    if max_peak_error_pct is not None and (
        not np.isfinite(max_peak_error_pct) or max_peak_error_pct <= 0
    ):
        raise ValueError("Peak tolerance must be positive and finite")
    t, width, force = read_samples(log)
    grid, closure = encoder_motion(t, width, mm_per_housing_width)
    source = json.loads(manifest.read_text())
    calibration = source.get("effortCalibration")
    signature = sample_signature(t, width, force)
    if calibration and calibration["mmPerHousingWidth"] != mm_per_housing_width:
        raise ValueError("Use the same housing scale as the fitted effort calibration")
    # The independent load-cell target is used only for scoring.
    model = source["profile"]
    contact = None if digit_estimates is None else digit_ceiling(digit_estimates, grid)
    stop = None
    if drive_stop_profile is not None:
        stop = load_profiles(drive_stop_profile, manifest, source["records"])[
            "allObjects"
        ]
    effort = infer_effort(closure, model, digit_force=contact, stop_profile=stop)
    linkage = None
    if linkage_response is not None:
        response = load_response(linkage_response, manifest)
        latest = (np.searchsorted(t, grid + 1e-9, side="right") - 1).clip(0, len(t) - 1)
        linkage = response["allObjects"], width[latest]
    effort, recorded = recorded_effort(
        grid,
        effort,
        recorded_tactile_slew,
        tactile_calibration_rms_n,
        linkage=linkage,
        reconcile=reconcile_tactile_rates,
        portable=digit_estimates,
        cadence=float(np.median(np.diff(t))),
    )
    native, trace = replay(cli, out, FIXTURE, effort, actuator="squeeze", unit="N")
    independent = oracle(FIXTURE, effort)
    oracle_error = float(np.max(np.abs(native - independent)))
    if not np.isfinite(oracle_error) or oracle_error >= 1e-5:
        raise ValueError("Native solver and MuJoCo disagree")
    annotated, _ = replay(
        cli,
        out / "Measured contact",
        FIXTURE,
        effort,
        np.interp(grid, t, force),
        actuator="squeeze",
        unit="N",
    )
    if not np.array_equal(native, annotated):
        raise ValueError("The load-cell observation changed the simulated force")
    # Compare the entire acquisition interval covered by both integrations.
    valid = t <= grid[-1] + 1e-8
    measured_rise = rise(t[valid], force[valid], sample_intervals=True)
    predicted_rise = rise(grid, native)
    peak = float(np.max(force[valid]))
    estimated = float(np.max(native))
    rate_error = None
    if measured_rise and predicted_rise and measured_rise["meanLoadingRateNPerS"] > 0:
        rate_error = 100 * abs(
            predicted_rise["meanLoadingRateNPerS"]
            / measured_rise["meanLoadingRateNPerS"]
            - 1
        )
    result = {
        **recorded,
        **(
            {
                "effortInput": "encoder and calibrated DIGIT force",
                "digitEstimatesSHA256": hashlib.sha256(
                    digit_estimates.read_bytes()
                ).hexdigest(),
            }
            if digit_estimates is not None
            else {}
        ),
        "sourceSHA256": hashlib.sha256(log.read_bytes()).hexdigest(),
        "profileManifestSHA256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "mmPerHousingWidth": mm_per_housing_width,
        "measuredSamples": int(valid.sum()),
        "simulatedSamples": len(grid),
        "maxAcquisitionIntervalS": float(np.max(np.diff(t))),
        "measuredRise": measured_rise,
        "predictedRise": predicted_rise,
        "loadingRateErrorPct": rate_error,
        "measuredPeakN": peak,
        "predictedPeakN": estimated,
        "peakErrorPct": 100 * abs(estimated / peak - 1) if peak > 0 else None,
        "rmsN": float(
            np.mean((np.interp(t[valid], grid, native) - force[valid]) ** 2) ** 0.5
        ),
        "oracleMaxN": oracle_error,
        "nativeTraceSHA256": trace,
    }
    if linkage_response is not None:
        result["linkageResponseSHA256"] = hashlib.sha256(
            linkage_response.read_bytes()
        ).hexdigest()
    if stop is not None:
        result["driveStopCalibration"] = stop
        result["driveStopProfileSHA256"] = hashlib.sha256(
            drive_stop_profile.read_bytes()
        ).hexdigest()
    if calibration:
        result["captureRole"] = (
            "calibration replay"
            if signature in calibration["calibrationSampleSHA256s"]
            else "separate capture"
        )
    if max_bracketed_rate_error_pct is not None:
        result["sampledRateCheck"] = check_sampled_rate(
            measured_rise, predicted_rise, max_bracketed_rate_error_pct
        )
    if max_peak_error_pct is not None:
        error = result["peakErrorPct"]
        result["peakCheck"] = {
            "limitPct": max_peak_error_pct,
            "passed": error is not None and error < max_peak_error_pct,
        }
    if max_peak_error_pct is not None or max_bracketed_rate_error_pct is not None:
        result["passedRequestedChecks"] = (
            result.get("captureRole") != "calibration replay"
            and ("peakCheck" not in result or result["peakCheck"]["passed"])
            and (
                "sampledRateCheck" not in result
                or result["sampledRateCheck"]["status"] == "pass"
            )
        )
    (out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("log", "manifest", "cli", "out"):
        p.add_argument(field, type=Path)
    p.add_argument(
        "--mm-per-housing-width",
        type=float,
        required=True,
        help="Physical millimeters per projected housing width from an independent jaw-scale calibration",
    )
    p.add_argument(
        "--max-bracketed-rate-error-pct",
        type=float,
        help="Require the loading-rate error to stay below this tolerance anywhere inside the measured crossing intervals",
    )
    p.add_argument(
        "--max-peak-error-pct",
        type=float,
        help="Require absolute peak-force error below this percentage",
    )
    p.add_argument(
        "--digit-estimates",
        type=Path,
        help="Time-aligned DIGIT estimate CSV on the same elapsed clock",
    )
    p.add_argument(
        "--drive-stop-profile",
        type=Path,
        help="Optional stop calibration bound to the original geometry and effort manifest",
    )
    p.add_argument("--recorded-tactile-slew", type=Path, help=TACTILE_HELP)
    p.add_argument(
        "--tactile-calibration-rms-n",
        type=float,
        help="Independent force calibration RMS in newtons",
    )
    p.add_argument(
        "--reconcile-tactile-rates", action="store_true", help=RECONCILE_HELP
    )
    p.add_argument(
        "--linkage-response",
        type=Path,
        help="2F-140 aperture response calibration JSON",
    )
    result = score(**vars(p.parse_args()))
    if (
        "passedRequestedChecks" in result
        and result.get("captureRole") == "calibration replay"
    ):
        raise SystemExit(
            "Calibration replay. Supply a separate recording to qualify the fitted profile."
        )
    if "sampledRateCheck" in result and result["sampledRateCheck"]["status"] != "pass":
        raise SystemExit(
            "Sample-bracketed loading-rate target missed or unresolved. See scores.json."
        )
    if "peakCheck" in result and not result["peakCheck"]["passed"]:
        raise SystemExit("Peak-force target missed or unresolved. See scores.json.")
    if result["loadingRateErrorPct"] is None and (
        "peakCheck" not in result or "sampledRateCheck" in result
    ):
        raise SystemExit("No scorable loading event. See scores.json.")
