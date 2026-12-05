"""Commission 2F-140 motor effort and loading slew from separate encoder/load-cell captures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from aurova_closure import FIXTURE, infer_effort, rise
from encoder_grasp import encoder_motion, sample_signature
from jaw_fixture import oracle
from replay_aperture import read_samples
from scipy.optimize import least_squares


def scaled_profile(base, ceiling_ratio, slew_ratio):
    fitted = dict(base)
    for key in ("effortLimitN", "effortNPerHousingWidth"):
        fitted[key] *= ceiling_ratio
    fitted["motorLoadingRateNPerS"] *= slew_ratio
    return fitted


def targets(time, force):
    event = rise(time, force)
    peak = float(np.max(force))
    if event is None or peak <= 0 or event["meanLoadingRateNPerS"] <= 0:
        raise ValueError(
            "The recording needs a positive peak and a measurable loading event"
        )
    return np.array([peak, event["meanLoadingRateNPerS"]])


def calibrate(base_manifest, captures, mm_per_housing_width):
    original_bytes = base_manifest.read_bytes()
    original = json.loads(original_bytes)
    base = original["profile"]
    previous = original.get("effortCalibration", {})
    if previous and previous["mmPerHousingWidth"] != mm_per_housing_width:
        raise ValueError("The base calibration uses a different housing scale")
    inputs = []
    motions = []
    seen = set()
    for capture in captures:
        time, width, force = read_samples(capture)
        grid, closure = encoder_motion(time, width, mm_per_housing_width)
        valid = time <= grid[-1] + 1e-8
        measured = targets(time[valid], force[valid])
        signature = sample_signature(time, width, force)
        if signature in seen:
            raise ValueError("The same recording was supplied more than once")
        seen.add(signature)
        inputs.append(
            {
                "file": capture.name,
                "sampleSHA256": signature,
                "fileSHA256": hashlib.sha256(capture.read_bytes()).hexdigest(),
                "peakN": measured[0],
                "loadingRateNPerS": measured[1],
            }
        )
        motions.append((grid, closure, measured))
    if not motions:
        raise ValueError("Supply at least one calibration capture")

    def residual(log_gains):
        profile = scaled_profile(base, *np.exp(log_gains))
        rows = []
        for grid, closure, measured in motions:
            reaction = oracle(FIXTURE, infer_effort(closure, profile))
            rows.extend(np.log(targets(grid, reaction) / measured))
        return np.asarray(rows)

    result = least_squares(
        residual,
        [0.0, 0.0],
        bounds=(np.log(0.25), np.log(4.0)),
        diff_step=1e-4,
        gtol=1e-10,
    )
    singular = np.linalg.svd(result.jac, compute_uv=False)
    if not result.success or singular[-1] < 0.01 or np.any(result.active_mask):
        raise ValueError(
            "The calibration recordings did not independently resolve ceiling and slew within the supported fourfold range"
        )
    ceiling, slew = np.exp(result.x)
    errors = 100 * np.abs(np.expm1(result.fun.reshape(-1, 2)))
    for info, (peak, rate) in zip(inputs, errors, strict=True):
        info.update(fittedPeakErrorPct=peak, fittedRateErrorPct=rate)
    return {
        "profile": scaled_profile(base, ceiling, slew),
        "effortCalibration": {
            "baseManifestSHA256": hashlib.sha256(original_bytes).hexdigest(),
            "mmPerHousingWidth": mm_per_housing_width,
            "ceilingRatioToBase": ceiling,
            "slewRatioToBase": slew,
            "inputs": inputs,
            "calibrationSampleSHA256s": sorted(
                seen.union(previous.get("calibrationSampleSHA256s", []))
            ),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--mm-per-housing-width", type=float, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {
        p.resolve() for p in [args.base_manifest, *args.captures]
    }:
        parser.error("Choose a separate output file for the fitted profile")
    profile = calibrate(args.base_manifest, args.captures, args.mm_per_housing_width)
    args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")
