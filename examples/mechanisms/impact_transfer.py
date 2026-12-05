"""Retrospective leave-one-surface-out test of impact-speed response.

The low-height damping ratio is the predictor. High-height observations of the
target surface are excluded from estimation of both speed exponents.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def leave_one_out(low_profiles, calibrated):
    fitted = {}
    for target, low in low_profiles.items():
        others = [s for s in low_profiles if s != target]

        def damping_ratio(s):
            k, b = low_profiles[s]["low"][:2]
            return b / (2 * np.sqrt(k))

        design = np.c_[[damping_ratio(s) for s in others], np.ones(len(others))]
        exponent = np.array([calibrated[s]["velocityExponents"] for s in others])
        slope, offset = np.linalg.lstsq(design, exponent, rcond=None)[0]
        fitted[target] = {
            "low": low["low"],
            "velocityExponents": [
                float(format(e, ".12g")) for e in slope * damping_ratio(target) + offset
            ],
            "trainingSurfaces": others,
        }
    return fitted


# Source specimen thicknesses in metres (Smith and Ditroilo, Methods).
LAYER_M = {"bare": 0.0, "vinyl": 0.005, "sportflex": 0.0135, "astroturf": 0.0135}


def backing_transfer(low, calibrated, layers=LAYER_M):
    """Transfer from other material speed sweeps and the target's low drop."""
    ratio = np.sqrt(1.39 / 0.61)

    def thin(name):
        distance = np.sqrt(2 * 9.81 * 0.61 / low[name][0])
        return layers[name] < distance / 2

    fitted = {}
    for target in sorted(low):
        donors = sorted(name for name in low if name != target)
        if len(donors) < 2:
            raise ValueError("At least two donor surfaces are required")
        # Average tied coordinates before selecting the local slope.
        groups = {}
        high_damping = []
        for donor in donors:
            b = low[donor][1]
            k_exp, b_exp = calibrated[donor]["velocityExponents"]
            groups.setdefault(b, []).append(k_exp)
            high_damping.append(np.log(b) + b_exp * np.log(ratio))
        xs = np.array(sorted(groups))
        ys = np.array([np.mean(groups[x]) for x in xs])
        b0 = low[target][1]
        estimate = ys[0]
        if len(xs) > 1:
            i = int(np.clip(np.searchsorted(xs, b0) - 1, 0, len(xs) - 2))
            estimate = ys[i] + (ys[i + 1] - ys[i]) * (b0 - xs[i]) / (xs[i + 1] - xs[i])
        # One Hertzian v^(2/5) prior on effective stiffness.
        k_exp = (len(donors) * estimate + 0.4) / (len(donors) + 1)
        if thin(target):
            peers = [calibrated[s]["velocityExponents"][0] for s in donors if thin(s)]
            k_exp = np.mean([k_exp, *peers])
        b_exp = (np.mean(high_damping) - np.log(b0)) / np.log(ratio)
        fitted[target] = {
            "low": low[target],
            "velocityExponents": [float(format(v, ".12g")) for v in (k_exp, b_exp)],
            "trainingSurfaces": donors,
            "integrationStepSeconds": 0.000003125,
        }
    return fitted


def low_anchors(workbook, inputs):
    from fit_impact_contact import anchors
    from hardware_force import WORKBOOK_SHA, digest, drop_trials, trimmed
    from impact_contact import SURFACES

    if digest(workbook) != WORKBOOK_SHA:
        raise ValueError("Unexpected source workbook")
    result = {}
    for column, surface in enumerate(SURFACES):
        peak, rate = map(trimmed, drop_trials(workbook, False, column))
        fit = anchors(0.61, [peak, rate, rate], inputs[surface]["low"])
        result[surface] = [float(format(v, ".12g")) for v in fit]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("low", "calibrated", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--workbook",
        type=Path,
        help="Use low-drop fits and layer thickness for transfer",
    )
    args = parser.parse_args()
    inputs = json.loads(args.low.read_text())
    calibrated = json.loads(args.calibrated.read_text())
    if args.workbook:
        profile = backing_transfer(low_anchors(args.workbook, inputs), calibrated)
    else:
        profile = leave_one_out(inputs, calibrated)
    args.out.write_text(json.dumps(profile, indent=2))
