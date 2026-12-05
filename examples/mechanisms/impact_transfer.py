"""Retrospective leave-one-surface-out test of impact-speed response.

The low-height damping ratio is the predictor. High-height observations of the
target surface are excluded from estimation of both speed exponents.
"""

import json
from pathlib import Path
import sys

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
        fitted[target] = dict(
            low=low["low"],
            velocityExponents=[
                float(format(e, ".12g")) for e in slope * damping_ratio(target) + offset
            ],
            trainingSurfaces=others,
        )
    return fitted


if __name__ == "__main__":
    inputs, full, output = map(Path, sys.argv[1:])
    output.write_text(
        json.dumps(
            leave_one_out(json.loads(inputs.read_text()), json.loads(full.read_text())),
            indent=2,
        )
    )
