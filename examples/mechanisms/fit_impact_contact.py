"""Calibrate a log-linear rate law between measured impact speeds for a selected surface."""

from impact_contact import STEP, oracle, sampled_force, scene
from hardware_force import WORKBOOK_SHA, digest, drop_trials, trimmed
from pathlib import Path
import json
import sys
import numpy as np
from scipy.optimize import brentq


def anchors(height, ref, start):
    def measure(params):
        law = {"low": params, "velocityExponents": [0.0, 0.0]}
        return sampled_force(
            oracle(scene(height, law), round(0.018 / STEP)), STEP
        ).mean(axis=0)

    # Preserve the measured peak while fitting the waveform rise separately.
    shape = start[2:]

    def residual(b):
        def peak(k):
            return measure([k, b, *shape])[0] - ref[0]

        lo, hi = 1e4, 3e5
        if peak(lo) * peak(hi) > 0:
            return None
        k = brentq(peak, lo, hi, xtol=1e-7)
        m = measure([k, b, *shape])
        return (abs(m[1] / ref[1] - 1) + 0.2 * abs(m[2] / ref[2] - 1), [k, b, *shape])

    trial = [q for b in np.arange(38, 156, 2) if (q := residual(b)) is not None]
    _, p = min(trial)
    trial.extend(
        q for b in np.linspace(p[1] - 2, p[1] + 2, 31) if (q := residual(b)) is not None
    )
    return min(trial)[1]


def fit(src, base, out):
    fitted = {}
    sh = json.loads(base.read_text())
    hs = (0.61, 1.39)
    if digest(src) != WORKBOOK_SHA:
        raise ValueError("Unexpected source workbook")
    for i, name in enumerate(("bare", "vinyl", "sportflex", "astroturf")):
        targets = [list(map(trimmed, drop_trials(src, h == 1.39, i))) for h in hs]
        p0, p1 = [
            anchors(h, [t[0], t[1], t[1]], sh[name]["low"]) for h, t in zip(hs, targets)
        ]
        e = np.log(np.array(p1[:2]) / p0[:2]) / np.log(np.sqrt(hs[1] / hs[0]))
        # Cross-Mac authoring stores only meaningful coefficient precision.
        canonical = lambda values: [float(format(v, ".12g")) for v in values]
        fitted[name] = {"low": canonical(p0), "velocityExponents": canonical(e)}
    out.write_text(json.dumps(fitted, indent=2))


if __name__ == "__main__":
    fit(*map(Path, sys.argv[1:]))
