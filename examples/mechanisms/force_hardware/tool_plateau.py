"""Identify the force controller's DC gain from sustained contacts at the calibration reach."""

from pathlib import Path
import json
import sys
import numpy as np
from toolstudy import simulate, unpack


def identify(src, par):
    actual = []
    fitted = []
    for force in range(1, 11):
        t, g, f = unpack(src / f"przebieg_F{force}_d75.fig")
        on = np.flatnonzero(np.diff(g) == 1) + 1
        off = np.flatnonzero(np.diff(g) == -1) + 1
        plateaus = []
        for a in on:
            after = off[off > a]
            if len(after):
                sel = (t > t[a] + 1.5) & (t < t[after[0]] - 0.25)
                if sel.any():
                    plateaus.append(np.mean(f[sel]))
        actual.append(np.mean(plateaus))
        fitted.append(simulate(par, force, np.ones(600))[-1])
    scale = np.array(fitted) / (par[-1] + np.arange(1, 11) * par[-2])
    # Separate DC gain from the loading transient. Balance relative error across setpoints.
    A = np.c_[np.arange(1, 11), np.ones(10)] * scale[:, None]
    w = 1.0 / np.sqrt(actual)
    gain, offset = np.linalg.lstsq(A * w[:, None], np.array(actual) * w, rcond=None)[0]
    result = [*par[:4], gain, offset]
    print(
        "gain and offset",
        gain,
        offset,
        "75 cm bias",
        (A @ np.r_[gain, offset] - actual).round(3),
        flush=True,
    )
    return result


if __name__ == "__main__":
    src = Path(sys.argv[1])
    p = identify(src, json.loads(Path("tool-fit.json").read_text()))
    Path("tool-plateau.json").write_text(json.dumps(p))
