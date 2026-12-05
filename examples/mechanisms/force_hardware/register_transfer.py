"""Learn the normalized register response on different materials."""

import csv
import json
from pathlib import Path
import numpy as np


def calibrate(path, baseline):
    readings = list(csv.DictReader(open(path)))
    table = {
        (q["material"], int(q["rSP"]), int(q["rFR"])): float(q["loadcell_N"])
        for q in readings
    }
    original = json.loads(Path(baseline).read_text())
    result = []
    for case in original:
        mat, speed, setting = case["material"], case["speed"], case["setting"]
        lo, hi = (0, 127) if setting < 128 else (128, 255)
        ratios = []
        similar = []
        family = []
        metals = {"steel220HV", "al6061"}
        for m, s, c in table:
            if (
                m == mat
                or c != setting
                or (m, s, lo) not in table
                or (m, s, hi) not in table
            ):
                continue
            lower, upper = table[m, s, lo], table[m, s, hi]
            span = upper - lower
            # Nearly coincident curves do not identify a register response above digitization noise.
            if span < 3:
                continue
            v = float(np.clip((table[m, s, c] - lower) / span, 0, 1))
            ratios.append(v)
            if s == speed:
                similar.append(v)
                if (m in metals) == (mat in metals):
                    family.append(v)
        pool = family or similar or ratios
        linear = (setting - lo) / (hi - lo)
        fraction = (
            (len(pool) * np.median(pool) + linear) / (len(pool) + 1) if pool else linear
        )
        value = table[mat, speed, lo] + fraction * (
            table[mat, speed, hi] - table[mat, speed, lo]
        )
        result.append(
            dict(
                case,
                predicted=float(value),
                error=float(value - case["measured"]),
                calibrationCurves=len(pool),
            )
        )
    return result


if __name__ == "__main__":
    import sys

    result = calibrate(*sys.argv[1:3])
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2))
    e = np.abs([r["error"] for r in result])
    print(len(e), e.mean(), e.max())
