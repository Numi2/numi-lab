"""Check the impact transfer, foam compression and recording isolation regressions."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def verify(root):
    high = [
        row
        for row in read(root / "impact/impact-results.json")
        if row["case"].endswith("-high")
    ]
    if len(high) != 4 or any(
        max(abs(row["errorPct"][i]) for i in (0, 1)) >= 5.0 for row in high
    ):
        raise ValueError(
            "A held-out surface exceeds the 5% peak or published rise-rate limit"
        )
    for mode in ("fixed", "calibrated"):
        cases = read(root / mode / "foam-results.json")
        if len({r["id"] for r in cases}) != 6:
            raise ValueError("Expected six distinct compression recordings")
        for row in cases:
            if row["oracleMaxN"] > 1e-5 or not row["rmsPass"]:
                raise ValueError(f"Waveform regression for {row['id']}")
            if mode == "calibrated":
                if (
                    not row["peakPass"]
                    or not 0
                    <= row["calibration"]["endSecond"]
                    < row["firstScoredSecond"]
                ):
                    raise ValueError(
                        f"Commissioned peak or calibration interval failed for {row['id']}"
                    )
            elif row["calibration"] is not None:
                raise ValueError(
                    "Fixed material law unexpectedly used a calibration squeeze"
                )


def isolation():
    from sys import path

    path.insert(0, str(Path(__file__).resolve().parents[1]))
    from foam_native import first_cycle_gain

    from impact_transfer import LAYER_M, backing_transfer

    profiles = Path(__file__).resolve().parents[1] / "force_profiles"
    ref = read(profiles / "backed-transfer.json")
    low = {name: law["low"] for name, law in ref.items()}
    train = read(profiles / "measured-materials.json")
    for scale in (0.9, 1.0, 1.1):
        layers = {k: v * scale for k, v in LAYER_M.items()}
        for target in low:
            # Iterating over the other targets still needs this entry. A NaN
            # sentinel makes any leak into the target's own fold visible.
            altered = {**train, target: {"velocityExponents": [np.nan, np.nan]}}
            value = backing_transfer(
                dict(reversed(list(low.items()))), altered, layers
            )[target]
            if value != ref[target]:
                raise ValueError(
                    f"{target} transfer depends on its high drop or input order"
                )
    t = np.arange(4000) * 0.01
    compression = np.clip(10 - np.abs(t - 5) * 5, 0, 10)
    q = {"t": t, "w": 85 - compression, "f": 3 * compression}
    before = first_cycle_gain(q, compression)
    q["f"][t >= 18] = 123456
    if first_cycle_gain(q, compression) != before or not np.isclose(before[0], 3.0):
        raise ValueError("Calibration was affected by the scored tail")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    isolation()
    verify(parser.parse_args().out)
    print("Passed impact transfer, force waveform and calibration isolation checks.")
