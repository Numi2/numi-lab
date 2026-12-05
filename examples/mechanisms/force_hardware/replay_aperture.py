"""Replay a single-clock jaw-aperture and independent normal-force recording."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_samples(path):
    with path.open() as source:
        reader = csv.DictReader(source)
        fields = ("time_s", "aperture_mm", "normal_force_N")
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(
                "Expected time_s, aperture_mm and normal_force_N in the CSV"
            )
        rows = np.array([[float(row[key]) for key in fields] for row in reader])
    if len(rows) < 3 or not np.isfinite(rows).all():
        raise ValueError("At least three finite samples are required")
    t, width, force = rows.T
    t = t - t[0]
    # Preserve physical time and refuse to interpolate across missing acquisitions.
    if np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > 0.0200001:
        raise ValueError(
            "Supply one uninterrupted segment with at most 20 ms between samples"
        )
    if np.any(width < 0):
        raise ValueError("Jaw aperture must be nonnegative")
    return t, width, force


def read_recording(path, material, score_start):
    t, width, force = read_samples(path)
    if t[-1] > 100.01:
        raise ValueError("Supply at most 100 seconds")
    grid = np.arange(int(np.floor(t[-1] * 100 + 1e-8)) + 1) * 0.01
    if len(grid) > 10001 or score_start < 0 or grid[-1] <= score_start:
        raise ValueError(
            "Supply at most 100 seconds with samples after the scoring boundary"
        )
    return {
        "id": path.stem,
        "mat": material,
        "t": grid,
        "w": np.interp(grid, t, width),
        "f": np.interp(grid, t, force),
        "speed": None,
        "scoreStart": score_start,
        "clockOffset": 0.0,
        "clockCorr": None,
        "assumedEncoderClock": False,
    }


def replay(log, profile, material, cli, out, commission=False):
    from foam_native import simulate

    models = json.loads(profile.read_text())
    if material not in models:
        raise ValueError(f"Material absent from calibration: {material}")
    q = read_recording(log, material, 18.0 if commission else 0.0)
    result = simulate(cli, models[material], q, out, commission)
    result["sourceSHA256"] = hashlib.sha256(log.read_bytes()).hexdigest()
    (out / q["id"] / "result.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("log", "profile", "material", "cli", "out"):
        parser.add_argument(name, type=str if name == "material" else Path)
    parser.add_argument("--commission", action="store_true")
    replay(**vars(parser.parse_args()))
