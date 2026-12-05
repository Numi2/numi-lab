"""Fail qualification when a frozen physical or numerical limit regresses."""

import argparse
from pathlib import Path
import json


def check(impact, tool, jaw, static):
    def read(path):
        return json.loads(path.read_text())

    surfaces = read(impact)
    assert len(surfaces) == 8 and len({s["case"] for s in surfaces}) == 8
    for s in surfaces:
        peak, rate, nominal = map(abs, s["errorPct"])
        assert peak < 1 and max(rate, nominal) < 5, (s["case"], s["errorPct"])
        assert s["oracleMaxN"] < 1e-5
    traces = read(tool)
    assert len(traces) == len({(r["reach"], r["force"]) for r in traces}) == 90
    for r in traces:
        assert abs(r["plateauBiasN"]) <= 1, r["file"]
        assert r["contactRmsN"] <= max(1, 0.2 * r["force"]), r["file"]
        assert r["oracleMaxN"] < 1e-7
    optical = read(jaw)["all"]
    assert (
        optical["n"] == 1458
        and optical["maeN"] <= 1
        and optical["normalizedMAE"] <= 0.15
    )
    register = read(static)
    assert (
        register["settings"] == 64
        and register["maeN"] < 1.0
        and register["maxErrorN"] < 4.1
        and register["maxOracleN"] < 1e-6
    )
    print(
        "Passed 8 calibrated impact conditions, 90 tool conditions, 1458 optical force samples and 64 static register settings"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("impact", "tool", "jaw", "static"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    check(a.impact, a.tool, a.jaw, a.static)
