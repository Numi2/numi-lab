"""Validate a first-loading force law on a separate synchronized CTU compression stroke."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import openpyxl
from aurova_closure import check_sampled_rate, rise
from jaw_fixture import effort_fixture, oracle, replay

WORKBOOK_SHA = "cb03c582b2689f3a5b78ad271eb08c1c80328e73bb7db806c97a84820855cc22"
SHEET = "RP1725_L41_v{}"
# Specimen label, sheet pattern and nominal maximum total compression (mm).
PANEL = {
    "RP1725": (SHEET, 30.0),
    "RP30048": ("RP30048_L39_v{}", 30.0),
    "RP50080": ("RP50080_L37_v{}", 30.0),
    "V4515": ("V4515_L40_v{}_1.6", 30.0),
    "NF2140": ("NF2140_L50_v{}", 38.0),
    "RL5045": ("RL5045_L38_v{}", 30.0),
    "K1": ("K1_L92_v{}_1.6", 80.0),
    "K2": ("K2_L56_v{}", 34.0),
}
HEADERS = (
    "Test time",
    "Standard force (M1)",
    "Standard force (M2)",
    "Nominal strain (M1)",
    "Nominal strain (M2)",
    "Crosshead absolute (M1)",
    "Crosshead absolute (M2)",
)
UNITS = ("s", "N", "N", "mm", "mm", "mm", "mm")


def first_stroke(book, speed, sheet=SHEET, travel_mm=30.0):
    records = iter(book[sheet.format(speed)].values)
    next(records)
    if tuple(next(records)[:7]) != HEADERS or tuple(next(records)[:7]) != UNITS:
        raise ValueError("Unexpected measurement channels or units")
    rows = []
    for r in records:
        if not r or all(v is None for v in r):
            continue
        if len(r) < 7 or any(not isinstance(x, (float, int)) for x in r[:7]):
            raise ValueError("Incomplete measurement")
        rows.append(r[:7])
    data = np.array(rows, dtype=float)
    t = data[:, 0]
    travel = data[:, 5:7] - data[0, 5:7]
    if (
        not np.isfinite(data).all()
        or np.any(np.diff(t) <= 0)
        or np.max(np.diff(t)) > 0.020001
    ):
        raise ValueError("Invalid clock or missing data")
    if np.max(np.abs(travel - (data[:, 3:5] - data[0, 3:5]))) > 0.03:
        raise ValueError("Crosshead displacement and nominal travel disagree")
    x = travel.sum(axis=1)
    furthest = np.maximum.accumulate(x)
    back = np.flatnonzero((furthest >= travel_mm - 1.0) & (furthest - x > 0.2))
    if not len(back):
        raise ValueError("Missing first compression or reversal")
    end = 1 + np.argmax(x[: back[0] + 1])
    if end <= 10 or np.ptp(x[:10]) > 0.10:
        raise ValueError("Missing initial preload")
    y = data[:end, 1:3] - np.median(data[:10, 1:3], axis=0)
    return t[:end] - t[0], x[:end], y


def fit(book, sheet=SHEET, travel_mm=30.0, speeds=(10, 50)):
    # Preserve force as a single-valued function on the first loading branch.
    knots = np.arange(0.0, travel_mm + 0.01, 0.5)
    curves = []
    for speed in speeds:
        _t, x, y = first_stroke(book, speed, sheet, travel_mm)
        new_high = np.r_[True, x[1:] > np.maximum.accumulate(x)[:-1]]
        curve = np.interp(knots, x[new_high], y.mean(axis=1)[new_high])
        curve[0] = 0.0
        curves.append(np.maximum.accumulate(np.maximum(curve, 0.0)).tolist())
    return {
        "calibrationSheets": [sheet.format(i) for i in speeds],
        "knotsMM": knots.tolist(),
        "forceN": curves,
    }


def assess(
    book, model, cli, out, sheet=SHEET, travel_mm=30.0, speeds=(10, 50), test_speed=30
):
    if model["calibrationSheets"] != [sheet.format(i) for i in speeds]:
        raise ValueError("Expected the two bracketing calibration acquisitions")
    t, x, y = first_stroke(book, test_speed, sheet, travel_mm)
    grid = np.arange(int(np.floor(t[-1] / 0.01 + 1e-7)) + 1) * 0.01
    travel = np.interp(grid, t, x)
    low, high = np.array(model["forceN"])
    alpha = np.log(test_speed / speeds[0]) / np.log(speeds[1] / speeds[0])
    effort = np.interp(travel, model["knotsMM"], low + (high - low) * alpha)
    ref = np.column_stack([np.interp(grid, t, channel) for channel in y.T])
    measured = ref.mean(axis=1)
    specimen = sheet.split("_", 1)[0]
    fixture = effort_fixture(f"CTU {specimen} dual-crosshead compression")
    native, trace = replay(cli, out, fixture, effort, actuator="squeeze", unit="N")
    annotated, _ = replay(
        cli,
        out / "Measured contact",
        fixture,
        effort,
        measured,
        actuator="squeeze",
        unit="N",
    )
    if not np.array_equal(native, annotated):
        raise ValueError("Reference altered predicted force")
    independent = oracle(fixture, effort)
    disagreement = float(max(abs(native - independent)))
    if disagreement >= 1e-5:
        raise ValueError("Native solver and oracle disagree")

    def describe(s):
        return dict(peakN=float(max(s)), **rise(grid, s))

    pred, obs = describe(native), describe(measured)
    result = {
        "sheet": sheet.format(test_speed),
        "workbookSHA256": WORKBOOK_SHA,
        "calibrationSheets": model["calibrationSheets"],
        "modelSHA256": hashlib.sha256(
            json.dumps(model, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "firstStrokeSamples": len(grid),
        "native": pred,
        "measured": obs,
        "cell1": describe(ref[:, 0]),
        "cell2": describe(ref[:, 1]),
        "peakErrorPct": 100 * abs(pred["peakN"] / obs["peakN"] - 1),
        "sampledRateCheckAt1Pct": check_sampled_rate(
            rise(t, y.mean(axis=1), sample_intervals=True), pred, 1.0
        ),
        "rateErrorPct": 100
        * abs(pred["meanLoadingRateNPerS"] / obs["meanLoadingRateNPerS"] - 1),
        "rmsN": float(np.mean((measured - native) ** 2) ** 0.5),
        "maxCellDisagreementN": float(abs(ref[:, 0] - ref[:, 1]).max()),
        "oracleMaxN": disagreement,
        "nativeTraceSHA256": trace,
    }
    np.savetxt(
        out / "comparison.csv",
        np.c_[grid, travel, effort, ref, native, independent],
        delimiter=",",
        comments="",
        header="time_s,compression_mm,inferred_effort_N,tared_M1_N,tared_M2_N,numi_N,mujoco_N",
        fmt="%.11g",
    )
    (out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "test", "panel-fit", "panel-test"])
    p.add_argument("workbook", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--cli", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if hashlib.sha256(a.workbook.read_bytes()).hexdigest() != WORKBOOK_SHA:
        p.error("Unexpected workbook revision")
    book = openpyxl.load_workbook(a.workbook, read_only=True, data_only=True)
    try:
        if a.mode == "panel-fit":
            models = {
                name: fit(book, sheet, travel, (30, 80))
                for name, (sheet, travel) in PANEL.items()
            }
            a.model.write_text(json.dumps(models, indent=2, allow_nan=False))
        elif a.mode == "panel-test":
            if not a.cli or not a.out:
                p.error("panel-test needs --cli and --out")
            models = json.loads(a.model.read_text())
            scores = {
                name: assess(
                    book, models[name], a.cli, a.out / name, sheet, travel, (30, 80), 50
                )
                for name, (sheet, travel) in PANEL.items()
            }
            (a.out / "scores.json").write_text(
                json.dumps(scores, indent=2, allow_nan=False)
            )
        elif a.mode == "fit":
            a.model.write_text(json.dumps(fit(book), indent=2, allow_nan=False))
        else:
            if not a.cli or not a.out:
                p.error("test needs --cli and --out")
            assess(book, json.loads(a.model.read_text()), a.cli, a.out)
    finally:
        book.close()
