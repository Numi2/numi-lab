"""Validate a first-loading force law on a separate synchronized CTU compression stroke."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import openpyxl
from aurova_closure import rise
from jaw_fixture import effort_fixture, oracle, replay

FIXTURE = effort_fixture("CTU RP1725 dual-crosshead compression")
WORKBOOK_SHA = "cb03c582b2689f3a5b78ad271eb08c1c80328e73bb7db806c97a84820855cc22"
SHEET = "RP1725_L41_v{}"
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


def first_stroke(book, speed):
    records = iter(book[SHEET.format(speed)].values)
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
    back = np.flatnonzero((furthest >= 29.0) & (furthest - x > 0.2))
    if not len(back):
        raise ValueError("Missing first compression or reversal")
    end = 1 + np.argmax(x[: back[0] + 1])
    if end <= 10 or np.ptp(x[:10]) > 0.10:
        raise ValueError("Missing initial preload")
    y = data[:end, 1:3] - np.median(data[:10, 1:3], axis=0)
    return t[:end] - t[0], x[:end], y


def fit(book):
    # Preserve force as a single-valued function on the first loading branch.
    knots = np.arange(0.0, 30.01, 0.5)
    curves = []
    for speed in [10, 50]:
        _t, x, y = first_stroke(book, speed)
        new_high = np.r_[True, x[1:] > np.maximum.accumulate(x)[:-1]]
        curve = np.interp(knots, x[new_high], y.mean(axis=1)[new_high])
        curve[0] = 0.0
        curves.append(np.maximum.accumulate(np.maximum(curve, 0.0)).tolist())
    return {
        "calibrationSheets": [SHEET.format(i) for i in (10, 50)],
        "knotsMM": knots.tolist(),
        "forceN": curves,
    }


def assess(book, model, cli, out):
    if model["calibrationSheets"] != [SHEET.format(i) for i in (10, 50)]:
        raise ValueError("Expected the two bracketing calibration acquisitions")
    t, x, y = first_stroke(book, 30)
    grid = np.arange(int(np.floor(t[-1] / 0.01 + 1e-7)) + 1) * 0.01
    travel = np.interp(grid, t, x)
    low, high = np.array(model["forceN"])
    alpha = np.log(30 / 10) / np.log(50 / 10)
    effort = np.interp(travel, model["knotsMM"], low + (high - low) * alpha)
    ref = np.column_stack([np.interp(grid, t, channel) for channel in y.T])
    measured = ref.mean(axis=1)
    native, trace = replay(cli, out, FIXTURE, effort, actuator="squeeze", unit="N")
    annotated, _ = replay(
        cli,
        out / "Measured contact",
        FIXTURE,
        effort,
        measured,
        actuator="squeeze",
        unit="N",
    )
    if not np.array_equal(native, annotated):
        raise ValueError("Reference altered predicted force")
    independent = oracle(FIXTURE, effort)
    disagreement = float(max(abs(native - independent)))
    if disagreement >= 1e-5:
        raise ValueError("Native solver and oracle disagree")

    def describe(s):
        return dict(peakN=float(max(s)), **rise(grid, s))

    pred, obs = describe(native), describe(measured)
    result = {
        "sheet": SHEET.format(30),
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "test"])
    p.add_argument("workbook", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--cli", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if hashlib.sha256(a.workbook.read_bytes()).hexdigest() != WORKBOOK_SHA:
        p.error("Unexpected workbook revision")
    book = openpyxl.load_workbook(a.workbook, read_only=True, data_only=True)
    try:
        if a.mode == "fit":
            a.model.write_text(json.dumps(fit(book), indent=2, allow_nan=False))
        else:
            if not a.cli or not a.out:
                p.error("test needs --cli and --out")
            assess(book, json.loads(a.model.read_text()), a.cli, a.out)
    finally:
        book.close()
