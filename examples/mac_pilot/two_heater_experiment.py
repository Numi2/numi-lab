"""Prepare Numi network models from APMonitor's 601-sample two-heater recording.

Usage: uv run --with scipy --with numpy two_heater_experiment.py DIRECTORY
Place the original tclab_data2.txt in DIRECTORY as recorded.csv. Only the
first 400 readings enter the fit. Use --configure-study for native predictions.
"""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares
from scipy.signal import lfilter


def fit(time, command, observations, coupled):
    ambient = observations[0].mean()
    initial = np.repeat(observations[0] - ambient, 2)

    def residual(log_values):
        c1, c2, r1, r2, lag1, lag2, *cross = np.exp(log_values)
        capacity = np.array([c1, 0.4, c2, 0.4])
        root = np.sqrt(capacity)
        conductance = np.diag([1 / r1, 0, 1 / r2, 0])
        edges = [(0, 1, lag1), (2, 3, lag2)]
        if coupled:
            edges.append((0, 2, cross[0]))
        for i, j, resistance in edges:
            conductance[i, i] += 1 / resistance
            conductance[j, j] += 1 / resistance
            conductance[i, j] -= 1 / resistance
            conductance[j, i] -= 1 / resistance
        eigen, basis = eigh(conductance / np.outer(root, root))
        # Four backward Euler substeps per second, identical to the native grid.
        decay = (1 + 0.25 * eigen) ** -4
        gain = -np.expm1(-4 * np.log1p(0.25 * eigen)) / eigen
        loads = np.zeros((len(time), 4))
        loads[:, [0, 2]] = command * [0.01, 0.0075]
        drive = (loads / root) @ basis
        x0 = (initial * root) @ basis
        modes = np.zeros_like(loads)
        modes[0] = x0
        for k in range(4):
            modes[1:, k], _ = lfilter(
                [gain[k]], [1, -decay[k]], drive[:-1, k], zi=[decay[k] * x0[k]]
            )
        return ((modes @ basis.T / root + ambient)[:, [1, 3]] - observations).ravel()

    start = [6, 6, 55, 55, 20, 20] + ([120] if coupled else [])
    lower = [0.2, 0.2, 2, 2, 0.2, 0.2] + ([2] if coupled else [])
    upper = [80, 80, 600, 600, 600, 600] + ([5000] if coupled else [])
    result = least_squares(residual, np.log(start), bounds=np.log([lower, upper]))
    if not result.success:
        raise ValueError(result.message)
    return np.exp(result.x)


def main(directory):
    recording = directory / "recorded.csv"
    assert (
        hashlib.sha256(recording.read_bytes()).hexdigest()
        == "afdf6c9cbc8ac5aa25695ab1003dc5ab3a048df4d1b5f2abea44f349ccea37bc"
    )
    with recording.open() as stream:
        data = np.array(
            [
                [float(row[k]) for k in ("Time", "Q1", "Q2", "T1", "T2")]
                for row in csv.DictReader(stream)
            ]
        )
    assert data.shape == (601, 5) and np.array_equal(data[:, 0], np.arange(601))
    train = data[data[:, 0] < 400]
    for coupled in [False, True]:
        c1, c2, r1, r2, lag1, lag2, *cross = fit(
            train[:, 0], train[:, 1:3], train[:, 3:], coupled
        )
        nodes = [dict(id="air", name="Ambient", initial=train[0, 3:].mean(), source=0)]
        edges = []
        for i, c, loss, lag in [(1, c1, r1, lag1), (2, c2, r2, lag2)]:
            core, sensor = f"core{i}", f"sensor{i}"
            for key, name, capacity in [
                (core, f"Heater {i}", c),
                (sensor, f"Temperature {i}", 0.4),
            ]:
                nodes.append(
                    dict(
                        id=key,
                        name=name,
                        initial=train[0, 2 + i],
                        capacity=capacity,
                        source=0,
                    )
                )
            edges.extend(
                [
                    {"from": core, "to": "air", "resistance": loss},
                    {"from": core, "to": sensor, "resistance": lag},
                ]
            )
        if coupled:
            edges.append({"from": "core1", "to": "core2", "resistance": cross[0]})
        model = dict(
            version=1,
            domain="thermal",
            duration=600,
            steps=2400,
            nodes=nodes,
            links=edges,
        )
        name = "coupled" if coupled else "independent"
        (directory / (name + ".numinet")).write_text(json.dumps(model, indent=2))
    recipe = dict(
        parameter=dict(kind="inputGain", target="core2"),
        alternatives=[0.00375, 0.001875],
        primary="sensor1",
        outputs=["sensor1", "sensor2"],
        inputs=[
            dict(
                target=f"core{i}",
                csv="recorded.csv",
                time="Time",
                signal=f"Q{i}",
                mode="hold",
                gain=g,
            )
            for i, g in [(1, 0.01), (2, 0.0075)]
        ],
        observations=[
            dict(
                target=f"sensor{i}",
                csv="recorded.csv",
                time="Time",
                signal=f"T{i}",
                fromTime=400,
            )
            for i in [1, 2]
        ],
    )
    (directory / "heater-recipe.json").write_text(json.dumps(recipe, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
