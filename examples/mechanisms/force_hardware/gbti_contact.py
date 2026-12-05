"""Replay the UR5e/2F-85 GBTI encoder and score its independent finger readout."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from jaw_fixture import oracle, replay
from scipy.optimize import isotonic_regression

SOURCE_SHA256 = "8b2c29c200fd6f3fa215fe4bccb31e959b9a0c31d54b149bce16ba098fd0e610"
PERIOD_NS = 10_000_000
DT = PERIOD_NS * 1e-9
NOMINAL_STROKE_M = 0.085


@dataclass
class Recording:
    name: str
    object_name: str
    closure_percent: np.ndarray
    finger: np.ndarray  # tared readout in the source's undocumented units
    threshold: float
    tare: float
    commonest_raw: float
    commonest_fraction: float
    max_gap_ms: float


def clock_ns(timestamps):
    stamp = timestamps[:].astype(np.int64)
    if stamp.ndim != 2 or stamp.shape[1] != 2 or len(stamp) < 2:
        raise ValueError(f"Invalid timestamps in {timestamps.name}")
    times = stamp[:, 0] * 1_000_000_000 + stamp[:, 1]
    if (np.diff(times) <= 0).any():
        raise ValueError(f"Nonmonotonic clock in {timestamps.name}")
    return times


def read_trial(group, name, object_name):
    jaw_time = clock_ns(group["gripper_time"])
    finger_time = clock_ns(group["force_time"])
    raw = group["forces"][:, 0]
    jaw = group["gripper_vals"][:, 0]
    if len(jaw) != len(jaw_time) or len(raw) != len(finger_time):
        raise ValueError(f"Sample and clock lengths differ in {name}")
    if not np.isfinite(raw).all() or not np.all((jaw >= 0) & (jaw <= 100)):
        raise ValueError(f"Invalid sensor sample in {name}")
    start, end = max(jaw_time[0], finger_time[0]), min(jaw_time[-1], finger_time[-1])
    times = np.arange(start, end + 1, PERIOD_NS, dtype=np.int64)
    gap = max(np.diff(jaw_time).max(), np.diff(finger_time).max())
    if not 25 < len(times) <= 10001 or gap > 3 * PERIOD_NS:
        raise ValueError(f"Unsupported duration or missing samples in {name}")
    # The encoder never uses a future sample. Only the scoring target is interpolated.
    closure = jaw[np.searchsorted(jaw_time, times, side="right") - 1]
    if np.any(closure[:25] > 5):
        raise ValueError(f"Expected an initially open gripper in {name}")
    values = np.interp((times - start) * 1e-9, (finger_time - start) * 1e-9, raw)
    tare = np.median(values[:25])
    finger = values - tare
    threshold = max(20.0, 6 * 1.4826 * np.median(abs(finger[:25])))
    levels, counts = np.unique(raw, return_counts=True)
    mode = counts.argmax()
    return Recording(
        name,
        object_name,
        closure,
        finger,
        threshold,
        tare,
        levels[mode],
        counts[mode] / len(raw),
        gap * 1e-6,
    )


def read_trials(source, users):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError(
                "Unexpected GBTI raw archive. Use the pinned source in HARDWARE.md."
            )
    recordings = []
    with h5py.File(source) as data:
        for obj in ("Cube", "Mug", "Plate"):
            for user in users:
                for position in range(1, 6):
                    key = f"{obj}/{user}/Position{position}"
                    recordings.append(
                        read_trial(
                            data[key]["gripper_info"], key.replace("/", "-"), obj
                        )
                    )
    return recordings


def persistent(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    result = np.zeros(len(mask), dtype=bool)
    for start, end in zip(
        np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
    ):
        if end - start >= 3:
            result[start:end] = True
    return result


def confusion(actual, predicted):
    return [
        int(np.sum(mask))
        for mask in (
            actual & predicted,
            ~actual & predicted,
            ~actual & ~predicted,
            actual & ~predicted,
        )
    ]


def select_threshold(trials):
    candidates = np.arange(0.5, 100.0, 1.0)
    losses = []
    for trial in trials:
        actual = persistent(trial.finger >= trial.threshold)
        predicted = trial.closure_percent[:, None] >= candidates
        errors = []
        if actual.any():
            errors.append((~predicted[actual]).mean(axis=0))
        if (~actual).any():
            errors.append(predicted[~actual].mean(axis=0))
        losses.append(np.mean(errors, axis=0))
    scores = np.mean(losses, axis=0)
    best = np.flatnonzero(np.isclose(scores, scores.min()))
    return float(candidates[best[len(best) // 2]])


def scene(threshold):
    # Effective travel normal to the object. Stiffness and stroke are nominal.
    initial = 0.01 + NOMINAL_STROKE_M * threshold / 100
    return f"""<mujoco model="UR5e 2F-85 contact timing - nominal compliance">
    <option gravity="0 0 0" timestep=".01"/>
    <default><geom condim="1" solref=".02 1" solimp=".98 .98 .001"/></default>
    <worldbody><geom name="plate" type="plane" size=".10 .10 .01"/>
    <body name="jaw" pos="0 0 {initial:.12g}"><joint name="slide" type="slide" axis="0 0 -1" damping="16"/>
    <geom name="pad" type="sphere" size=".01" mass=".1"/></body></worldbody>
    <actuator><position name="closure" joint="slide" kp="2400"/></actuator></mujoco>"""


def fit(trials):
    profile = {}
    for obj in sorted({t.object_name for t in trials}):
        recordings = [t for t in trials if t.object_name == obj]
        threshold = select_threshold(recordings)
        xml = scene(threshold)
        loads = np.concatenate(
            [
                oracle(xml, t.closure_percent * NOMINAL_STROKE_M / 100)
                for t in recordings
            ]
        )
        measured = np.concatenate([t.finger for t in recordings])
        bins = np.rint(loads / 0.25).astype(int)
        occupied, counts = np.unique(bins[bins > 0], return_counts=True)
        if not len(occupied):
            raise ValueError(f"No loaded training samples for {obj}")
        means = [np.mean(measured[bins == i]) for i in occupied]
        response = isotonic_regression(means, weights=counts).x
        profile[obj] = {
            "threshold": threshold,
            "nominalReaction": [0.0, *(occupied * 0.25).tolist()],
            "response": [0.0, *np.maximum(0.0, response).round(8).tolist()],
        }
    return profile


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def evaluate(trial, model, train_mean, out, cli):
    xml = scene(model["threshold"])
    control = trial.closure_percent * NOMINAL_STROKE_M / 100
    reference = oracle(xml, control)
    folder = out / trial.name
    nominal, trace_hash = replay(cli, folder, xml, control)
    if nominal.shape != reference.shape:
        raise ValueError(f"Different trace lengths in {trial.name}")
    delta = float(np.max(abs(reference - nominal)))
    if not delta < 1e-6:
        raise ValueError(f"Native/oracle mismatch in {trial.name}: {delta}")
    estimate = np.interp(nominal, model["nominalReaction"], model["response"])
    loaded = persistent(trial.finger >= trial.threshold)
    predicted = persistent(estimate >= trial.threshold)
    hit, est = np.flatnonzero(loaded), np.flatnonzero(predicted)
    onset = release = None
    if len(hit) and len(est):
        onset = (int(est[0]) - int(hit[0])) * DT
        release = (int(est[-1]) - int(hit[-1])) * DT
    np.savetxt(
        folder / "aligned.csv",
        np.c_[
            np.arange(len(control)) * DT,
            trial.closure_percent,
            trial.finger,
            estimate,
            loaded,
            predicted,
        ],
        delimiter=",",
        comments="",
        fmt="%.10g",
        header="time_s,closure_percent,tared_finger_raw,predicted_finger_raw,measured_loaded,predicted_loaded",
    )
    return {
        "id": trial.name,
        "samples": len(control),
        "counts": confusion(loaded, predicted),
        "rawTare": trial.tare,
        "rawMode": trial.commonest_raw,
        "rawModeFraction": trial.commonest_fraction,
        "sensorThreshold": trial.threshold,
        "maxSourceGapMs": trial.max_gap_ms,
        "measuredPeakRaw": trial.finger.max(),
        "predictedPeakRaw": estimate.max(),
        "rmseRaw": rms(estimate - trial.finger),
        "zeroRmsRaw": rms(trial.finger),
        "trainingMeanRmsRaw": rms(trial.finger - train_mean),
        "onsetErrorS": onset,
        "lastLoadedErrorS": release,
        "oracleMaxNominalN": delta,
        "nativeTraceSHA256": trace_hash,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Unmodified Grasping_Demos.h5")
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--cli", type=Path, required=True, help="Numi Lab's metalrobo_task_rollout"
    )
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    training = read_trials(args.raw, ["User1", "User2"])
    models = fit(training)
    (args.out / "profile.json").write_text(json.dumps(models, indent=2))
    means = {
        obj: np.concatenate([t.finger for t in training if t.object_name == obj]).mean()
        for obj in models
    }
    recordings = read_trials(args.raw, ["User3" if args.split == "dev" else "User4"])
    results = [
        evaluate(t, models[t.object_name], means[t.object_name], args.out, args.cli)
        for t in recordings
    ]
    (args.out / "scores.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
