"""PoseIt Weiss WSG-50 contact timing on the source's one-second clock."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_bins(path, names):
    with path.open() as src:
        rows = csv.DictReader(src)
        bins = {}
        for row in rows:
            bins.setdefault(int(row["time"]), []).append([float(row[k]) for k in names])
    return {t: np.array(v) for t, v in bins.items()}


def trial(root, entry):
    p = root / entry["path"]
    pos = read_bins(p / "gripper.csv", ["Left", "Right"])
    pad = read_bins(
        p / "weiss.csv", [f"{side}{i}" for side in ("l", "r") for i in range(84)]
    )
    with (p / "stages.csv").open() as f:
        stage = {name: int(t) for name, t in csv.reader(f)}
    lo = stage["grasping"]
    ts = sorted(t for t in pos.keys() & pad.keys() if lo <= t <= stage["fin"])
    if not ts:
        raise ValueError(f"Missing source seconds in {p}")
    first = ts[0]
    width = lambda x: -1000 * x.sum(axis=1)
    if width(pos[first])[0] < 100:
        raise ValueError(f"First jaw reading is not open in {p}")
    # Only the first tactile frame is used for tare. A one-second bin may span jaw motion.
    tare = pad[first][0]
    seconds = []
    for t in ts:
        n = pad[t].shape[0]
        change = np.maximum(0, pad[t] - tare).reshape(n, 2, 84).sum(axis=2)
        seconds.append([t - lo, np.median(width(pos[t])), *np.median(change, axis=0)])
    sha = {
        k: hashlib.sha256((p / k).read_bytes()).hexdigest()
        for k in ("gripper.csv", "weiss.csv", "stages.csv")
    }
    if sha != entry["sha256"]:
        raise ValueError(f"Unexpected PoseIt source for {p}")
    return np.array(seconds), sha


def confusion(actual, pred):
    return np.array(
        [
            np.count_nonzero(actual & pred),
            np.count_nonzero(~actual & pred),
            np.count_nonzero(~actual & ~pred),
            np.count_nonzero(actual & ~pred),
        ]
    )


def stats(v):
    tp, fp, tn, fn = map(int, v)
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": sens,
        "specificity": spec,
        "balancedAccuracy": (sens + spec) / 2
        if sens is not None and spec is not None
        else None,
    }


def fit(group, limit):
    x = np.concatenate(group)
    cuts = np.unique(x[:, 1])
    cuts = np.r_[cuts[0] - 0.1, (cuts[1:] + cuts[:-1]) / 2, cuts[-1] + 0.1]
    scores = [
        stats(
            confusion(
                x[:, 2:] > limit,
                np.broadcast_to((x[:, 1] < w)[:, None], x[:, 2:].shape),
            )
        )["balancedAccuracy"]
        for w in cuts
    ]
    if None in scores:
        raise ValueError("A training group needs open and loaded observations")
    return float(np.median(cuts[np.isclose(scores, max(scores))]))


def run(root, split, out):
    entries = json.loads(split.read_text())
    data = {e["path"]: trial(root, e) for e in entries}
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for mat in sorted({e["material"] for e in entries}):
        group = [e for e in entries if e["material"] == mat]
        train = [data[e["path"]][0] for e in group if e["split"] == "train"]
        for limit in (30, 100, 200):
            w = fit(train, limit)
            counts = np.zeros((2, 4), dtype=int)
            items = []
            for e in group:
                if e["split"] != "test":
                    continue
                rows, sha = data[e["path"]]
                prediction = rows[:, 1] < w
                actual = rows[:, 2:] > limit
                counts += np.array(
                    [confusion(actual[:, i], prediction) for i in (0, 1)]
                )
                timing = []
                last_contact = []
                for i in (0, 1):
                    ref = np.flatnonzero(actual[:, i])
                    est = np.flatnonzero(prediction)
                    timing.append(
                        int(rows[est[0], 0] - rows[ref[0], 0])
                        if len(ref) and len(est)
                        else None
                    )
                    last_contact.append(
                        int(rows[est[-1], 0] - rows[ref[-1], 0])
                        if len(ref) and len(est)
                        else None
                    )
                items.append(
                    {
                        "path": e["path"],
                        "sourceSHA256": sha,
                        "seconds": len(rows),
                        "missingInteriorSeconds": int(
                            rows[-1, 0] - rows[0, 0] + 1 - len(rows)
                        ),
                        "onsetErrorSeconds": timing,
                        "lastContactErrorSeconds": last_contact,
                        "activePadSeconds": [int(v) for v in actual.sum(axis=0)],
                        "predictedContactSeconds": int(prediction.sum()),
                    }
                )
                if limit == 100:
                    np.savetxt(
                        out / (Path(e["path"]).name + ".csv"),
                        np.c_[rows, actual, prediction],
                        fmt="%.10g",
                        delimiter=",",
                        comments="",
                        header="time_s,aperture_mm,left_counts,right_counts,left_contact,right_contact,predicted_contact",
                    )
            reports.append(
                {
                    "material": mat,
                    "countThreshold": limit,
                    "widthMM": w,
                    "train": len(train),
                    "test": len(items),
                    "left": stats(counts[0]),
                    "right": stats(counts[1]),
                    "trials": items,
                }
            )
    (out / "pose-results.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    import sys

    run(*map(Path, sys.argv[1:]))
