"""Causal foam compliance driven by the encoder. Independent test force is used for scoring."""

import argparse
import json
from pathlib import Path

import foam_recordings
import numpy as np
from scipy.optimize import nnls
from scipy.signal import lfilter


def features(w, family):
    # Static spring and relaxation branches for a standard linear solid in compression.
    knots = np.arange(84.0, 66.0, -1.0)
    comp = np.maximum(0, knots[None, :] - w[:, None])
    parts = [comp]
    names = [("elastic", float(k), 0.0) for k in knots]
    if family in ("relax", "combined"):
        for tau in (0.05, 0.25, 1.0, 4.0):
            a = np.exp(-0.01 / tau)
            smooth = lfilter([1 - a], [1, -a], comp, axis=0, zi=(a * comp[:1]))[0]
            parts.append(comp - smooth)
            names += [("relax", float(k), tau) for k in knots]
    if family in ("play", "combined"):
        # A spring-slider element. z follows compression within a finite slip distance.
        for slip in (0.5, 2.0, 5.0):
            z = comp[0].copy()
            el = []
            for x in comp:
                z = np.clip(z, x - slip, x + slip)
                el.append(x - z)
            parts.append(np.array(el))
            names += [("play", float(k), slip) for k in knots]
    return np.concatenate(parts, axis=1), names


def fit(xs, ys):
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    usable = np.max(abs(X), axis=0) > 1e-8
    # Ridge in physical units for weakly identified adjacent knots.
    A = X[:, usable]
    reg = 1.0
    beta = nnls(
        np.vstack((A, np.eye(A.shape[1]) * reg)),
        np.r_[y, np.zeros(A.shape[1])],
        maxiter=4000,
    )[0]
    p = np.zeros(X.shape[1])
    p[usable] = beta
    return p


def extremes(x, y):
    # Treat visits to the upper half of the force range separated by
    # more than 1.5 seconds on the decimated grid as distinct squeezes.
    loaded = y > 0.50 * np.max(y)
    inds = np.flatnonzero(loaded)
    groups = np.split(inds, np.flatnonzero(np.diff(inds) > 50) + 1)
    refs = []
    targets = []
    for group in groups:
        if len(group) < 10:
            continue
        # Mean feature in the highest-compression portion avoids fitting the
        # clock lag of the exact force maximum into the material response.
        level = x[group, 0]
        near = group[level >= np.percentile(level, 95)]
        refs.append(np.mean(x[near], axis=0))
        targets.append(np.max(y[group]))
    return np.asarray(refs), np.array(targets)


def coeff(xs, ys, ex, weight):
    A = []
    b = []
    for x, y, (hi, pk) in zip(xs, ys, ex):
        A.append(x)
        b.append(y)
        if weight and len(pk):
            scale = np.sqrt(weight * len(y) / len(pk))
            A.append(hi * scale)
            b.append(pk * scale)
    return fit(A, b)


def learn(rows, out):
    models = {}
    for mat in sorted({q["mat"] for q in rows}):
        rs = [q for q in rows if q["mat"] == mat]
        scores = {}
        for family in ("elastic", "play", "relax", "combined"):
            vals = [features(r["w"], family) for r in rs]
            xs = [a[0][r["t"] >= 34][::3] for r, a in zip(rs, vals)]
            ys = [r["f"][r["t"] >= 34][::3] for r in rs]
            ex = [extremes(x, y) for x, y in zip(xs, ys)]

            def sub(seq, i):
                return seq[:i] + seq[i + 1 :]

            for weight in (0.0, 0.125, 0.5, 2.0):
                losses = []
                for i in range(len(rs)):
                    beta = coeff(sub(xs, i), sub(ys, i), sub(ex, i), weight)
                    y = ys[i]
                    p = np.maximum(0, xs[i] @ beta)
                    rms = np.mean((p - y) ** 2) ** 0.5 / max(2, 0.15 * np.ptp(y))
                    peak = abs(p.max() - y.max()) / max(3, 0.15 * y.max())
                    losses.append(max(rms, peak))
                score = float(np.mean(losses))
                scores[(family, weight)] = score
                if score == min(scores.values()):
                    beta = coeff(xs, ys, ex, weight)
                    models[mat] = {
                        "family": family,
                        "peakWeight": weight,
                        "terms": [
                            (n, float(k)) for n, k in zip(vals[0][1], beta) if k > 1e-7
                        ],
                    }
        models[mat]["validationLoss"] = {f"{f}/{w}": v for (f, w), v in scores.items()}
        print(
            mat,
            models[mat]["family"],
            models[mat]["peakWeight"],
            min(scores.values()),
            flush=True,
        )
    out.write_text(json.dumps(models, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    learn(foam_recordings.load(args.source, "train"), args.out)
