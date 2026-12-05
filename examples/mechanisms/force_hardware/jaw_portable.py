"""Portable inference on optical contact features, with no force or sample ID inputs."""

import json
import sys
from pathlib import Path
import numpy as np


def load_features(split):
    a = np.loadtxt("jaw-" + split + ".csv", delimiter=",", skiprows=1, ndmin=2)
    ids = a[:, 0].astype(int)
    x = a[:, 2:]
    active = x[:, 0]
    x = np.c_[x, np.sqrt(active) * x[:, 6], active * x[:, 6], np.sqrt(active) * x[:, 5]]
    s = np.load("jaw-spatial-" + split + ".npz")
    idx = np.searchsorted(s["ids"], ids)
    assert np.array_equal(s["ids"][idx], ids)
    return ids, np.c_[x, s["features"][idx]], a[:, 1]


def predict(x, model):
    with np.load(model) as m:
        z = ((x - m["mean"]) / m["scale"] - m["center"]) @ m["projection"].T
        v = m["landmarks"]
        d = np.maximum(
            0, (z * z).sum(axis=1)[:, None] + (v * v).sum(axis=1)[None, :] - 2 * z @ v.T
        )
        return np.maximum(
            0, np.exp(-float(m["gamma"]) * d) @ m["weights"] + float(m["bias"])
        )


def stats(y, p):
    return dict(
        n=int(len(y)),
        maeN=float(np.mean(abs(p - y))),
        normalizedMAE=float(np.sum(abs(p - y)) / np.sum(abs(y))),
        meanRelative=float(np.mean(abs((p - y) / y))) if np.all(y > 0) else None,
        rmseN=float(np.mean((p - y) ** 2) ** 0.5),
        maxErrorN=float(np.max(np.abs(p - y))),
    )


def export():
    import joblib

    ids, x, y = load_features("dev")
    model = joblib.load("jaw-calibration.joblib")
    s, p, n, r = model.steps
    s, p, n, r = [a[1] for a in (s, p, n, r)]
    np.savez_compressed(
        "jaw-contact.npz",
        mean=s.mean_,
        scale=s.scale_,
        center=p.mean_,
        projection=p.components_,
        landmarks=n.components_,
        gamma=n.gamma,
        weights=n.normalization_.T @ r.coef_,
        bias=r.intercept_,
    )
    assert (
        np.max(abs(predict(x, "jaw-contact.npz") - np.maximum(0, model.predict(x))))
        < 1e-8
    )


def test(split):
    ids, x, y = load_features(split)
    pred = predict(x, "jaw-contact.npz")
    result = {
        "all": stats(y, pred),
        "bands": {},
        "minN": float(y.min()),
        "maxN": float(y.max()),
        "zeroReferenceCount": int((abs(y) < 0.05).sum()),
    }
    for a, b in [(0, 1), (1, 3), (3, 6), (6, 9), (9, 12), (12, 16), (16, 50)]:
        band = (y >= a) & (y < b)
        if band.any():
            result["bands"][f"{a}-{b}"] = stats(y[band], pred[band])
    worst = int(np.argmax(abs(pred - y)))
    result["worst"] = {
        "sample": int(ids[worst]),
        "predictedN": float(pred[worst]),
        "measuredN": float(y[worst]),
    }
    order = np.argsort(ids)
    gaps = np.flatnonzero(np.diff(ids[order]) > 1000)
    result["acquisitionIdRanges"] = [
        [int(ids[o].min()), int(ids[o].max()), len(o)]
        for o in np.split(order, gaps + 1)
    ]
    result["perRange"] = {
        f"{ids[o].min()}-{ids[o].max()}": stats(y[o], pred[o])
        for o in np.split(order, gaps + 1)
        if len(o) > 100
    }
    np.savetxt(
        "jaw-" + split + "-predictions.csv",
        np.c_[ids, y, pred],
        fmt=["%d", "%.10g", "%.10g"],
        delimiter=",",
        header="sample,papillarray_N,predicted_N",
        comments="",
    )
    Path("jaw-" + split + "-result.json").write_text(json.dumps(result, indent=2))
    print(
        result["all"],
        result["minN"],
        result["maxN"],
        len(result["acquisitionIdRanges"]),
    )


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export()
    else:
        test(sys.argv[1])
