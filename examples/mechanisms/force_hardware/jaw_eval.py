"""Predict finger-normal force from optical pad features. Model inputs exclude record IDs and reference forces."""

from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
import joblib


def data(split):
    a = np.loadtxt("jaw-" + split + ".csv", delimiter=",", skiprows=1, ndmin=2)
    x = a[:, 2:]
    active = x[:, 0]
    x = np.c_[x, np.sqrt(active) * x[:, 6], active * x[:, 6], np.sqrt(active) * x[:, 5]]
    assert np.isfinite(a).all() and len(np.unique(a[:, 0])) == len(a)
    return a[:, 0].astype(int), x, a[:, 1]


def report(y, p):
    return dict(
        n=len(y),
        mae=float(np.mean(abs(p - y))),
        normalized=float(sum(abs(p - y)) / sum(abs(y))),
        rmse=float(np.mean((p - y) ** 2) ** 0.5),
        bias=float(np.mean(p - y)),
    )


def fit():
    _, x, y = data("train")
    _, v, t = data("dev")
    results = []
    for name, m in [
        ("ridge", make_pipeline(StandardScaler(), Ridge(10))),
        (
            "quadratic",
            make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(200)),
        ),
        (
            "extra",
            ExtraTreesRegressor(
                n_estimators=96,
                min_samples_leaf=5,
                max_features=0.8,
                n_jobs=3,
                random_state=33,
            ),
        ),
        (
            "gradient",
            HistGradientBoostingRegressor(
                max_iter=220, max_leaf_nodes=20, random_state=33
            ),
        ),
    ]:
        m.fit(x, y)
        s = report(t, np.maximum(0, m.predict(v)))
        print(name, s, flush=True)
        results.append((s["mae"], name, m))
    _, name, m = min(results, key=lambda q: q[0])
    joblib.dump(m, "jaw-calibration.joblib", compress=3)
    Path("jaw-selection.json").write_text(
        json.dumps(dict(selected=name, devMAE={q[1]: q[0] for q in results}))
    )


if __name__ == "__main__":
    fit()
