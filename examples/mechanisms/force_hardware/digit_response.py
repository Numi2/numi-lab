"""Calibrate the spatial and force-change response of the AUROVA DIGIT sensor."""

import numpy as np


def design(x, model):
    x = np.atleast_2d((x - model["mean"]) / model["spread"])
    centers = model["centers"]
    squared = (
        np.sum(x * x, axis=1)[:, None]
        + np.sum(centers * centers, axis=1)
        - 2 * (x @ centers.T)
    )
    radial = np.exp(-np.maximum(squared, 0) / model["width"])
    return np.column_stack((x, radial, np.ones(len(x))))


def calibrate(x, y, numbers, dev, truth, linear):
    # Each original training image is immediately followed by its display augmentation.
    # Neighbors must be consecutive acquisition IDs in the same imaging path.
    raw = np.arange(0, len(x), 2)
    order = raw[np.argsort(y[raw])]
    rng = np.random.default_rng(485)
    indices = np.concatenate(
        [rng.choice(group, 24, replace=False) for group in np.array_split(order, 12)]
    )
    mean = x.mean(axis=0)
    spread = np.maximum(x.std(axis=0), 1e-5)
    centers = (x[indices] - mean) / spread
    squared = np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    model = {
        "mean": mean,
        "spread": spread,
        "centers": centers,
        "width": 2 * 0.15 * np.median(squared[squared > 0]),
    }
    matrix = design(x, model)
    rows = {(n, i % 2): i for i, n in enumerate(numbers)}
    pairs = [(i, rows[n + 1, v]) for (n, v), i in rows.items() if (n + 1, v) in rows]
    prev, following = np.asarray(pairs).T
    difference = matrix[following] - matrix[prev]
    dy = y[following] - y[prev]
    # Frozen on development indenters. The second objective is a force difference in N.
    balance = 2 * y.var() / np.mean(dy * dy)
    gram = matrix.T @ matrix / len(x) + balance * (difference.T @ difference) / len(dy)
    gram.flat[:: gram.shape[0] + 1] += 0.00003
    gram[-1, -1] -= 0.00003
    rhs = matrix.T @ y / len(x) + balance * (difference.T @ dy) / len(dy)
    model["coef"] = np.linalg.solve(gram, rhs)
    change = design(dev, model) @ model["coef"] - linear
    for i, view in enumerate(("raw", "display")):
        dx = change[i::2]
        residual = (truth - linear)[i::2]
        centered = dx - dx.mean()
        weight = float(
            np.clip(
                centered @ (residual - residual.mean()) / (centered @ centered),
                0.0,
                1.0,
            )
        )
        model[view] = [weight, float((residual - weight * dx).mean())]
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in model.items()}


def prepare(model):
    result = {}
    for key, shape in (
        ("mean", (384,)),
        ("spread", (384,)),
        ("centers", (288, 384)),
        ("coef", (673,)),
        ("raw", (2,)),
        ("display", (2,)),
    ):
        a = np.asarray(model[key], dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid DIGIT response profile field {key}")
        result[key] = a
    result["width"] = float(model["width"])
    if (
        np.any(result["spread"] <= 0)
        or not np.isfinite(result["width"])
        or result["width"] <= 0
        or any(not 0 <= result[v][0] <= 1 for v in ("raw", "display"))
    ):
        raise ValueError("Invalid DIGIT response scale")
    return result


def predict(x, model, view="raw"):
    weights, bias, response = model
    linear = x @ weights + bias
    if response is None:
        return linear
    weight, offset = response[view]
    nonlinear = design(x, response) @ response["coef"]
    return linear + weight * (nonlinear.reshape(np.shape(linear)) - linear) + offset
