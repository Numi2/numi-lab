"""Reproduce the frozen link-4 COM fit using only the 25 calibration recordings."""

import argparse
from pathlib import Path
import json
import mujoco
import numpy as np
from scipy.optimize import lsq_linear
import panda_torque as bench


def predict(model, state):
    d = mujoco.MjData(model)
    force = np.empty(model.nv)
    out = []
    for row in state:
        d.qpos[:], d.qvel[:], d.qacc[:] = np.split(row, 3)
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        mujoco.mj_comVel(model, d)
        mujoco.mj_rne(model, d, 1, force)
        out.append(force[:7].copy())
    return np.asarray(out)


def identify(project, data):
    manifest = Path(bench.__file__).with_name("panda_torque_inputs.sha256")
    pins = {
        name: sha
        for sha, name in (line.split() for line in manifest.read_text().splitlines())
    }
    designs = []
    residuals = []
    holds = []
    weights = []
    groups = []
    for grams in bench.MASSES:
        files = sorted((data / "train").glob(f"{grams}_*.csv"))
        if len(files) != 6:
            raise ValueError("Expected six training recordings per mass.")
        for path in files[:-1]:
            if bench.digest(path) != pins[str(path.relative_to(data))]:
                raise ValueError(f"Unexpected recording {path}")
            _, state, torque, hold, _ = bench.read_log(path)
            model = bench.oracle(project, grams / 1000)
            link = model.body("link4").id
            base = predict(model, state)
            columns = []
            for axis in range(3):
                original = model.body_ipos[link, axis]
                model.body_ipos[link, axis] = original + 0.004
                plus = predict(model, state)
                model.body_ipos[link, axis] = original - 0.004
                minus = predict(model, state)
                model.body_ipos[link, axis] = original
                columns.append((plus - minus) * (0.06 / 0.008))
            designs.append(np.stack(columns, axis=-1))
            residuals.append(torque - base)
            holds.append(hold)
            weights.append(np.where(hold, 1 / hold.sum(), 1 / (~hold).sum()))
            groups.extend([grams] * len(hold))
    X = np.concatenate(designs)
    y = np.concatenate(residuals)
    hold = np.concatenate(holds)
    w = np.concatenate(weights)
    g = np.asarray(groups)

    def fit(mask):
        n = len(np.unique(g[mask])) * 5
        scale = np.sqrt(w[mask] * np.where(hold[mask], 0.04, 1) / (n * 7))
        matrix = (X[mask] * scale[:, None, None]).reshape(-1, 3)
        target = (y[mask] * scale[:, None]).ravel()
        return lsq_linear(
            np.vstack([matrix, 0.25 * np.eye(3)]),
            np.r_[target, np.zeros(3)],
            bounds=(-0.12, 0.12),
        ).x

    cv = np.empty_like(y)
    for mass in bench.MASSES:
        test = g == mass
        cv[test] = y[test] - X[test] @ fit(~test)
    result = dict(
        com_delta_m=np.round(0.06 * fit(np.ones_like(hold, bool)), 5).tolist(),
        calibration_recordings=25,
    )
    for phase, mask in [("hold", hold), ("moving", ~hold)]:
        result[phase + "_cv_rms_Nm"] = float(
            np.sqrt(np.average((cv[mask] ** 2).mean(axis=1), weights=w[mask]))
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "data"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(identify(args.project, args.data), indent=2))
