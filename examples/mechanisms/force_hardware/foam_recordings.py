"""Paired Robotiq encoder and HBM load-cell calibration recordings, sampled on the robot clock."""

import numpy as np


def speed(path):
    token = path.stem.rsplit("-", 1)[1]
    return token if token == "manualspeed" else float(token)


def recordings(root):
    for mat in sorted(root.iterdir()):
        if not mat.is_dir():
            continue
        robot = sorted((mat / "Robot").glob("*.txt"))
        sensor = sorted((mat / "Sensor").glob("*.csv"))
        for v in dict.fromkeys(speed(p) for p in robot):
            rs = [p for p in robot if speed(p) == v]
            ss = [p for p in sensor if speed(p) == v]
            if len(rs) != len(ss):
                raise ValueError(f"Unpaired recordings for {mat.name} at {v}")
            for r, s in zip(rs, ss):
                yield mat.name, v, r, s


def align(robot, sensor):
    # Position in mm is aperture. The uninitialized zero sample precedes the first open signal.
    raw = np.loadtxt(robot, skiprows=1)
    cell = np.genfromtxt(sensor, delimiter=";", skip_header=1)[:, :4]
    with robot.open() as src:
        fields = src.readline().split()
    if fields == ["Position", "Current"]:
        # These two files omit timestamps and store normalized closure. Their
        # durations at the sibling runs' 100 Hz are an explicit sensitivity case.
        raw = np.c_[np.arange(len(raw)) * 0.01, 85 * (1 - raw[:, 0]), raw[:, 1]]
    elif fields != ["Time", "Position", "Current"]:
        raise ValueError(f"Unknown encoder schema in {robot}")
    idx = np.flatnonzero(raw[:, 1] > 80)[0]
    raw = raw[idx:]
    base = raw[0, 0]
    t = np.arange(0, raw[-1, 0] - base, 0.01)
    w = np.interp(t + base, raw[:, 0], raw[:, 1])
    st = cell[:, 0]
    load = cell[:, 2] - np.median(cell[st < 0.25, 2])
    if not (
        np.all(np.diff(raw[:, 0]) > 0)
        and np.all(np.diff(st) > 0)
        and np.isfinite(raw).all()
        and np.isfinite(load).all()
    ):
        raise ValueError("Invalid recording clocks or measurements")
    # Only the first 18 seconds register independent recording clocks. The evaluated tail is untouched.
    pre = t < 18
    proxy = np.maximum(0, np.percentile(w[pre], 95) - w)
    offsets = np.arange(-5.0, 10.0, 0.01)

    def similarity(off):
        keep = pre & (t + base + off >= 0) & (t + base + off <= st[-1])
        f = np.interp(t[keep] + base + off, st, load)
        return np.corrcoef(proxy[keep], f)[0, 1]

    scores = np.array([similarity(o) for o in offsets])
    off = offsets[np.nanargmax(scores)]
    use = (t + base + off >= st[0]) & (t + base + off <= st[-1])
    force = np.interp(t[use] + base + off, st, load)
    return t[use], w[use], force, float(off), float(np.nanmax(scores))


def load(root, subset):
    out = []
    for mat, v, r, s in recordings(root):
        role = "train" if v in [0.005, 0.05, 0.5] else "test"
        if subset != role:
            continue
        t, w, f, off, corr = align(r, s)
        out.append(
            {
                "mat": mat,
                "speed": v,
                "id": r.stem,
                "t": t,
                "w": w,
                "f": f,
                "clockOffset": off,
                "clockCorr": corr,
            }
        )
    return out


def metrics(q, p):
    use = q["t"] >= q.get("scoreStart", 34)
    f = q["f"][use]
    p = p[use]
    return {
        "n": len(f),
        "minN": float(f.min()),
        "maxN": float(f.max()),
        "rmsN": float(np.mean((p - f) ** 2) ** 0.5),
        "peakErrorN": float(p.max() - f.max()),
        "zeroRmsN": float(np.mean(f * f) ** 0.5),
        "meanBaselineN": float(np.std(f)),
    }
