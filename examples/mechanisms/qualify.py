"""Qualify the packaged app against original MJCFs with an independent MuJoCo process."""

import base64
import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import urllib.request
from pathlib import Path
import numpy as np
import mujoco as mj


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    return result.stdout.strip()


def stats(diff):
    values = np.asarray(diff)
    return (
        {"rms": float(np.sqrt(np.mean(values**2))), "peak": float(np.max(abs(values)))}
        if values.size
        else None
    )


def inventory(model, text):
    counts = {"body": 0, "joint": 0, "actuator": 0, "geom": 0}
    for row in csv.reader(io.StringIO(text), delimiter="\t"):
        kind = row[0]
        if kind == "model":
            np.testing.assert_allclose(
                np.array(row[1:], float),
                [model.nq, model.nv, model.nu, model.opt.timestep],
                rtol=1e-13,
            )
            continue
        i = int(row[1])
        expected = {
            "body": lambda: [
                model.body_parentid[i],
                model.body_mass[i],
                *model.body_inertia[i],
            ],
            "joint": lambda: [
                model.jnt_bodyid[i],
                model.jnt_type[i],
                model.jnt_limited[i],
                *model.jnt_range[i],
            ],
            "actuator": lambda: [
                model.actuator_ctrllimited[i],
                *model.actuator_ctrlrange[i],
            ],
            "geom": lambda: [
                model.geom_bodyid[i],
                model.geom_type[i],
                model.geom_contype[i],
                model.geom_conaffinity[i],
                *model.geom_size[i],
                *model.geom_rgba[i],
            ],
        }[kind]()
        obj = {
            "body": mj.mjtObj.mjOBJ_BODY,
            "joint": mj.mjtObj.mjOBJ_JOINT,
            "actuator": mj.mjtObj.mjOBJ_ACTUATOR,
            "geom": mj.mjtObj.mjOBJ_GEOM,
        }[kind]
        name = mj.mj_id2name(model, obj, i)
        if name:
            assert name == row[2], (kind, i, name, row[2])
        np.testing.assert_allclose(
            np.array(row[3:], float), expected, rtol=1e-13, atol=1e-13
        )
        counts[kind] += 1
    assert list(counts.values()) == [model.nbody, model.njnt, model.nu, model.ngeom]
    return counts


def original_runs(m, steps):
    d = mj.MjData(m)
    if m.nkey:
        mj.mj_resetDataKeyframe(m, d, 0)
    trace = []
    for i in range(steps + 1):
        mj.mj_forward(m, d)
        f = np.zeros(6)
        normal = 0.0
        for k in range(d.ncon):
            mj.mj_contactForce(m, d, k, f)
            normal += f[0]
        trace.append([d.time, *d.qpos, *d.qvel, normal, d.ncon])
        if i == steps:
            break
        for j in range(m.nu):
            value = 0.08 * math.sin(0.07 * (i + 1) + 0.4 * j)
            lo, hi = m.actuator_ctrlrange[j]
            d.ctrl[j] = (
                min(hi, max(lo, value * max(abs(lo), abs(hi))))
                if m.actuator_ctrllimited[j]
                else value
            )
        mj.mj_step(m, d)
    return np.array(trace)


def assess(m, test, reference):
    err = test - reference
    distances = []
    angles = []
    for j, kind in enumerate(m.jnt_type):
        start = 1 + m.jnt_qposadr[j]
        if kind == mj.mjtJoint.mjJNT_HINGE:
            angles.append(err[:, start])
        elif kind == mj.mjtJoint.mjJNT_SLIDE:
            distances.append(err[:, start])
        else:
            if kind == mj.mjtJoint.mjJNT_FREE:
                distances.extend(err[:, start : start + 3].T)
                start += 3
            a, b = test[:, start : start + 4], reference[:, start : start + 4]
            # Shortest relative rotation, accurate close to zero.
            sign = np.where(np.sum(a * b, axis=1) >= 0, 1, -1)[:, None]
            angles.append(
                4
                * np.arctan2(
                    np.linalg.norm(a - sign * b, axis=1),
                    np.linalg.norm(a + sign * b, axis=1),
                )
            )
    return dict(
        angle_rad=stats(angles),
        position_m=stats(distances),
        normal_force_N=stats(err[:, -2]),
        reference_peak_N=float(max(reference[:, -2])),
        contact_count_mismatches=int(np.count_nonzero(err[:, -1])),
        peak_contacts=int(max(reference[:, -1])),
    )


def qualify(root, app, out, name, entry):
    xml = root / (name + ".xml")
    if not xml.exists():
        xml.write_bytes(urllib.request.urlopen(entry["url"], timeout=45).read())
    assert hashlib.sha256(xml.read_bytes()).hexdigest() == entry["sha256"]
    exe = app / "Contents/MacOS/metalrobo_task_rollout"
    helper = app / "Contents/Helpers/metalrobo_mechanism"
    doc = out / (name + ".numibench")
    run(exe, "--make-mechanism", xml, doc)
    run(exe, "--compare-bench", doc, doc)
    run(exe, "--verify-bench", doc)
    mech = json.loads(doc.read_text())["mechanism"]
    m = mj.MjModel.from_xml_path(str(xml))
    counts = inventory(m, mech["inventory"])
    ref = original_runs(m, 100)

    def read(text):
        return np.loadtxt(io.StringIO(text), delimiter=",", skiprows=1)

    embedded = read(mech["referenceTrace"])
    np.testing.assert_allclose(embedded, ref, rtol=1e-7, atol=1e-7)
    metrics = assess(m, read(mech["trace"]), ref)
    for channel, limit in (
        ("angle_rad", 1e-6),
        ("position_m", 1e-6),
        ("normal_force_N", 1e-4),
    ):
        if metrics[channel] and metrics[channel]["peak"] > limit:
            raise ValueError(
                f"{name}: {channel} deviation {metrics[channel]} above {limit}"
            )
    assert metrics["contact_count_mismatches"] == 0
    if name == "closed":
        assert m.neq > 0
    if name == "inverted_pendulum":
        original = json.loads(doc.read_text())
        altered = out / "edited.numibench"
        row = original["mechanism"]
        row.update(
            body=1, massScale=1.6, rangeEdits="joint 0 -0.1 0.1\\nactuator 0 -0.2 0.2"
        )
        altered.write_text(json.dumps(original))
        run(exe, "--run-bench", altered, altered)
        run(exe, "--compare-bench", altered, altered)
        run(exe, "--verify-bench", altered)
        changed = json.loads(altered.read_text())["mechanism"]
        assert changed["trace"] != mech["trace"]
        np.testing.assert_allclose(
            read(changed["trace"]),
            read(changed["referenceTrace"]),
            rtol=1e-6,
            atol=1e-6,
        )
        original = json.loads(doc.read_text())
        poses = bytearray(base64.b64decode(original["mechanism"]["poses"]))
        poses[:4] = bytes.fromhex("0000803f")
        original["mechanism"]["poses"] = base64.b64encode(poses).decode()
        damaged = out / "bad-preview.json"
        damaged.write_text(json.dumps(original))
        assert (
            subprocess.run(
                [exe, "--verify-bench", damaged], capture_output=True
            ).returncode
            != 0
        )
    model = out / (name + ".mjb")
    run(helper, "--compile-mechanism", xml, model)
    times = {k: [] for k in ("projected", "mujoco")}
    for i in range(7):
        for k in list(times) if i % 2 == 0 else reversed(times):
            line = run(
                helper,
                "--run-mechanism",
                model,
                out / "timing.csv",
                k,
                "100",
                ".08",
                "0",
                "1",
            )
            times[k].append(float(re.search(r"step_ms=(\S+)", line)[1]))
    return dict(
        counts=counts,
        nv=m.nv,
        dt=m.opt.timestep,
        equalities=m.neq,
        tendons=m.ntendon,
        metrics=metrics,
        step_ms=times,
        median_ms={k: float(np.median(v)) for k, v in times.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("app", "input", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.input.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    assert mj.__version__ == "4.1.0"
    models = {}
    for group in ("models", "supplement"):
        models.update(json.loads(Path(__file__).with_name(group + ".json").read_text()))
    result = {}
    for name, entry in models.items():
        try:
            result[name] = qualify(args.input, args.app, args.output, name, entry)
        except Exception as exc:
            result[name] = {"error": str(exc)}
        print(
            name, result[name].get("error", result[name].get("median_ms")), flush=True
        )
        (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    if any("error" in row for row in result.values()):
        raise SystemExit(1)
