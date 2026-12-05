"""Run the physical UR5e RTDE recording with the app and independent MuJoCo stepping.

source/original is the pinned INTO-CPS space-delimited RTDE file. source/xml/
contains the matching Menagerie UR5e scene, model and assets. Only the initial
keyframe is changed. Calibration does not use the encoder observations.
"""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import mujoco as mj
import numpy as np


def run(cli, *args):
    subprocess.run([cli, *args], check=True, stdout=subprocess.DEVNULL)


def oracle(m, elapsed, cmd, speed, mode):
    d, g = mj.MjData(m), mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    dt = m.opt.timestep
    ticks = np.floor(elapsed / dt + 0.5).astype(int)
    poses = np.zeros_like(cmd)
    applied = np.zeros_like(cmd)
    kp, kv = m.actuator_gainprm[:, 0], -m.actuator_biasprm[:, 2]
    j = row = 0
    for tick in range(ticks[-1] + 1):
        t = tick * dt
        while j + 1 < len(elapsed) and elapsed[j + 1] <= t + 8 * np.finfo(
            float
        ).eps * max(1.0, t):
            j += 1
        control, velocity = cmd[j].copy(), speed[j].copy()
        if mode == "servo-linear" and j + 1 < len(elapsed):
            frac = np.clip((t - elapsed[j]) / (elapsed[j + 1] - elapsed[j]), 0.0, 1.0)
            control += frac * (cmd[j + 1] - cmd[j])
            velocity += frac * (speed[j + 1] - speed[j])
        if mode != "raw":
            g.qpos[:] = d.qpos
            mj.mj_forward(m, g)
            control += (
                g.qfrc_bias[m.jnt_dofadr[m.actuator_trnid[:, 0]]]
                / m.actuator_gear[:, 0]
                / kp
            )
            if mode in ("servo-speed", "servo-linear"):
                control += kv * velocity / kp
        d.ctrl[:] = np.clip(
            control, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        )
        mj.mj_forward(m, d)
        if row < len(ticks) and tick == ticks[row]:
            poses[row] = d.qpos
            applied[row] = d.ctrl
            row += 1
        if tick < ticks[-1]:
            mj.mj_step(m, d)
    return poses, applied


def metrics(err):
    e = np.rad2deg(err)
    return {
        "peakDeg": np.max(np.abs(e), axis=0).tolist(),
        "rmsDeg": np.sqrt(np.mean(e**2, axis=0)).tolist(),
        "pooledRMSdeg": float(np.sqrt(np.mean(e**2))),
    }


def window(cli, src, out, name, rows):
    def channels(kind):
        return np.array([[float(row[f"{kind}_{i}"]) for i in range(6)] for row in rows])

    q, dq, cmd, speed = map(
        channels, ("actual_q", "actual_qd", "target_q", "target_qd")
    )
    times = np.array([float(row["timestamp"]) for row in rows])
    elapsed = times - times[0]
    res = {
        "rows": len(rows),
        "seconds": float(elapsed[-1]),
        "targetMinusEncoder": metrics(cmd - q),
        "excursionDeg": np.rad2deg(np.ptp(q, axis=0)).tolist(),
    }
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp)
        plant = scratch / "xml"
        shutil.copytree(src / "xml", plant)
        xml = ET.parse(plant / "ur5e.xml")
        home = xml.find(".//keyframe/key[@name='home']")
        for field, values in [("qpos", q[0]), ("qvel", dq[0]), ("ctrl", cmd[0])]:
            home.set(field, " ".join(map(str, values)))
        xml.write(plant / "ur5e.xml")
        m = mj.MjModel.from_xml_path(str(plant / "scene.xml"))
        acts = [m.actuator(i).name for i in range(m.nu)]
        joints = [m.joint(i).name for i in range(m.njnt)]
        assert m.nq == m.nu == 6 and acts[2] == "elbow"
        res["joints"] = joints
        base = scratch / "base.numibench"
        run(cli, "--make-mechanism", plant / "scene.xml", base)
        for mode in ("raw", "servo", "servo-speed", "servo-linear"):
            key = f"{name}-{mode}"
            prefix = "ctrl." if mode == "raw" else "servo."
            header = ["timestamp [s]"] + [prefix + a + " [rad]" for a in acts]
            data = [times[:, None], cmd]
            if mode in ("servo-speed", "servo-linear"):
                header.extend("refvel." + a + " [rad/s]" for a in acts)
                data.append(speed)
            header.extend("q." + j + " [rad]" for j in joints)
            data.append(q)
            log = out / (key + "-inputs.csv")
            with log.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(np.hstack(data))
            doc = scratch / (key + ".numibench")
            extra = []
            if mode == "servo-linear":
                mapping = scratch / "mapping.json"
                run(cli, "--suggest-controls", base, log, mapping)
                fields = json.loads(mapping.read_text())
                fields["interpolation"] = "linear"
                mapping.write_text(json.dumps(fields))
                extra = [mapping]
            run(cli, "--record-controls", base, log, doc, *extra)
            run(cli, "--verify-bench", doc)
            run(cli, "--export-recording", doc, out / (key + "-aligned.csv"))
            run(cli, "--inspect-errors", doc, out / (key + "-peaks.json"))
            v = np.loadtxt(out / (key + "-aligned.csv"), delimiter=",", skiprows=1)
            p, controls = oracle(m, elapsed, cmd, speed, mode)
            actual, sim = v[:, -12::2], v[:, -11::2]
            assert np.allclose(actual, q, rtol=0, atol=1e-12)
            bench = json.loads(doc.read_bytes())["mechanism"]
            assert (
                bench["backend"] != "mujoco"
                and "compatible_stages=0 " in bench["diagnostics"]
            )
            res[mode] = metrics(sim - q)
            res[mode].update(
                oracleMaxDiffRad=float(np.max(np.abs(sim - p))),
                appliedMaxDiff=float(np.max(np.abs(v[:, 3:14:2] - controls))),
                elbowWorstRow=int(np.argmax(np.abs(sim[:, 2] - q[:, 2]))),
            )
            del bench
            assert res[mode]["oracleMaxDiffRad"] < 1e-8, (name, mode, res[mode])
            assert res[mode]["appliedMaxDiff"] < 1e-8, (name, mode, res[mode])
            with zipfile.ZipFile(
                out / (key + ".zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=3
            ) as z:
                z.write(doc, doc.name)
            doc.unlink()
            print(name, mode, res[mode], flush=True)
    return res


def main():
    a = argparse.ArgumentParser()
    for arg in ("cli", "source", "out"):
        a.add_argument(arg, type=Path)
    args = a.parse_args()
    assert mj.__version__ == "4.1.0"
    src = args.source
    srcfile = src / "original"
    sha = hashlib.sha256(srcfile.read_bytes()).hexdigest()
    assert sha == "42ed51e4f41b21a2c4652794a88567fcb157f720cc09d8164441e8a4cf6f03e3"
    args.out.mkdir(exist_ok=True, parents=True)
    with srcfile.open() as f:
        rows = list(csv.DictReader(f, delimiter=" "))
    assert len(rows) == 1196
    results = {
        "recordingSHA256": sha,
        "modelSHA256": hashlib.sha256((src / "xml/ur5e.xml").read_bytes()).hexdigest(),
    }
    assert (
        results["modelSHA256"]
        in {
            "2311486b7d013caa5db76d0abe46b5b235642c7baf3b91fbb7dbd93048774fa5",  # stock
            "6ad8c23f9cc3a4697208dd22f58b94c55a264c4ab3f426c5327bff8c10d75088",  # stock with Build 32 initial keyframe
        }
    )
    assert (
        hashlib.sha256((src / "xml/scene.xml").read_bytes()).hexdigest()
        == "139e7214aa90da401fa8fb4c78f46e1c57f9b1ad849780d5a379da9d047fc339"
    )
    for name, section in [("hold", rows[:401]), ("heldout", rows[400:])]:
        results[name] = window(args.cli, src, args.out, name, section)
        (args.out / "servo-results.json").write_text(json.dumps(results, indent=2))
    hold = results["hold"]
    assert 0.443 < hold["raw"]["peakDeg"][2] < 0.445
    assert (
        hold["servo-speed"]["peakDeg"][2] < 0.05
        and hold["servo-speed"]["pooledRMSdeg"] < hold["raw"]["pooledRMSdeg"]
    )
    motion = results["heldout"]
    assert motion["servo-speed"]["peakDeg"][2] < motion["raw"]["peakDeg"][2]
    assert motion["servo-linear"]["peakDeg"][2] < 0.05


if __name__ == "__main__":
    main()
