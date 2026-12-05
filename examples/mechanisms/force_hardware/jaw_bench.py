"""Replay a symmetric static jaw fixture from register-derived efforts. Dwell time is authored."""

from pathlib import Path
import json
import sys
import subprocess
import io
import csv
import mujoco as mj
import numpy as np


def run(cli, results, out):
    out.mkdir(exist_ok=True)
    cases = json.loads(results.read_text())
    geom = '<geom name="{0}" type="sphere" size=".01" mass=".12"/>'
    bodies = ""
    motors = ""
    for name, sign in [("left", 1), ("right", -1)]:
        bodies += (
            f'<body name="{name}" pos="{-sign * 0.03} 0 .04"><joint name="{name}" type="slide" axis="{sign} 0 0"/>'
            + geom.format(name + "pad")
            + "</body>"
        )
        motors += f'<motor name="{name}" joint="{name}"/>'
    xml = (
        '<mujoco model="2F-140 effective static jaw fixture"><option timestep=".002" gravity="0 0 0"/><default><geom condim="1" solref=".012 1"/></default><worldbody><geom name="object" type="box" pos="0 0 .04" size=".02 .03 .03"/>'
        + bodies
        + "</worldbody><actuator>"
        + motors
        + "</actuator></mujoco>"
    )
    path = out / "fixture.xml"
    path.write_text(xml)
    log = out / "jaw.csv"
    base = out / "base.numibench"
    doc = out / "Robotiq-static.numibench"
    mapping = out / "map.json"
    n = 100
    effort = np.repeat([c["predicted"] for c in cases], n)
    measured = np.repeat([c["measured"] for c in cases], n)
    np.savetxt(
        log,
        np.c_[np.arange(len(effort)) * 0.002, effort, effort, measured, measured],
        fmt="%.12g",
        delimiter=",",
        header="time [s],ctrl.left [N],ctrl.right [N],normal.object.leftpad [N],normal.object.rightpad [N]",
        comments="",
    )

    def call(*args):
        subprocess.run([cli, *args], check=True, stdout=subprocess.DEVNULL)

    call("--make-mechanism", path, base)
    call("--suggest-controls", base, log, mapping)
    m = json.loads(mapping.read_text())
    for c in m["channels"]:
        if c["column"].startswith("ctrl."):
            c["modelUnit"] = "N"
    mapping.write_text(json.dumps(m))
    call("--record-controls", base, log, doc, mapping)
    call("--verify-bench", doc)
    call("--export-recording", doc, out / "aligned.csv")
    m = json.loads(doc.read_text())["mechanism"]
    assert m["backend"] != "mujoco" and "compatible_stages=0 " in m["diagnostics"]
    tr = np.genfromtxt(io.StringIO(m["trace"]), delimiter=",", names=True)
    native = tr["contact_normal_N"] / 2
    model = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(model)
    both = []
    for e in effort:
        d.ctrl[:] = e
        mj.mj_forward(model, d)
        pair = np.zeros(2)
        f = np.zeros(6)
        for i in range(d.ncon):
            contact = d.contact[i]
            pad = next(g for g in contact.geom if g != 0)
            mj.mj_contactForce(model, d, i, f)
            pair[pad - 1] += f[0]
        both.append(pair)
        mj.mj_step(model, d)
    both = np.array(both)
    with (out / "aligned.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = ["normal.object." + p + "pad [N] simulated [N]" for p in ("left", "right")]
    named = np.array([[float(row[k]) for k in keys] for row in rows])
    assert named.shape == both.shape
    delta = max(np.max(abs(native[:, None] - both)), np.max(abs(named - both)))
    assert delta < 1e-6, (delta, len(native), len(both))
    pk = native.reshape(-1, n)[:, -10:].mean(axis=1)
    err = pk - measured[::n]
    report = {
        "settings": len(cases),
        "maeN": float(np.mean(abs(err))),
        "maxErrorN": float(max(abs(err))),
        "maxOracleN": float(delta),
        "perSetting": [dict(c, nativeN=float(p)) for c, p in zip(cases, pk)],
    }
    (out / "jaw-static-results.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "perSetting"})


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
