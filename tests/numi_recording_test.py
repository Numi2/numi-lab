"""Check the public recorder, original log sampling and peak context against an XML-based MuJoCo oracle."""

import argparse
import base64
import csv
import json
import math
from pathlib import Path
import plistlib
import shutil
import subprocess
import struct
import tempfile

import mujoco
import numpy as np


def run(cli, *args, ok=True):
    p = subprocess.run([cli, *args], capture_output=True, text=True)
    assert (p.returncode == 0) == ok, (args, p.stdout, p.stderr)
    return p.stdout


XML = """<mujoco model="Instrumented test stand"><option timestep=".002" noslip_iterations="1"/>
<worldbody><geom name="floor" type="plane" size="1 1 .1"/>
<body name="carriage" pos="0 0 .048"><joint name="height" type="slide" axis="0 0 1"/>
<geom name="foot" type="sphere" size=".05" mass="1"/></body>
<body name="rotor" pos=".18 0 .16"><joint name="shaft" damping=".03" axis="0 1 0"/>
<geom name="arm" type="capsule" fromto="0 0 0 .12 0 0" size=".012" mass=".2"/></body></worldbody>
<actuator><motor name="preload" joint="height"/><position name="servo" joint="shaft" kp="2" ctrlrange="-.4 .4"/></actuator>
<keyframe><key name="loaded" time=".75" ctrl="2 0"/></keyframe></mujoco>"""

MS = np.array([0.0, 3.2, 4.8, 10.0, 71.0, 114.8, 199.4, 266.12, 298.0, 401.8, 500.0])
DEG = np.array([4.0, 5.0, -6.0, 55.0, 8.0, -10.0, 13.0, -6.0, 12.0, 2.0, -4.0])


def oracle(xml, linear):
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    ticks = np.floor(MS / (m.opt.timestep * 1000) + 0.5).astype(int)
    rows, poses, contacts, clipped = [], [], [], 0
    for step in range(ticks[-1] + 1):
        t = step * m.opt.timestep
        idx = np.searchsorted(MS, t * 1000 + 1e-10, side="right") - 1
        val = math.radians(np.interp(t * 1000, MS, DEG) if linear else DEG[idx])
        d.ctrl[1] = np.clip(val, -0.4, 0.4)
        clipped += int(val != d.ctrl[1] and step < ticks[-1])
        mujoco.mj_forward(m, d)
        force = 0.0
        point = None
        for i, c in enumerate(d.contact):
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f)
            if set(c.geom) == {0, 1} and c.efc_address >= 0:
                force += f[0]
                point = c.pos.copy()
        for _ in np.where(ticks == step)[0]:
            rows.append(
                [d.time, d.ctrl[1], d.qpos[1], d.qvel[1], d.qfrc_actuator[0], force]
            )
            poses.append(d.geom_xpos.copy())
            contacts.append(point)
        if step < ticks[-1]:
            mujoco.mj_step(m, d)
    return np.array(rows), poses, contacts, clipped


def compensated_servo(cli, root):
    """A negative transmission and partial body gravity compensation must balance a known load."""
    xml, base = root / "lift.xml", root / "lift.numibench"
    xml.write_text("""<mujoco><option timestep=".002"/><worldbody><body gravcomp=".5">
    <joint name="rail" type="slide" axis="0 0 1"/><geom size=".01" mass="2"/>
    </body></worldbody><actuator><position name="lift" joint="rail" gear="-2" kp="100" kv="4" ctrlrange="-.2 .2"/>
    </actuator></mujoco>""")
    run(cli, "--make-mechanism", xml, base)
    log, doc, aligned = (
        root / "servo.csv",
        root / "servo.numibench",
        root / "servo-aligned.csv",
    )
    log.write_text(
        "time [s],servo.lift [m],refvel.lift [m/s],q.rail [m]\n0,0,0,0\n.12,0,.2,0\n.18,1,0,0\n"
    )
    run(cli, "--record-controls", base, log, doc)
    run(cli, "--verify-bench", doc)
    run(cli, "--export-recording", doc, aligned)
    data = np.loadtxt(aligned, delimiter=",", skiprows=1)
    gravity = (2 * 9.81 * 0.5) / (-2 * 100)
    np.testing.assert_allclose(
        data[:, 3], [gravity, gravity + 4 * 0.2 / 100, 0.2], atol=1e-12
    )
    np.testing.assert_allclose(data[:2, -1], 0.0, atol=1e-12)
    for cols in ["refvel.lift [m/s]", "ctrl.lift [m],servo.lift [m]"]:
        values = ",".join("0" for _ in cols.split(","))
        log.write_text(f"time [s],{cols}\n0,{values}\n.1,{values}\n")
        run(cli, "--record-controls", base, log, doc, ok=False)


def exercise(cli, root, render):
    root.mkdir(parents=True, exist_ok=True)
    compensated_servo(cli, root)
    xml, bench, log = (
        root / "stand.xml",
        root / "stand.numibench",
        root / "instrumented.csv",
    )
    xml.write_text(XML)
    run(cli, "--make-mechanism", xml, bench)
    baseline, *_ = oracle(xml, False)
    headers = [
        "time [ms]",
        "ctrl.servo [deg]",
        "shaft.position [deg]",
        "v.shaft [rpm]",
        "effort.height [mN]",
        "normal.floor.foot [N]",
        "contact_normal [N]",
        "comment",
    ]
    with log.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i, (t, u, q, v, effort, force) in enumerate(baseline):
            writer.writerow(
                [
                    1000 + MS[i],
                    DEG[i],
                    math.degrees(q) + (10 if i == 3 else 0),
                    v * 60 / (2 * math.pi),
                    effort * 1000,
                    force + (4 if i == 5 else 0),
                    force,
                    "unused",
                ]
            )
    mapfile = root / "mapping.json"
    run(cli, "--suggest-controls", bench, log, mapfile)
    mapping = json.loads(mapfile.read_text())
    targets = [b["target"] for b in mapping["channels"]]
    assert targets == [
        "",
        "ctrl.1",
        "q.1",
        "v.1",
        "effort.0",
        "pair.0.1",
        "normal",
        "",
    ], targets
    result = {}
    for linear in [False, True]:
        mode = "linear" if linear else "hold"
        mapping["interpolation"] = mode
        mapfile.write_text(json.dumps(mapping))
        doc = root / (mode + ".numibench")
        run(cli, "--record-controls", bench, log, doc, mapfile)
        run(cli, "--verify-bench", doc)
        run(cli, "--inspect-errors", doc, root / (mode + ".json"))
        run(cli, "--export-recording", doc, root / (mode + ".csv"))
        y, poses, contacts, clipped = oracle(xml, linear)
        report = json.loads((root / (mode + ".json")).read_text())
        with (root / (mode + ".csv")).open() as f:
            aligned = list(csv.reader(f))[1:]
        actual = np.array(aligned, dtype=float)
        np.testing.assert_allclose(actual[:, 0], 1 + MS / 1000, atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            actual[:, [1, 3, 5, 7, 9, 11, 13]],
            y[:, [0, 1, 2, 3, 4, 5, 5]],
            atol=1e-10,
            rtol=1e-11,
        )
        assert report[0]["clippedSteps"] == clipped and clipped > 0
        assert np.all(actual[:, 9] == 2), "unmapped keyframe preload was overwritten"
        measured = [i for i, r in enumerate(report) if "peak" in r]
        mechanism = json.loads(doc.read_text())["mechanism"]
        saved = np.frombuffer(
            base64.b64decode(mechanism["inspection"]["poses"]), dtype="<f4"
        ).reshape(len(measured), -1)
        for k, j in enumerate(measured):
            score = report[j]
            i = score["row"]
            errors = np.abs(actual[:, 2 + j * 2] - actual[:, 3 + j * 2])
            assert i == np.argmax(errors) and math.isclose(
                score["peak"], errors[i], abs_tol=1e-12
            )
            assert math.isclose(
                score["rms"], np.sqrt(np.mean(errors**2)), abs_tol=1e-11
            )
            assert abs(saved[k, 0] - y[i, 0]) < 1e-6
            np.testing.assert_allclose(
                saved[k, 1:].reshape(-1, 7)[:, :3], poses[i], atol=2e-7, rtol=0
            )
        pair = report[4]
        assert (
            pair["worstInGroup"] == "Contact normal force (N)"
            and "worstInGroup" not in report[5]
        )
        assert pair["row"] == 5 and pair["step"] == 57
        assert math.isclose(pair["logTime"], 1.1148) and math.isclose(
            pair["modelTime"], 0.864
        )
        assert pair["geomIDs"] == [0, 1] and pair["contact"] == "floor ↔ foot"
        np.testing.assert_allclose(
            pair["contactPoint"], contacts[5], rtol=0, atol=1e-12
        )
        assert math.isclose(pair["contactNormal"], y[5, 5], abs_tol=1e-9)
        if not linear:
            assert (
                report[1]["joint"] == "shaft"
                and report[1]["row"] == 3
                and not report[1]["geomIDs"]
            )
            assert math.isclose(report[1]["peak"], math.radians(10))
            assert math.isclose(pair["peak"], 4, abs_tol=1e-10)
            if render:
                run(cli, "--render-error", doc, "pair.0.1", root / "contact.png")
                run(cli, "--render-error", doc, "q.1", root / "joint.png")
                # Detect an occluded contact pin in the actual SceneKit snapshot.
                for name, contact_expected in [("contact", True), ("joint", False)]:
                    bmp = root / (name + ".bmp")
                    subprocess.run(
                        [
                            "sips",
                            "-s",
                            "format",
                            "bmp",
                            root / (name + ".png"),
                            "--out",
                            bmp,
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                    raw = bmp.read_bytes()
                    offset = struct.unpack_from("<I", raw, 10)[0]
                    assert (
                        raw[:2] == b"BM" and struct.unpack_from("<H", raw, 28)[0] == 32
                    )
                    blue, green, red, _ = (
                        np.frombuffer(raw, dtype=np.uint8, offset=offset)
                        .reshape(-1, 4)
                        .T
                    )
                    yellow = np.count_nonzero((red > 230) & (green > 210) & (blue < 90))
                    assert (yellow >= 20) == contact_expected, (name, yellow)
                    bmp.unlink()
        result[mode] = dict(
            maxOracleDifference=float(
                np.max(
                    np.abs(
                        actual[:, [1, 3, 5, 7, 9, 11, 13]] - y[:, [0, 1, 2, 3, 4, 5, 5]]
                    )
                )
            ),
            clipped=clipped,
            peakContact=pair,
        )
    focus_map = dict(mapping, interpolation="hold")
    focus_map["channels"] = sorted(
        mapping["channels"], key=lambda b: b["target"] != "pair.0.1"
    )
    mapfile.write_text(json.dumps(focus_map))
    run(cli, "--record-controls", bench, log, root / "force-focus.numibench", mapfile)

    # Peak-only trials must preserve the command log, actuator catalog and
    # the full result for the unedited recording. Check against fresh runs.
    source = json.loads((root / "force-focus.numibench").read_text())
    source["mechanism"]["body"] = 1
    trial = root / "mass-input.numibench"
    sweep = root / "mass-sweep.numibench"
    trial.write_text(json.dumps(source))
    run(cli, "--sweep-bench", trial, sweep, "drive", ".03", ".08", ok=False)
    scales = ["1.25", "0.75", "1"]
    run(cli, "--sweep-bench", trial, sweep, "mass", *scales)
    run(cli, "--verify-bench", sweep)
    saved = json.loads(sweep.read_text())["mechanism"]
    for field in ("recording", "trace", "poses", "inspection"):
        assert saved[field] == source["mechanism"][field]
    trials = saved["sweep"]["trials"]
    assert [t["setting"] for t in trials] == list(map(float, scales))
    for setting in trials:
        source["mechanism"]["massScale"] = setting["setting"]
        trial.write_text(json.dumps(source))
        run(cli, "--run-bench", trial, trial)
        trace = json.loads(trial.read_text())["mechanism"]["trace"]
        values = csv.DictReader(trace.splitlines())
        assert max(float(r["contact_normal_N"]) for r in values) == setting["peakNormalN"]

    # Check invalid assignments, dimensions, log shape, and an altered embedded peak.
    for kind in (
        "duplicate",
        "units",
        "nonfinite",
        "reversed",
        "long",
        "controls-only",
        "native",
        "corruption",
        "range-edit",
    ):
        mapping["interpolation"] = "hold"
        spec = json.loads(json.dumps(mapping))
        source = log
        if kind == "corruption":
            contents = json.loads((root / "hold.numibench").read_text())
            contents["mechanism"]["inspection"]["peaks"][4]["a"] = 2
            bad = root / "invalid.numibench"
            bad.write_text(json.dumps(contents))
            run(cli, "--verify-bench", bad, ok=False)
            continue
        if kind == "range-edit":
            contents = json.loads(bench.read_text())
            contents["mechanism"]["rangeEdits"] = "actuator 1 -.05 .05"
            edited = root / "edit.numibench"
            edited.write_text(json.dumps(contents))
            mapfile.write_text(json.dumps(mapping))
            doc = root / "limited.numibench"
            run(cli, "--record-controls", edited, log, doc, mapfile)
            run(cli, "--export-recording", doc, root / "limited.csv")
            with (root / "limited.csv").open() as f:
                assert (
                    max(abs(float(row[3])) for row in list(csv.reader(f))[1:]) <= 0.05
                )
            continue
        if kind == "duplicate":
            spec["channels"][-1].update(target="q.1", unit="rad")
        if kind == "units":
            spec["channels"][2]["unit"] = "N"
        if kind in ("nonfinite", "reversed", "long"):
            lines = list(csv.reader(log.read_text().splitlines()))
            lines[-1][0] = {"nonfinite": "NaN", "reversed": "1001", "long": "80000"}[
                kind
            ]
            source = root / "invalid.csv"
            with source.open("w") as f:
                csv.writer(f).writerows(lines)
        if kind in ("controls-only", "native"):
            for b in spec["channels"]:
                b["target"] = ""
            spec["channels"][1].update(
                target="ctrl.0" if kind == "native" else "ctrl.1",
                unit="mN" if kind == "native" else "deg",
                modelUnit="N" if kind == "native" else "rad",
            )
        mapfile.write_text(json.dumps(spec))
        ok = kind in ("controls-only", "native")
        run(
            cli,
            "--record-controls",
            bench,
            source,
            root / "subset.numibench",
            mapfile,
            ok=ok,
        )
        if ok:
            run(cli, "--verify-bench", root / "subset.numibench")
    # Test the independent solver reading the same controls and reporting its own contact forces.
    native_xml = root / "native.xml"
    native_xml.write_text(XML.replace(' noslip_iterations="1"', ""))
    native_base = root / "independent-base.numibench"
    run(cli, "--make-mechanism", native_xml, native_base)
    state = json.loads(native_base.read_text())
    state["mechanism"]["backend"] = "active-set"
    native_base.write_text(json.dumps(state))
    mapping["interpolation"] = "hold"
    mapfile.write_text(json.dumps(mapping))
    native = root / "independent.numibench"
    run(cli, "--record-controls", native_base, log, native, mapfile)
    run(cli, "--compare-bench", native, native)
    run(cli, "--verify-bench", native)
    run(cli, "--inspect-errors", native, root / "independent.json")
    rr = json.loads((root / "independent.json").read_text())
    assert (
        rr[4]["row"] == 5
        and abs(rr[4]["peak"] - 4) < 1e-7
        and rr[4]["contactNormal"] > 1
    )
    assert rr[3]["peak"] < 1e-10 and rr[1]["joint"] == "shaft"
    # URDF supplies no actuator here. Apply a translational force and rotational torque independently.
    urdf = root / "passive.urdf"
    urdf.write_text("""<robot name="passive"><link name="base"/>
<link name="slide"><inertial><mass value="1"/><inertia ixx=".02" ixy="0" ixz="0" iyy=".02" iyz="0" izz=".02"/></inertial>
<collision><geometry><box size=".04 .04 .04"/></geometry></collision></link>
<link name="wheel"><inertial><mass value=".2"/><inertia ixx=".003" ixy="0" ixz="0" iyy=".003" iyz="0" izz=".003"/></inertial>
<collision><geometry><sphere radius=".03"/></geometry></collision></link>
<joint name="rail" type="prismatic"><parent link="base"/><child link="slide"/><axis xyz="1 0 0"/><limit lower="-2" upper="2" effort="10" velocity="20"/></joint>
<joint name="shaft" type="continuous"><parent link="slide"/><child link="wheel"/><origin xyz="0 0 .1"/><axis xyz="0 0 1"/></joint></robot>""")
    um = mujoco.MjModel.from_xml_path(str(urdf))
    ud = mujoco.MjData(um)
    assert um.nu == 0 and um.nv == 2
    ut = np.array([0.0, 0.019, 0.04, 0.12, 0.21, 0.2104])
    force = np.array([1.0, 1.3, -0.7, 0.1, 1.0, 0.0])
    torque = np.array([0.02, -0.03, 0.03, 0.0, -0.01, 0.0])
    expected = []
    for k in range(math.ceil(ut[-1] / um.opt.timestep) + 1):
        now = k * um.opt.timestep
        j = np.searchsorted(ut, now + 1e-14, side="right") - 1
        ud.qfrc_applied[:] = [force[j], torque[j]]
        mujoco.mj_forward(um, ud)
        for _ in np.where(np.floor(ut / um.opt.timestep + 0.5).astype(int) == k)[0]:
            expected.append(ud.qpos.copy())
        mujoco.mj_step(um, ud)
    up = root / "passive-base.numibench"
    run(cli, "--make-mechanism", urdf, up)
    source = root / "passive.csv"
    with source.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "time [s]",
                "applied.rail [mN]",
                "applied.shaft [Nmm]",
                "q.rail [mm]",
                "q.shaft [deg]",
            ]
        )
        for i, t in enumerate(ut):
            writer.writerow(
                [
                    t,
                    force[i] * 1000,
                    torque[i] * 1000,
                    expected[i][0] * 1000,
                    math.degrees(expected[i][1]),
                ]
            )
    passive = root / "passive.numibench"
    run(cli, "--record-controls", up, source, passive)
    run(cli, "--verify-bench", passive)
    run(cli, "--inspect-errors", passive, root / "passive.json")
    rs = json.loads((root / "passive.json").read_text())
    assert [s["id"] for s in rs] == ["applied.0", "applied.1", "q.0", "q.1"]
    assert (
        all("peak" not in s for s in rs[:2]) and max(s["peak"] for s in rs[2:]) < 1e-11
    )
    assert (
        np.linalg.norm(expected[-1]) > 0.01
        and json.loads(passive.read_text())["mechanism"]["steps"] == 106
    )
    result["passiveURDF"] = dict(
        axes=2,
        actuators=0,
        maxPositionError=max(s["peak"] for s in rs[2:]),
        terminal=expected[-1].tolist(),
    )
    (root / "oracle.json").write_text(json.dumps(result, indent=2))
    print(
        "Recorded controls, sample alignment, clipping, peak poses, contact context, cross-checks and rejection cases passed."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cli", type=Path)
    p.add_argument("--helper", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--render", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cli = a.cli.resolve()
        if a.helper:
            contents = tmp / "Numi Recording Test.app/Contents"
            for sub in ["MacOS", "Helpers"]:
                (contents / sub).mkdir(parents=True, exist_ok=True)
            (contents / "Info.plist").write_bytes(
                plistlib.dumps(
                    dict(
                        CFBundleExecutable=cli.name,
                        CFBundleIdentifier="com.numi.recording-test",
                        CFBundlePackageType="APPL",
                        CFBundleVersion="1",
                    )
                )
            )
            (contents / "Helpers/metalrobo_mechanism").symlink_to(a.helper.resolve())
            for sub in ["lib", "Frameworks"]:
                (contents / sub).symlink_to(cli.parent.parent / sub)
            shutil.copy2(cli, contents / "MacOS" / cli.name)
            cli = contents / "MacOS" / cli.name
        exercise(cli, a.output or tmp / "results", a.render)
