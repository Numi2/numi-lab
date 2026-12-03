"""Qualify the packaged inverse-dynamics instrument on a known two-hinge arm."""

import base64
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def test(app):
    app = Path(app).resolve() / "Contents"
    exe = app / "MacOS/metalrobo_task_rollout"
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        project = root / "Example.numiproject"
        xml = ET.fromstring("""<mujoco model="known"><compiler angle="radian"/><option gravity="0 0 -9.81" integrator="implicitfast"/>
          <worldbody><body name="base"><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/><geom type="box" size=".05 .05 .05"/>
          <body name="first" pos="0 0 .8"><joint name="one" armature=".2" axis="0 1 0" range="-2 2"/>
          <inertial pos=".10 0 0" mass=".8" diaginertia=".006 .010 .009"/><geom type="sphere" size=".03"/>
          <body name="second" pos=".25 0 .05"><joint name="two" armature=".3" axis="0 1 0" range="-2 2"/>
          <inertial pos=".09 0 .02" mass=".4" diaginertia=".003 .004 .004"/><geom type="sphere" size=".025"/>
          </body></body></body></worldbody><actuator><position kp="20" kv="1" forcerange="-10 10" name="m1" joint="one" ctrlrange="-1 1"/><position kp="20" kv="1" forcerange="-10 10" name="m2" joint="two" ctrlrange="-1 1"/></actuator><keyframe><key name="home" qpos="0 0"/></keyframe></mujoco>""")
        original = root / "model.xml"
        ET.ElementTree(xml).write(original)
        subprocess.run(
            [
                app / "Helpers/metalrobo_numi_window_catalog_compile",
                "--mjcf",
                original,
                "--output",
                project,
                "--metallib",
                app / "Resources/MetalRobo.metallib",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        states = root / "states.csv"
        output = root / "efforts.csv"
        q = np.array([[0.22, -0.31], [-0.61, 0.44], [0.38, 0.23]])
        v = np.array([[0, 0], [0.3, -1.2], [-0.5, 0.8]])
        a = np.array([[0, 0], [-1.7, 0.9], [2.3, 1.3]])
        with states.open("w") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "q.one", "q.two", "v.one", "v.two", "a.one", "a.two"])
            w.writerows(np.column_stack((np.arange(3), q, v, a)))

        def native(*args):
            subprocess.run(
                [exe, "--joint-effort", project, states, output, *args], check=True
            )
            return np.loadtxt(output, skiprows=1, delimiter=",")[:, 1:]

        drive = native()
        bare = native("--link-side")
        np.testing.assert_allclose(drive - bare, a * [0.2, 0.3], atol=5e-7)
        zero = native("--gravity", "0", "0", "0")
        np.testing.assert_allclose(zero[0], 0, atol=1e-12)
        loaded = native(
            "--link-side", "--point-load", "second", ".63", ".07", "0", ".04"
        )
        local = np.array([0.09, 0, 0.02]) + [0.07, 0, 0.04]
        for mass, values in [(0, bare), (0.63, loaded)]:
            if mass:
                child = ET.SubElement(
                    xml.find(".//body[@name='second']"),
                    "body",
                    name="payload",
                    pos=" ".join(map(str, local)),
                )
                ET.SubElement(
                    child,
                    "inertial",
                    pos="0 0 0",
                    mass=str(mass),
                    diaginertia="1e-9 1e-9 1e-9",
                )
            model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
            d = mujoco.MjData(model)
            answers = []
            for pos, vel, acc in zip(q, v, a):
                d.qpos[:] = pos
                d.qvel[:] = vel
                mujoco.mj_forward(model, d)
                d.qacc[:] = acc
                tau = np.zeros(2)
                mujoco.mj_rne(model, d, 1, tau)
                answers.append(tau)
            np.testing.assert_allclose(values, answers, atol=2e-5, rtol=1e-6)

        def potential(pos):
            d.qpos[:] = pos
            mujoco.mj_kinematics(model, d)
            return 0.63 * 9.81 * d.xpos[model.body("payload").id, 2]

        for k in range(2):
            delta = np.eye(2)[k] * 1e-5
            gradient = (potential(q[0] + delta) - potential(q[0] - delta)) / 2e-5
            np.testing.assert_allclose(loaded[0, k] - bare[0, k], gradient, atol=2e-5)
        record = root / "comparison.numieffort"
        measurements = root / "sensor.csv"
        with measurements.open("w") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "measured_Nm.one"])
            w.writerows(enumerate(loaded[:, 0]))
        save = [
            exe,
            "--save-effort",
            project,
            states,
            record,
            "--measurements",
            measurements,
            "--point-load",
            "second",
            ".63",
            ".07",
            "0",
            ".04",
        ]
        subprocess.run(save, check=True)
        subprocess.run([exe, "--verify-effort", record], check=True)
        original_states = states.read_bytes()
        original_record = record.read_bytes()
        assert json.loads(original_record)["format"] == 1
        with states.open() as f:
            rows = list(csv.reader(f))

        def schedule(values):
            with states.open("w") as f:
                writer = csv.writer(f)
                writer.writerow([*rows[0], "payload_attached"])
                writer.writerows([*row, value] for row, value in zip(rows[1:], values))

        schedule([0, 1, 0])
        options = ["--link-side", "--point-load", "second", ".63", ".07", "0", ".04"]
        np.testing.assert_array_equal(
            native(*options, "--payload-schedule"),
            np.stack([bare[0], loaded[1], bare[2]]),
        )
        subprocess.run(save, check=True)
        subprocess.run([exe, "--verify-effort", record], check=True)
        scheduled_record = record.read_bytes()
        assert json.loads(scheduled_record)["format"] == 2

        def support(values):
            with states.open("w") as f:
                writer = csv.writer(f)
                writer.writerow([*rows[0], "payload_attached", "payload_support_z_N"])
                for row, attached, force in zip(rows[1:], [0, 1, 1], values):
                    writer.writerow([*row, attached, force])

        support([0, 0.8, 1.2])
        expected = loaded.copy()
        expected[0] = bare[0]
        body = model.body("payload").id
        for i, force in [(1, 0.8), (2, 1.2)]:
            d.qpos[:] = q[i]
            mujoco.mj_forward(model, d)
            applied = np.zeros(2)
            mujoco.mj_applyFT(
                model,
                d,
                np.array([0.0, 0.0, force]),
                np.zeros(3),
                d.xpos[body],
                body,
                applied,
            )
            expected[i] -= applied
        np.testing.assert_allclose(
            native(*options, "--payload-schedule"), expected, atol=2e-5
        )
        subprocess.run(save, check=True)
        subprocess.run([exe, "--verify-effort", record], check=True)
        scheduled_record = record.read_bytes()
        assert json.loads(scheduled_record)["format"] == 3
        for invalid in [[0.1, 0, 0], [0, -1, 0]]:
            support(invalid)
            assert subprocess.run(save, stderr=subprocess.PIPE).returncode
            assert record.read_bytes() == scheduled_record
        schedule([0, 0.5, 1])
        previous_output = output.read_bytes()
        assert subprocess.run(
            [
                exe,
                "--joint-effort",
                project,
                states,
                output,
                *options,
                "--payload-schedule",
            ],
            stderr=subprocess.PIPE,
        ).returncode
        assert output.read_bytes() == previous_output
        assert subprocess.run(save, stderr=subprocess.PIPE).returncode
        assert record.read_bytes() == scheduled_record
        # A sample schedule without a declared payload is an input error.
        assert subprocess.run(save[:7], stderr=subprocess.PIPE).returncode
        states.write_bytes(original_states)
        record.write_bytes(original_record)
        intact = record.read_bytes()
        measurements.write_text("time_s,measured_Nm.wrong\n0,1\n1,2\n")
        assert (
            subprocess.run(save, stderr=subprocess.PIPE).returncode
            and record.read_bytes() == intact
        )
        tampered = json.loads(intact)
        result_rows = base64.b64decode(tampered["result"]).decode().splitlines()
        cells = result_rows[1].split(",")
        cells[1] = str(float(cells[1]) + 1)
        result_rows[1] = ",".join(cells)
        tampered["result"] = base64.b64encode(
            ("\n".join(result_rows) + "\n").encode()
        ).decode()
        record.write_text(json.dumps(tampered))
        assert subprocess.run(
            [exe, "--verify-effort", record], stderr=subprocess.PIPE
        ).returncode
        previous = output.read_bytes()
        with states.open("a") as f:
            f.write("0,0,0,0,0,0,0\n")
        failed = subprocess.run(
            [exe, "--joint-effort", project, states, output], stderr=subprocess.PIPE
        )
        assert failed.returncode and output.read_bytes() == previous

        # Two massless connectors rotate/translate a massive off-axis tool.
        # The effort workflow must run without its unrelated display or contact meshes.
        robot = ET.fromstring("""<robot name="fixture">
          <link name="base"><inertial><mass value="2"/><inertia ixx=".2" iyy=".2" izz=".2" ixy="0" ixz="0" iyz="0"/></inertial></link>
          <link name="arm"><inertial><origin xyz=".15 .02 0"/><mass value="1"/><inertia ixx=".02" iyy=".03" izz=".04" ixy="0" ixz="0" iyz="0"/></inertial></link>
          <link name="a"/><link name="b"/>
          <link name="tool"><inertial><origin xyz=".12 .03 -.07" rpy=".02 -.1 .2"/><mass value=".9"/><inertia ixx=".05" iyy=".06" izz=".07" ixy=".006" ixz=".002" iyz="-.001"/></inertial><collision><geometry><mesh filename="missing.stl"/></geometry></collision></link>
          <joint name="one" type="revolute"><parent link="base"/><child link="arm"/><axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="50" velocity="2"/></joint>
          <joint name="ab" type="fixed"><parent link="arm"/><child link="b"/><origin xyz=".1 -.2 .3" rpy=".3 -.6 .1"/></joint>
          <joint name="ba" type="fixed"><parent link="b"/><child link="a"/><origin xyz=".3 -.15 0" rpy="-.3 .4 .1"/></joint>
          <joint name="two" type="revolute"><parent link="a"/><child link="tool"/><origin xyz=".04 0 .2" rpy=".2 .1 .4"/><axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="20" velocity="2"/></joint>
        </robot>""")
        urdf = root / "fixture.urdf"
        urdf.write_bytes(ET.tostring(robot))
        link = robot.find("link[@name='tool']")
        link.remove(link.find("collision"))
        model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
        d = mujoco.MjData(model)
        reference = []
        for pos, velocity, acceleration in zip(q, v, a):
            d.qpos[:], d.qvel[:] = pos, velocity
            mujoco.mj_forward(model, d)
            d.qacc[:] = acceleration
            torque = np.zeros(2)
            mujoco.mj_rne(model, d, 1, torque)
            reference.append(torque)
        states.write_bytes(original_states)
        subprocess.run(
            [exe, "--joint-effort", urdf, states, output, "--link-side"], check=True
        )
        np.testing.assert_allclose(
            np.loadtxt(output, skiprows=1, delimiter=",")[:, 1:], reference, atol=2e-5
        )
        urdf_save = [exe, "--save-effort", urdf, states, record]
        subprocess.run(urdf_save, check=True)
        assert json.loads(record.read_bytes())["format"] == 4
        schedule([0, 1, 0])
        subprocess.run(
            [*urdf_save, "--point-load", "tool", ".5", ".03", "0", "0"], check=True
        )
        support([0, 0.3, 0.7])
        subprocess.run(
            [*urdf_save, "--point-load", "tool", ".5", ".03", "0", "0"], check=True
        )
        urdf.unlink()
        subprocess.run([exe, "--verify-effort", record], check=True)

        # An isolated all-fixed cycle cannot disappear when collapsing connectors.
        for name, parent in [("loop1", "loop2"), ("loop2", "loop1")]:
            ET.SubElement(robot, "link", name=name)
            joint = ET.SubElement(robot, "joint", name="to_" + name, type="fixed")
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=name)
        urdf.write_bytes(ET.tostring(robot))
        states.write_bytes(original_states)
        assert subprocess.run(
            [exe, "--joint-effort", urdf, states, output], stderr=subprocess.PIPE
        ).returncode


if __name__ == "__main__":
    test(sys.argv[1])
    print(
        "Passed zero gravity, potential gradient, reflected rotor separation, loaded and bare MuJoCo parity, sensor and replay checks, tamper rejection and atomic failure."
    )
