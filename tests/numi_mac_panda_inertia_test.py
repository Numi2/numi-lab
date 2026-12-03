"""Compare the shipped Panda link inertias to independent RNE at untrained poses."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def check(exe, project):
    settings = json.loads((project / "project.json").read_text())
    assert settings["panda_inertia"] == "panda-identified-v1"
    rng = np.random.default_rng(22035)
    maximum = 0
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for kg in (0.0, 0.45, 0.75):
            xml = project / "source/panda.xml"
            if not xml.is_file():
                xml = project / "source/model.xml"
            tree = ET.parse(xml)
            tree.find("compiler").set("meshdir", str((xml.parent / "assets").resolve()))
            node = tree.find(".//body[@name='link4']/inertial")
            center = np.fromstring(node.get("pos"), sep=" ") + [
                0.00705,
                0.00639,
                0.00445,
            ]
            node.set("pos", " ".join(map(str, center)))
            if kg:
                hand = tree.find(".//body[@name='hand']")
                offset = np.fromstring(hand.find("inertial").get("pos"), sep=" ") + [
                    0,
                    0,
                    0.06,
                ]
                load = ET.SubElement(hand, "body", pos=" ".join(map(str, offset)))
                ET.SubElement(
                    load,
                    "inertial",
                    mass=str(kg),
                    pos="0 0 0",
                    diaginertia="1e-11 1e-11 1e-11",
                )
            model = mujoco.MjModel.from_xml_string(
                ET.tostring(tree.getroot(), encoding="unicode")
            )
            joint_names = ["panda_" + model.joint(i).name for i in range(model.njnt)]
            data = mujoco.MjData(model)
            cases = rng.uniform(
                model.jnt_range[:, 0], model.jnt_range[:, 1], size=(120, model.nq)
            )
            velocities = rng.uniform(-1, 1, cases.shape)
            accelerations = rng.uniform(-4, 4, cases.shape)
            velocities[:20] = 0
            accelerations[:20] = 0
            velocities[:, -2:] *= 0.05
            accelerations[:, -2:] *= 0.1
            obs = []
            for q, v, a in zip(cases, velocities, accelerations):
                data.qpos[:] = q
                data.qvel[:] = v
                mujoco.mj_forward(model, data)
                data.qacc[:] = a
                tau = np.empty(model.nv)
                mujoco.mj_rne(model, data, 1, tau)
                obs.append(tau)
            states = folder / "states.csv"
            out = folder / "effort.csv"
            with states.open("w") as f:
                writer = csv.writer(f)
                writer.writerow(
                    ["time_s"]
                    + [s + "." + j for s in ("q", "v", "a") for j in joint_names]
                )
                writer.writerows(
                    np.column_stack(
                        [np.arange(len(cases)), cases, velocities, accelerations]
                    )
                )
            args = [exe, "--joint-effort", project, states, out, "--link-side"]
            if kg:
                args += ["--point-load", "panda_hand", str(kg), "0", "0", ".060"]
            subprocess.run(args, check=True)
            with out.open() as f:
                actual = np.array(
                    [
                        [
                            float(
                                row[
                                    ("force_N." if "finger" in name else "torque_Nm.")
                                    + name
                                ]
                            )
                            for name in joint_names
                        ]
                        for row in csv.DictReader(f)
                    ]
                )
            maximum = max(maximum, float(np.max(np.abs(actual - obs))))
    assert maximum < 1e-4, maximum
    print(
        f"Matched independent RNE at 360 new poses, including three loads. Maximum absolute difference {maximum:.9g} in N·m or N."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    check(args.exe, args.project)
