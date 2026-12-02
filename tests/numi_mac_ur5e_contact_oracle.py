"""Compare the native Mac rollout with MuJoCo on the stock Menagerie UR5e floor scene.

Usage: python numi_mac_ur5e_contact_oracle.py "/path/Numi Lab.app" /path/to/scene.xml output
Requires numpy and mujoco 4.0.1. The output directory must be new.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

import mujoco
import numpy as np


def oracle(model, actions, scale):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    samples = []
    for action in actions:
        data.ctrl[:] = action * scale
        for _ in range(10):
            mujoco.mj_step(model, data)
        normal = 0.0
        for index, contact in enumerate(data.contact):
            if 0 in model.geom_bodyid[contact.geom]:
                wrench = np.zeros(6)
                mujoco.mj_contactForce(model, data, index, wrench)
                normal += wrench[0]
        samples.append([normal, *data.qpos, *data.actuator_force])
    return np.asarray(samples)


def record_case(directory, executable, project, env, model, target, ramp):
    home = model.key_ctrl[0]
    scale = model.actuator_ctrlrange[:, 1]
    commands = np.vstack([np.tile(home, (22, 1)), np.linspace(home, target, ramp),
                          np.tile(target, (148 - ramp, 1)), np.linspace(target, home, 30)])
    actions = (commands / scale).astype("<f4")
    clip = directory / "actions.f32"
    actions.tofile(clip)
    reference = oracle(model, actions, scale)
    np.savetxt(directory / "mujoco.csv", reference, delimiter=",")
    with (directory / "numi.json").open("w") as out:
        subprocess.run([executable, "--headless", "--scene-file", project / "robot-project.numi-window.json",
                        "--steps", "200", "--chunk", "1", "--action-clip", clip,
                        "--state-trace", directory / "state.tsv", "--drive-effort-trace", directory / "drive.f32",
                        "--contact-body", "locomotion_ground", "--contact-force-trace", directory / "floor.tsv"],
                       check=True, stdout=out, env=env)
    status = json.loads((directory / "numi.json").read_text())
    if status["failed_environment_steps"] or status["physics_backend"] != "metal-general":
        raise RuntimeError(f"Native rollout failed in {directory}")
    states = np.loadtxt(directory / "state.tsv")
    np.testing.assert_array_equal(states[:, 0], np.arange(1, 201))
    efforts = np.fromfile(directory / "drive.f32", dtype="<f4").reshape(200, 6)
    totals = np.zeros(200)
    seen = set()
    with (directory / "floor.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            tick = int(row["tick"])
            if row["selected_body"] != "locomotion_ground" or not 1 <= tick <= 200:
                raise ValueError(f"Unexpected floor contact row {row}")
            totals[tick - 1] += float(row["normal_force_n"])
            seen.add(tick)
    if len(seen) != len(actions) or max(reference[:, 0]) < 200:
        raise ValueError(f"Incomplete or unloaded floor-force trace in {directory}")
    angle = np.rad2deg(states[:, 1:7] - reference[:, 1:7])
    error = totals - reference[:, 0]
    return {
        "actions_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
        "peak_joint_error_deg": float(np.max(np.abs(angle))),
        "rms_floor_force_error_n": float(np.sqrt(np.mean(error * error))),
        "peak_drive_torque_error_nm": float(np.max(np.abs(efforts - reference[:, 7:]))),
        "numi_settled_n": float(np.mean(totals[130:160])),
        "mujoco_settled_n": float(np.mean(reference[130:160, 0])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("app", "scene", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    app, scene, output = (p.resolve() for p in (args.app, args.scene, args.output))
    model = mujoco.MjModel.from_xml_path(str(scene))
    if mujoco.mj_versionString() != "4.0.1" or model.nv != 6 or model.opt.timestep != 0.002:
        raise ValueError("This oracle requires the 2 ms stock UR5e and MuJoCo 4.0.1")
    output.mkdir(parents=True)
    project = output / "UR5e.numiproject"
    env = dict(os.environ, NUMI_WINDOW_SCENE_CATALOG=str(output / "catalog"))
    subprocess.run([app / "Contents/Helpers/metalrobo_numi_window_catalog_compile", "--mjcf", scene,
                    "--output", project, "--metallib", app / "Contents/Resources/MetalRobo.metallib"],
                   check=True, env=env)
    base = np.array([-1.5708000916302205, 1.922424273237586, 1.8461914210915567,
                     -2.1542424743264914, -1.5708000916302205, 0.0])
    oblique = base + [.48, .12, .18, -.18, .32, 0]
    # The original oblique clip was rounded to float32 at authoring.
    scale = model.actuator_ctrlrange[:, 1]
    heldout_base = (oblique / scale).astype("<f4") * scale
    cases = [
        ("oblique", oblique, 49, (.02, .2, .5)),
        ("reverse-slide", heldout_base + [-.68, -.11, .03, .12, -.54, .16], 58, (.02, .2, .5)),
        ("slow-slide", heldout_base + [.08, -.12, -.06, .12, .18, -.22], 79, (.02, .2, .5)),
        ("fast-entry", heldout_base + [-.06, .13, -.17, .07, -.19, .12], 42, (.3, 3.0, 20.0)),
    ]
    results = {}
    for name, target, ramp, limits in cases:
        directory = output / name
        directory.mkdir()
        result = record_case(directory, app / "Contents/MacOS/metalrobo_task_rollout",
                             project, env, model, target, ramp)
        results[name] = result
        (output / "conformance.json").write_text(json.dumps(results, indent=2) + "\n")
        print(name, result, flush=True)
        for metric, limit in zip(("peak_joint_error_deg", "rms_floor_force_error_n", "peak_drive_torque_error_nm"), limits):
            if not 0 <= result[metric] <= limit:
                raise RuntimeError(f"{name}: {metric}={result[metric]} exceeds {limit}")


if __name__ == "__main__":
    main()
