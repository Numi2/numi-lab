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


def oracle(model, actions, scale, body):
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
            if body in model.geom_bodyid[contact.geom]:
                wrench = np.zeros(6)
                mujoco.mj_contactForce(model, data, index, wrench)
                normal += wrench[0]
        samples.append([normal, *data.qpos, *data.actuator_force])
    return np.asarray(samples)


def record_case(directory, executable, project, env, model, target, ramp, selected_body):
    home = model.key_ctrl[0]
    scale = model.actuator_ctrlrange[:, 1]
    commands = np.vstack([np.tile(home, (22, 1)), np.linspace(home, target, ramp),
                          np.tile(target, (148 - ramp, 1)), np.linspace(target, home, 30)])
    if selected_body != "locomotion_ground":
        commands = np.vstack([np.linspace(home, target, ramp), np.tile(target, (200-ramp, 1))])
    actions = (commands / scale).astype("<f4")
    clip = directory / "actions.f32"
    actions.tofile(clip)
    body = 0 if selected_body == "locomotion_ground" else model.body(selected_body).id
    reference = oracle(model, actions, scale, body)
    np.savetxt(directory / "mujoco.csv", reference, delimiter=",")
    with (directory / "numi.json").open("w") as out:
        subprocess.run([executable, "--headless", "--scene-file", project / "robot-project.numi-window.json",
                        "--steps", "200", "--chunk", "1", "--action-clip", clip,
                        "--state-trace", directory / "state.tsv", "--drive-effort-trace", directory / "drive.f32",
                        "--contact-body", selected_body, "--contact-force-trace", directory / "floor.tsv"],
                       check=True, stdout=out, env=env)
    status = json.loads((directory / "numi.json").read_text())
    if status["failed_environment_steps"] or status["physics_backend"] != "cpu-serial-arm":
        raise RuntimeError(f"Native rollout failed in {directory}")
    states = np.loadtxt(directory / "state.tsv")
    np.testing.assert_array_equal(states[:, 0], np.arange(1, 201))
    efforts = np.fromfile(directory / "drive.f32", dtype="<f4").reshape(200, 6)
    totals = np.zeros(200)
    seen = set()
    with (directory / "floor.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            tick = int(row["tick"])
            if row["selected_body"] != selected_body or not 1 <= tick <= 200:
                raise ValueError(f"Unexpected floor contact row {row}")
            totals[tick - 1] += float(row["normal_force_n"])
            seen.add(tick)
    if len(seen) != len(actions) or max(reference[:, 0]) < (200 if body == 0 else 20):
        raise ValueError(f"Incomplete or unloaded contact-force trace in {directory}")
    angle = np.rad2deg(states[:, 1:7] - reference[:, 1:7])
    error = totals - reference[:, 0]
    return {
        "selected_body": selected_body,
        "actions_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
        "peak_joint_error_deg": float(np.max(np.abs(angle))),
        "rms_selected_force_error_n": float(np.sqrt(np.mean(error * error))),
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
        ("oblique", oblique, 49, (.001, .001, .005)),
        ("reverse-slide", heldout_base + [-.68, -.11, .03, .12, -.54, .16], 58, (.001, .001, .005)),
        ("slow-slide", heldout_base + [.08, -.12, -.06, .12, .18, -.22], 79, (.001, .001, .005)),
        ("fast-entry", heldout_base + [-.06, .13, -.17, .07, -.19, .12], 42, (.001, .001, .005)),
    ]
    cases = [(name,target,ramp,limits,"locomotion_ground") for name,target,ramp,limits in cases]
    cases += [
        ("capsule-self", [-2.8244197,-2.7234716,2.8636631,1.8223834,-2.1212178,-2.5299220],
         110, (.005,.10,.05), "shoulder_link"),
        ("cylinder-self", [.7559189,-1.9164740,.1914836,1.8452666,-2.7060070,-1.7516564],
         110, (.005,.10,.05), "forearm_link"),
    ]
    results = {}
    for name, target, ramp, limits, selected_body in cases:
        directory = output / name
        directory.mkdir()
        result = record_case(directory, app / "Contents/MacOS/metalrobo_task_rollout",
                             project, env, model, target, ramp, selected_body)
        if selected_body == "locomotion_ground":
            result["rms_floor_force_error_n"] = result["rms_selected_force_error_n"]
        results[name] = result
        (output / "conformance.json").write_text(json.dumps(results, indent=2) + "\n")
        print(name, result, flush=True)
        for metric, limit in zip(("peak_joint_error_deg", "rms_selected_force_error_n", "peak_drive_torque_error_nm"), limits):
            if not 0 <= result[metric] <= limit:
                raise RuntimeError(f"{name}: {metric}={result[metric]} exceeds {limit}")


if __name__ == "__main__":
    main()
