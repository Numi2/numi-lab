"""Compare the Numi Lab Mac app and MuJoCo against the INTO-CPS UR5e log.

Supply the bundled executable, a stock Menagerie UR5e .numiproject, the
original space-delimited RTDE recording, and an output directory. Each native
study carries its commands and measured encoder positions.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

SHA = "42ed51e4f41b21a2c4652794a88567fcb157f720cc09d8164441e8a4cf6f03e3"
DATA_URL = "https://raw.githubusercontent.com/INTO-CPS-Association/DTaaS-examples/c58082806fe6a8aca6c9abdeee1c0ca8b721206b/data/flex-cell/input/physical_twin/ur5e_actual.csv"
MODEL_HASHES = {
    "scene.xml": "139e7214aa90da401fa8fb4c78f46e1c57f9b1ad849780d5a379da9d047fc339",
    "ur5e.xml": "2311486b7d013caa5db76d0abe46b5b235642c7baf3b91fbb7dbd93048774fa5",
}
PERIOD = 0.02
JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)


def score(a, b):
    error = a - b
    return dict(
        pooled_rms=float(np.sqrt(np.mean(error**2))),
        joint_rms=np.sqrt(np.mean(error**2, axis=0)).tolist(),
        joint_max=np.abs(error).max(axis=0).tolist(),
    )


def oracle(model_file, commands, substeps):
    model = mujoco.MjModel.from_xml_path(str(model_file))
    model.opt.timestep = PERIOD / substeps
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    pos, eff = [], []
    for cmd in commands:
        data.ctrl[:] = cmd
        mujoco.mj_step(model, data, nstep=substeps)
        pos.append(data.qpos.copy())
        eff.append(data.actuator_force.copy())
    return np.array(pos), np.array(eff)


def run(exe, project, record, out):
    assert mujoco.__version__ == "4.0.1"
    if hashlib.sha256(record.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the original RTDE file from " + DATA_URL)
    for filename, digest in MODEL_HASHES.items():
        if (
            hashlib.sha256(
                (project / "source" / "authored" / filename).read_bytes()
            ).hexdigest()
            != digest
        ):
            raise ValueError(
                "This comparison requires the pinned stock UR5e model: " + filename
            )
    with record.open() as stream:
        rows = list(csv.DictReader(stream, delimiter=" "))

    def channel(kind):
        return np.array([[float(row[f"{kind}_{i}"]) for i in range(6)] for row in rows])

    target, velocity = channel("target_q"), channel("target_qd")
    measured, requested = channel("actual_q"), channel("target_moment")
    time = np.arange(len(rows)) * PERIOD
    clock = np.array([float(row["timestamp"]) for row in rows])
    assert len(rows) == 1196 and np.allclose(clock - clock[0], time, rtol=0, atol=1e-9)
    assert np.max(np.abs(channel("actual_qd")[0])) <= 0.02
    out.mkdir(parents=True, exist_ok=True)
    observed = "encoders.csv"
    write_csv(out / observed, ["time"] + JOINTS, np.column_stack((time, measured)))
    summary = {
        "recording_source": DATA_URL,
        "recording_sha256": SHA,
        "original_model_sha256": MODEL_HASHES,
        "joints": JOINTS,
        "dt": PERIOD,
        "reference_rows": len(rows),
        "mujoco": mujoco.__version__,
    }
    with tempfile.TemporaryDirectory() as temp:
        plant = Path(temp) / "UR5e.numiproject"
        plant.mkdir()
        for file in ["project.json", "robot.actions.f32"]:
            shutil.copyfile(project / file, plant / file)
        shutil.copytree(project / "source" / "authored", plant / "source" / "authored")
        settings = json.loads((plant / "project.json").read_text())
        assert [c["joint"] for c in settings["action_channels"]] == JOINTS
        xml = plant / "source" / "authored" / "ur5e.xml"
        tree = ET.parse(xml)
        key = tree.find(".//keyframe/key[@name='home']")
        assert key is not None
        key.set("qpos", " ".join(map(str, measured[0])))
        key.set("ctrl", " ".join(map(str, target[0])))
        tree.write(xml, encoding="utf-8")
        scene = xml.parent / settings["authored_entry"]
        model = mujoco.MjModel.from_xml_path(str(scene))
        assert model.nu == model.nq == model.nv == 6
        scales = np.array([c["command_scale"] for c in settings["action_channels"]])
        np.testing.assert_allclose(scales, model.actuator_ctrlrange[:, 1], rtol=1e-6)
        kp = model.actuator_gainprm[:, 0]
        kd = -model.actuator_biasprm[:, 2]
        state = mujoco.MjData(model)
        feedforward = []
        for q, qd in zip(target[:-1], velocity[:-1]):
            state.qpos[:] = q
            state.qvel[:] = 0
            mujoco.mj_forward(model, state)
            feedforward.append(q + (state.qfrc_bias + kd * qd) / kp)
        mask = time[1:] > 8
        summary["interval_counts"] = {
            "early": int((~mask).sum()),
            "heldout": int(mask.sum()),
        }
        summary["controls"] = {
            "synchronous_target_vs_encoder": score(
                target[1:][mask], measured[1:][mask]
            ),
            "one_tick_target_vs_encoder": score(target[:-1][mask], measured[1:][mask]),
        }
        for label, command in [
            ("Raw servo", target[:-1]),
            ("Compensated servo", np.asarray(feedforward)),
        ]:
            stem = label.split()[0].lower()
            assert np.all(np.abs(command / scales) <= 1)
            control_file = stem + "-commands.csv"
            write_csv(
                out / control_file,
                ["time"] + JOINTS,
                np.column_stack((time[:-1], command / scales)),
            )
            recipe = {
                "parameter": {"kind": "commandScale", "target": ""},
                "alternatives": [0.995],
                "primary": JOINTS[1],
                "inputs": [
                    dict(
                        target=j,
                        csv=control_file,
                        time="time",
                        signal=j,
                        mode="hold",
                        gain=1,
                    )
                    for j in JOINTS
                ],
                "outputs": [
                    f"{sig}:{j}" for sig in ["q", "drive", "u"] for j in JOINTS
                ],
                "observations": [
                    dict(
                        target="q:" + j,
                        csv=observed,
                        time="time",
                        signal=j,
                        fromTime=8.02,
                    )
                    for j in JOINTS
                ],
            }
            recipe_file = out / (stem + "-recipe.json")
            recipe_file.write_text(json.dumps(recipe, indent=2))
            study = out / (label + ".numistudy")
            subprocess.run(
                [exe, "--configure-study", plant, recipe_file, study], check=True
            )
            subprocess.run([exe, "--verify-study", study], check=True)
            authored = json.loads(study.read_bytes())
            native = authored["runs"][0]
            traces = {s["signal"]["id"]: s["values"] for s in native["signals"]}

            def series(name):
                return np.column_stack([traces[name + ":" + j] for j in JOINTS])

            q, eff = series("q"), series("drive")
            assert (
                authored["version"] == 4 and native["diagnostics"]["terminations"] == 0
            )
            assert native["diagnostics"]["maximumEpisodeSteps"] > len(command)
            np.testing.assert_allclose(
                native["curve"]["time"], time[1:], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(series("u"), command / scales, rtol=0, atol=1e-6)
            assert all(
                len(authored["observations"]["q:" + j]["time"]) == mask.sum()
                for j in JOINTS
            )
            mu, mu_eff = oracle(scene, command, 10)
            finer, _ = oracle(scene, command, 20)
            summary[stem] = dict(
                diagnostics=native["diagnostics"],
                revision=authored["sourceRevision"],
                build=authored["applicationBuild"],
                early_native_rad=score(q[~mask], measured[1:][~mask]),
                native_hardware_rad=score(q[mask], measured[1:][mask]),
                mujoco_hardware_rad=score(mu[mask], measured[1:][mask]),
                native_mujoco_rad=score(q[mask], mu[mask]),
                native_mujoco_drive_Nm=score(eff[mask], mu_eff[mask]),
                mujoco_halfstep_rad=score(mu[mask], finer[mask]),
                native_vs_requested_moment_Nm=score(eff[mask], requested[1:][mask]),
            )
            write_csv(
                out / (stem + "-traces.csv"),
                ["seconds"]
                + [
                    f"{k}_{j}"
                    for k in [
                        "encoder",
                        "target",
                        "numi",
                        "mujoco",
                        "numi_drive_Nm",
                        "mujoco_drive_Nm",
                        "requested_Nm",
                    ]
                    for j in JOINTS
                ],
                np.column_stack(
                    (
                        time[1:],
                        measured[1:],
                        target[1:],
                        q,
                        mu,
                        eff,
                        mu_eff,
                        requested[1:],
                    )
                ),
            )
    base = summary["raw"]["native_hardware_rad"]
    improved = summary["compensated"]["native_hardware_rad"]
    summary["relative_rms_reduction"] = 1 - improved["pooled_rms"] / base["pooled_rms"]
    summary["joints_improved"] = int(
        sum(a < b for a, b in zip(improved["joint_rms"], base["joint_rms"]))
    )
    summary["raw_prediction_pass"] = all(
        max(summary["raw"][k]["joint_rms"]) > 0.02
        for k in ["native_hardware_rad", "mujoco_hardware_rad"]
    )
    summary["controller_prediction_pass"] = (
        summary["relative_rms_reduction"] >= 0.25 and summary["joints_improved"] >= 4
    )
    (out / "Results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "Held-out RMS (rad)",
        base["pooled_rms"],
        improved["pooled_rms"],
        "joints improved",
        summary["joints_improved"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["exe", "project", "record", "out"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.exe.resolve(), a.project.resolve(), a.record.resolve(), a.out.resolve())
