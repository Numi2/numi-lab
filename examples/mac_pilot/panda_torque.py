"""Score Numi's native inverse dynamics against NAD's physical Panda joint torque sensors.

Use the pinned data/franka/lift_hold directory as --data, a cooked stock
Panda.numiproject as --project and a separate --output directory.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REVISION = "88838bce278e381a830a71af83e27dfbb1dac414"
ARM = [f"panda_joint{i}" for i in range(1, 8)]
JOINTS = ARM + ["panda_finger_joint1", "panda_finger_joint2"]
MASSES = [200, 300, 400, 500, 600]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_table(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_log(path):
    with path.open() as f:
        data = list(csv.DictReader(f))

    def table(prefix):
        return np.asarray(
            [[float(row[f"{prefix}{i}"]) for i in range(1, 8)] for row in data]
        )

    t = np.array([float(row["timestamp"]) for row in data])
    aperture = np.array([float(row["gripper_width"]) for row in data])
    q = table("pos")
    v = table("vel")
    observed = table("tau")
    if (
        not np.isfinite(np.column_stack((t, q, v, observed, aperture))).all()
        or not (np.diff(t) > 0).all()
    ):
        raise ValueError(f"Invalid measurements in {path}")
    # Width switches instantaneously in these recordings. Use exclusively
    # constant-width windows; the released signal cannot provide jaw kinetics.
    speed = np.abs(v).max(axis=1)
    hold = []
    state = []
    times = []
    obs = []
    gaps = []
    for i, now in enumerate(t):
        if now - t[0] < 0.2 or t[-1] - now < 0.2:
            continue
        window = slice(
            np.searchsorted(t, now - 0.2), np.searchsorted(t, now + 0.2, side="right")
        )
        if np.ptp(aperture[window]) != 0:
            continue
        still = speed[window].max() < 0.03
        if not still and speed[i] < 0.10:
            continue
        fit = slice(
            np.searchsorted(t, now - 0.048),
            np.searchsorted(t, now + 0.048, side="right"),
        )
        tc = t[fit] - t[fit].mean()
        if len(tc) < 3:
            continue
        accel = tc @ v[fit] / (tc @ tc)
        jaw = [0.04 * aperture[i]] * 2
        vel = np.r_[v[i], 0.0, 0.0]
        acc = np.r_[accel, 0.0, 0.0]
        if still:
            vel[:] = 0
            acc[:] = 0
        state.append(np.r_[q[i], jaw, vel, acc])
        times.append(now)
        obs.append(observed[i])
        hold.append(still)
        gaps.append(aperture[i])
    if sum(hold) < 10 or sum(not b for b in hold) < 10:
        raise ValueError("Insufficient motion or hold in " + str(path))
    return (
        np.array(times),
        np.array(state),
        np.array(obs),
        np.array(hold),
        np.array(gaps),
    )


def stock_xml(project):
    # A direct model import retains the authored bytes under model.xml.
    path = project / "source/panda.xml"
    return path if path.is_file() else project / "source/model.xml"


def oracle(project, mass, link4_offset=None):
    xml = stock_xml(project)
    tree = ET.parse(xml)
    if link4_offset is not None:
        node = tree.find(".//body[@name='link4']/inertial")
        center = np.fromstring(node.get("pos"), sep=" ") + link4_offset
        node.set("pos", " ".join(map(str, center)))
    hand = tree.find(".//body[@name='hand']")
    center = np.fromstring(hand.find("inertial").get("pos"), sep=" ") + np.array(
        [0, 0, 0.060]
    )
    if mass:
        attached = ET.SubElement(
            hand, "body", name="comparison_payload", pos=" ".join(map(str, center))
        )
        ET.SubElement(
            attached,
            "inertial",
            pos="0 0 0",
            mass=str(mass),
            diaginertia="1e-10 1e-10 1e-10",
        )
    # Asset path resolution belongs to the original model directory.
    tree.find("compiler").set("meshdir", str((xml.parent / "assets").resolve()))
    model = mujoco.MjModel.from_xml_string(
        ET.tostring(tree.getroot(), encoding="unicode")
    )
    expected = [n.removeprefix("panda_") for n in JOINTS]
    if [model.joint(i).name for i in range(model.njnt)] != expected:
        raise ValueError("Unexpected reference model joint order")
    return model


def matched_project(exe, project, out):
    """Import the reference rigid bodies, frames, COMs and tensors for prescribed motion."""
    source = stock_xml(project)
    if (
        digest(source)
        != "c047a49f3c770ff2393e2a74f7e0fbd9d99080a305407254f8ff53ac053cde3b"
    ):
        raise ValueError(
            "Expected the stock Panda Menagerie XML for the rigid-link comparison."
        )
    original = ET.parse(source)
    reference_model = mujoco.MjModel.from_xml_path(str(source))
    xml = ET.Element("mujoco", model="Panda Menagerie rigid links")
    ET.SubElement(xml, "compiler", angle="radian")
    ET.SubElement(xml, "option", integrator="implicitfast", timestep=".002")
    scene = ET.SubElement(xml, "worldbody")
    drives = ET.SubElement(xml, "actuator")

    def body(old, parent):
        node = ET.SubElement(
            parent,
            "body",
            {k: v for k, v in old.attrib.items() if k in ["pos", "quat"]},
            name="panda_" + old.get("name"),
        )
        node.append(old.find("inertial"))
        joint = old.find("joint")
        if joint is not None:
            ident = "panda_" + joint.get("name")
            ref = reference_model.joint(joint.get("name"))
            jaw = ref.type[0] == mujoco.mjtJoint.mjJNT_SLIDE
            ET.SubElement(
                node,
                "joint",
                name=ident,
                type="slide" if jaw else "hinge",
                axis=" ".join(map(str, ref.axis)),
                range=" ".join(map(str, ref.range)),
            )
            # The import requires one servo per scalar joint. Prescribed inverse dynamics never calls it.
            ET.SubElement(
                drives,
                "position",
                name="drive_" + ident,
                joint=ident,
                kp="20",
                kv="1",
                ctrlrange="-4 4",
                forcerange="-100 100",
            )
        ET.SubElement(
            node, "geom", type="sphere", size=".005", contype="0", conaffinity="0"
        )
        for child in old.findall("body"):
            body(child, node)

    body(original.find("worldbody/body"), scene)
    home = original.find("keyframe/key").get("qpos")
    ET.SubElement(
        ET.SubElement(xml, "keyframe"), "key", name="home", qpos=home, ctrl=home
    )
    source_xml = out / "Panda rigid links.xml"
    ET.ElementTree(xml).write(source_xml)
    target = out / "Menagerie rigid links.numiproject"
    # Cook a new project for every evaluation; the importer requires an empty destination.
    if target.exists():
        raise ValueError("Choose a fresh output directory for the comparison.")
    contents = exe.parents[1]
    subprocess.run(
        [
            contents / "Helpers/metalrobo_numi_window_catalog_compile",
            "--mjcf",
            source_xml,
            "--output",
            target,
            "--metallib",
            contents / "Resources/MetalRobo.metallib",
        ],
        check=True,
    )
    return target


def reference(model, state, support_z=None):
    d = mujoco.MjData(model)
    out = []
    for index, row in enumerate(state):
        d.qpos[:], d.qvel[:], acc = np.split(row, 3)
        mujoco.mj_forward(model, d)
        d.qacc[:] = acc
        tau = np.zeros(model.nv)
        mujoco.mj_rne(model, d, 1, tau)
        if support_z is not None and support_z[index] != 0:
            point = model.body("comparison_payload").id
            external = np.zeros(model.nv)
            mujoco.mj_applyFT(
                model,
                d,
                np.array([0.0, 0.0, support_z[index]]),
                np.zeros(3),
                d.xpos[point],
                point,
                external,
            )
            tau -= external
        out.append(tau[:7])
    return np.asarray(out)


def tabletop_clearance(path, model, times, state):
    """Estimate load transfer from kinematics; there is no independent contact label."""
    with path.open() as f:
        raw = list(csv.DictReader(f))
    t = np.array([float(row["timestamp"]) for row in raw])
    jaw = np.array([float(row["gripper_width"]) for row in raw])
    edges = np.flatnonzero(np.diff(jaw) != 0) + 1
    if len(edges) != 2 or list(jaw[[0, *edges]]) != [1.0, 0.3, 1.0]:
        raise ValueError(f"Expected one close and one open event in {path}")
    data = mujoco.MjData(model)
    hand = model.body("hand").id
    local = model.body_ipos[hand] + [0, 0, 0.060]

    def height(arm):
        data.qpos[:7] = arm
        mujoco.mj_kinematics(model, data)
        return (data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ local)[2]

    anchors = []
    for edge in edges:
        rows = np.flatnonzero(np.abs(t - t[edge]) < 0.1)
        anchors.append(
            np.median(
                [height([float(raw[i][f"pos{j}"]) for j in range(1, 8)]) for i in rows]
            )
        )
    # The arm can return to a slightly different height. Anchor each end at
    # its own jaw transition; the intervening lift is about 0.36 m high.
    above_table = np.array([height(q[:7]) for q in state]) - np.interp(
        times, t[edges], anchors
    )
    return above_table


def native(exe, project, input_table, output, mass, schedule=False):
    args = [exe, "--joint-effort", project, input_table, output, "--link-side"]
    if mass:
        args.extend(["--point-load", "panda_hand", str(mass), "0", "0", ".060"])
    if schedule:
        args.append("--payload-schedule")
    subprocess.run(args, check=True)
    with output.open() as f:
        table = list(csv.DictReader(f))
    return np.array([[float(row["torque_Nm." + j]) for j in ARM] for row in table])


def aggregate(records, condition, model):
    mse = []
    bias = []
    count = 0
    peak = 0
    for rec in records:
        mask = rec["mask"][condition]
        if not mask.any():
            continue
        e = (rec[model] - rec["observed"])[mask]
        mse.append((e**2).mean(axis=0))
        bias.append(e.mean(axis=0))
        count += len(e)
        peak = max(peak, float(np.max(np.abs(e))))
    if not mse:
        return None
    ms = np.mean(mse, axis=0)
    return dict(
        trials=len(mse),
        samples=count,
        rms_Nm=float(np.sqrt(ms.mean())),
        joint_rms_Nm=np.sqrt(ms).tolist(),
        joint_bias_Nm=np.mean(bias, axis=0).tolist(),
        peak_Nm=peak,
    )


def main(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    project = args.project.resolve()
    exe = args.exe.resolve()
    files = sorted(args.data.glob("*/*.csv"))
    if {p.parent.name for p in files} != {"train", "test"} or len(files) != 35:
        raise ValueError("Expected the pinned 35 lift_hold trials")
    manifest = Path(__file__).with_name("panda_torque_inputs.sha256")
    expected = {
        name: sha
        for sha, name in (line.split() for line in manifest.read_text().splitlines())
    }
    actual = {str(path.relative_to(args.data)): digest(path) for path in files}
    if actual != expected:
        raise ValueError("Recording hashes differ from the pinned NAD snapshot.")
    profile = json.loads((project / "project.json").read_text()).get(
        "panda_inertia", "fer-v1"
    )
    identified_models = {}
    bare_reference = oracle(project, 0) if args.tabletop_payload else None
    scheduled_parity = 0.0
    score_models = ["bare", "loaded", "adjusted", "matched", "mujoco"]
    if args.tabletop_payload:
        score_models += [
            "scheduled",
            "mujoco_scheduled",
            "supported",
            "mujoco_supported",
        ]
    identified_max_error = 0.0
    matched = matched_project(exe, project, out)
    reserved = {
        max(
            (
                f
                for f in files
                if f.parent.name == "train" and f.name.startswith(str(m) + "_")
            ),
            key=lambda x: x.name,
        )
        for m in MASSES
    }
    sets = {k: [] for k in ["calibration", "test", "replication"]}
    inputs = {}
    outputs = {}
    models = {}
    for path in files:
        weight = int(path.stem.split("_")[0])
        mass = weight / 1000
        group = (
            "replication"
            if path in reserved
            else ("test" if path.parent.name == "test" else "calibration")
        )
        # Evaluate calibration, declared test and replication using one frozen implementation.
        key = str(path.relative_to(args.data))
        inputs[key] = digest(path)
        folder = out / group / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        t, state, observed, held, jaw = read_log(path)
        if weight not in models:
            models[weight] = oracle(project, mass)
            if profile == "panda-identified-v1":
                identified_models[weight] = oracle(
                    project, mass, np.array([0.00705, 0.00639, 0.00445])
                )
        entry = folder / "states.csv"
        csv_table(
            entry,
            ["time_s"] + [s + "." + j for s in ["q", "v", "a"] for j in JOINTS],
            np.column_stack((t, state)),
        )
        bare = native(exe, project, entry, folder / "bare.csv", 0)
        loaded = native(exe, project, entry, folder / "loaded.csv", mass)
        same = native(exe, matched, entry, folder / "matched.csv", mass)
        mu = reference(models[weight], state)
        if weight in identified_models:
            check = reference(identified_models[weight], state)
            identified_max_error = max(
                identified_max_error, float(np.max(np.abs(check - loaded)))
            )
        csv_table(
            folder / "sensors.csv",
            ["time_s", "hold", "gripper_width"] + ["measured_Nm." + j for j in ARM],
            np.column_stack((t, held, jaw, observed)),
        )
        csv_table(
            folder / "mujoco.csv",
            ["time_s"] + ["torque_Nm." + j for j in ARM],
            np.column_stack((t, mu)),
        )
        record = dict(
            trial=key,
            weight_g=weight,
            held=held,
            observed=observed,
            zero=np.zeros_like(bare),
            bare=bare,
            loaded=loaded,
            matched=same,
            mujoco=mu,
            mask=dict(
                hold=held,
                moving=~held,
                hold_narrow=held & (jaw == 0.3),
                hold_open=held & (jaw == 1),
            ),
        )
        if args.tabletop_payload:
            clearance = tabletop_clearance(path, bare_reference, t, state)
            closed = jaw == 0.3
            attached = closed & (clearance > 0.003)
            scheduled_input = folder / "tabletop-states.csv"
            csv_table(
                scheduled_input,
                ["time_s"]
                + [s + "." + j for s in ["q", "v", "a"] for j in JOINTS]
                + ["payload_attached"],
                np.column_stack((t, state, attached)),
            )
            predicted = native(
                exe, project, scheduled_input, folder / "scheduled.csv", mass, True
            )
            matched_scheduled = native(
                exe,
                matched,
                scheduled_input,
                folder / "matched-scheduled.csv",
                mass,
                True,
            )
            expected = mu.copy()
            if (~attached).any():
                expected[~attached] = reference(bare_reference, state[~attached])
            scheduled_parity = max(
                scheduled_parity, float(np.max(abs(matched_scheduled - expected)))
            )
            np.testing.assert_array_equal(
                predicted, np.where(attached[:, None], loaded, bare)
            )
            # Keep the grasped mass and its inertia even while the table supports its weight.
            support_z = (
                -bare_reference.opt.gravity[2]
                * mass
                * closed
                * np.clip(1 - clearance / 0.003, 0, 1)
            )
            support_input = folder / "support-states.csv"
            csv_table(
                support_input,
                ["time_s"]
                + [s + "." + j for s in ["q", "v", "a"] for j in JOINTS]
                + ["payload_attached", "payload_support_z_N"],
                np.column_stack((t, state, closed, support_z)),
            )
            support_native = native(
                exe, project, support_input, folder / "supported.csv", mass, True
            )
            support_matched = native(
                exe,
                matched,
                support_input,
                folder / "matched-supported.csv",
                mass,
                True,
            )
            support_mu = mu.copy()
            support_mu[~closed] = expected[~closed]
            supported_rows = support_z > 0
            support_mu[supported_rows] = reference(
                models[weight], state[supported_rows], support_z[supported_rows]
            )
            scheduled_parity = max(
                scheduled_parity, float(np.max(abs(support_matched - support_mu)))
            )
            outputs[group + "/" + path.stem + "/supported"] = digest(
                folder / "supported.csv"
            )
            record.update(
                scheduled=predicted,
                mujoco_scheduled=expected,
                supported=support_native,
                mujoco_supported=support_mu,
            )
            record["mask"].update(
                hold_carried=held & attached, hold_released=held & ~attached
            )
            outputs[group + "/" + path.stem + "/scheduled"] = digest(
                folder / "scheduled.csv"
            )
        sets[group].append(record)
        outputs[group + "/" + path.stem] = digest(folder / "loaded.csv")
        outputs[group + "/" + path.stem + "/matched"] = digest(folder / "matched.csv")
    calibration = sets["calibration"]
    offsets = np.median(
        [
            np.median((r["observed"] - r["loaded"])[r["held"]], axis=0)
            for r in calibration
        ],
        axis=0,
    )
    groups = {}
    for key, records in sets.items():
        for r in records:
            r["adjusted"] = r["loaded"] + offsets
        groups[key] = {
            phase: {
                model: aggregate(records, phase, model)
                for model in ["zero", *score_models]
            }
            for phase in records[0]["mask"]
        }
    report = dict(
        effort_definition="rigid link-side joint effort",
        dataset_revision=REVISION,
        shipping_inertia=profile,
        identified_solver_max_error_Nm=identified_max_error
        if identified_models
        else None,
        mujoco_version=mujoco.__version__,
        reference_xml_sha256=digest(stock_xml(project)),
        model_sha256=digest(project / "tabletop.worldpack"),
        matched_model_sha256=digest(matched / "robot.worldpack"),
        maximum_matched_solver_difference_Nm=max(
            float(np.max(np.abs(r["matched"] - r["mujoco"])))
            for records in sets.values()
            for r in records
        ),
        scheduled_matched_max_error_Nm=scheduled_parity
        if args.tabletop_payload
        else None,
        payload_schedule="jaw closed and hand point >3 mm above transition height"
        if args.tabletop_payload
        else None,
        support_model="closed grasp; upward force mg times clip(1 - clearance / 3 mm, 0, 1)"
        if args.tabletop_payload
        else None,
        joints=ARM,
        calibration_offsets_Nm=offsets.tolist(),
        groups=groups,
        input_sha256=inputs,
        native_output_sha256=outputs,
        trial_scores={
            r["trial"]: {
                mode: {model: aggregate([r], mode, model) for model in score_models}
                for mode in ["hold", "moving"]
            }
            for recs in sets.values()
            for r in recs
        },
    )
    h = groups["test"]["hold"]
    report["predictions"] = dict(
        beats_zero_by_30pct=h["loaded"]["rms_Nm"] <= 0.7 * h["zero"]["rms_Nm"],
        load_improves_over_bare=h["loaded"]["rms_Nm"] < h["bare"]["rms_Nm"],
        below_3_Nm=h["loaded"]["rms_Nm"] <= 3,
        offsets_improve_by_10pct=h["adjusted"]["rms_Nm"] <= 0.9 * h["loaded"]["rms_Nm"],
    )
    (out / "Results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if (
        max(
            identified_max_error,
            scheduled_parity,
            report["maximum_matched_solver_difference_Nm"],
        )
        > 1e-4
    ):
        raise ValueError(
            "Native and MuJoCo rigid-link effort differ above the solver parity tolerance."
        )
    for group in groups:
        for stage in ["hold", "moving"]:
            print(
                group,
                stage,
                {k: round(x["rms_Nm"], 4) for k, x in groups[group][stage].items()},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["exe", "project", "data", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--tabletop-payload",
        action="store_true",
        help="Also score kinematically inferred payload attachment (Mac build 23+).",
    )
    main(parser.parse_args())
