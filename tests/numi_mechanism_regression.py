"""Continuous trajectories from original XML, exact applied controls and solver work."""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("helper", type=Path)
parser.add_argument("--models", type=Path)
parser.add_argument("--report", type=Path)
parser.add_argument("--prove-independence", action="store_true",
                    help="Interpose forbidden constraint calls in a development helper on macOS")
args = parser.parse_args()
helper = args.helper.resolve()
manifest = json.loads((Path(__file__).resolve().parents[1] /
                       "examples/mechanisms/models.json").read_text())
assert mj.__version__ == "4.1.0"


def call(*arguments):
    return subprocess.run([helper, *map(str, arguments)], check=True, text=True,
                          capture_output=True).stdout


def model_xml(name):
    row = manifest[name]
    data = ((args.models / (name + ".xml")).read_bytes() if args.models
            else urllib.request.urlopen(row["url"], timeout=30).read())
    assert hashlib.sha256(data).hexdigest() == row["sha256"]
    return data


def work(log):
    return {k: float(v) for k, v in re.findall(r"(\w+)=([\d.eE+-]+)", log)}


def reference(xml, controls):
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    if model.nkey:
        mj.mj_resetDataKeyframe(model, data, 0)
    rows = []
    for step in range(len(controls) + 1):
        mj.mj_forward(model, data)
        normal = 0.0
        for j in range(data.ncon):
            force = np.empty(6)
            mj.mj_contactForce(model, data, j, force)
            normal += force[0]
        rows.append(np.r_[data.time, data.qpos, data.qvel, normal, data.ncon])
        if step < len(controls):
            data.ctrl[:] = controls[step]
            mj.mj_step(model, data)
    return np.array(rows)


def errors(trace, ref, nq):
    delta = trace - ref
    return dict(root_m=float(np.linalg.norm(delta[:, 1:4], axis=1).max()),
                q=float(abs(delta[:, 1:1+nq]).max()),
                velocity=float(abs(delta[:, 1+nq:-2]).max()),
                force_N=float(abs(delta[:, -2]).max()),
                contact_count_mismatches=int(np.count_nonzero(delta[:, -1])))


report = {}
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    packed = root / "model.mjb"
    trace = root / "trace.csv"
    controls_file = root / "control.f64"
    xml = root / "ant.xml"
    xml.write_bytes(model_xml("ant"))
    ant = mj.MjModel.from_xml_path(str(xml))
    if args.prove_independence:
        trap = root / "constraint-trap.dylib"
        subprocess.run(["clang", "-dynamiclib", Path(__file__).with_name("numi_constraint_call_trap.c"),
                        "-undefined", "dynamic_lookup", "-o", trap], check=True)
        trap_env = dict(os.environ, DYLD_INSERT_LIBRARIES=str(trap))
    for drive, perturb in ((0.30, False), (0.23, False), (0.37, False), (0.19, False), (0.34, False), (0.30, True)):
        if perturb:
            tree = ET.parse(xml)
            pose = ant.qpos0.copy()
            pose[7] += 1e-12
            keys = tree.getroot().find("keyframe")
            if keys is None:
                keys = ET.SubElement(tree.getroot(), "keyframe")
            keys.insert(0, ET.Element("key", qpos=" ".join(format(x, ".17g") for x in pose)))
            tree.write(xml)
        call("--compile-mechanism", xml, packed)
        log = call("--run-mechanism", packed, trace, "active-set", 1000, drive, 0, 1,
                   "--controls-out", controls_file)
        controls = np.fromfile(controls_file, dtype="<f8").reshape(1000, ant.nu)
        ref = reference(xml, controls)
        err = errors(np.loadtxt(trace, delimiter=",", skiprows=1), ref, ant.nq)
        print(drive, perturb, err, flush=True)
        usage = work(log)
        assert usage["unilateral_stages"] > 0 and usage["compatible_stages"] == usage["legacy_fallbacks"] == 0
        assert err["root_m"] <= .001 and err["q"] < 1e-7 and err["velocity"] < 1e-6
        assert err["force_N"] < 1e-5 and err["contact_count_mismatches"] == 0
        report[f"ant_{drive}_{perturb}"] = dict(errors=err, work=usage)
        for mode in ("active-set", "projected"):
            timing = work(call("--time-mechanism", packed, trace, mode, 1000, drive, 0, 1))
            np.testing.assert_allclose(np.loadtxt(trace, delimiter=",", skiprows=1),
                                       ref[-1], rtol=0, atol=1e-7)
            assert timing["unilateral_stages"] and timing["compatible_stages"] == 0
        if args.prove_independence:
            def guarded(mode):
                return subprocess.run([helper, "--run-mechanism", packed, trace, mode, "1000",
                                       str(drive), "0", "1"], env=trap_env, capture_output=True)
            control = guarded("projected-v3")
            assert control.returncode == 86, (control.returncode, control.stderr, control.stdout)
            candidate = guarded("active-set")
            assert candidate.returncode == 0, candidate.stderr
        if drive == .30 and not perturb:
            samples = {key: [] for key in ("active-set", "active-set-v3", "mujoco")}
            for i in range(12):
                for key in (list(samples) if i % 2 else reversed(samples)):
                    result = work(call("--time-mechanism", packed, trace, key, 1000, drive, 0, 1))
                    if i:
                        samples[key].append(result["step_ms"])
            medians = {k: statistics.median(values) for k, values in samples.items()}
            report["ant_step_ms"] = medians
            # Strict parity is measured on the release host. CI shares its CPU.
            assert medians["active-set"] <= 1.15 * medians["active-set-v3"], medians
            assert medians["active-set"] <= 1.05 * medians["mujoco"], medians
            call("--run-mechanism", packed, trace, "active-set-v3", 1000, drive, 0, 1)
            original = errors(np.loadtxt(trace, delimiter=",", skiprows=1), ref, ant.nq)
            report["independent_active_set"] = original
            assert original["root_m"] > 1., original
    # Change the pair material, separation margin and the orientation of the
    # original ground. Also exercise an excluded body pair and a contact override.
    for variant in ("inclined", "excluded", "override"):
        tree = ET.fromstring(model_xml("ant"))
        plane = next(g for g in tree.iter("geom") if g.get("type") == "plane")
        plane.set("quat", "0.99995 0.01 0 0")
        plane.set("gap", ".004")
        plane.set("margin", ".002")
        if variant == "excluded":
            contact = tree.find("contact")
            if contact is None:
                contact = ET.SubElement(tree, "contact")
            ET.SubElement(contact, "exclude", body1="world", body2="torso")
        if variant == "override":
            option = tree.find("option")
            if option is None:
                option = ET.SubElement(tree, "option")
            flags = option.find("flag")
            if flags is None:
                flags = ET.SubElement(option, "flag")
            flags.set("override", "enable")
        ET.ElementTree(tree).write(xml)
        call("--compile-mechanism", xml, packed)
        call("--run-mechanism", packed, trace, "active-set", 100, .26, 0, 1,
             "--controls-out", controls_file)
        controls = np.fromfile(controls_file, dtype="<f8").reshape(100, ant.nu)
        ref = reference(xml, controls)
        assert np.max(ref[:, -1]) > 0
        err = errors(np.loadtxt(trace, delimiter=",", skiprows=1), ref, ant.nq)
        assert err["contact_count_mismatches"] == 0 and err["force_N"] < 1e-5, err
        assert err["q"] < 1e-7 and err["velocity"] < 1e-6, err
        report["plane_" + variant] = err
    xml = root / "car.xml"
    xml.write_bytes(model_xml("car"))
    call("--compile-mechanism", xml, packed)
    samples = {backend: [] for backend in ("projected", "mujoco", "projected-v1")}
    for block in range(8):
        for backend in (list(samples) if block % 2 else reversed(samples)):
            usage = work(call("--time-mechanism", packed, trace, backend, 100, .08, 0, 1))
            if backend == "projected":
                assert usage["max_iterations"] <= 12 and usage["legacy_fallbacks"] == 0
                assert usage["active_set_stages"] and usage["compatible_stages"] == 0
            if block:
                samples[backend].append(usage["step_ms"])
    med = {k: statistics.median(v) for k, v in samples.items()}
    print("Car 100-step median integration times (ms)", med)
    assert med["projected"] < 2 * med["mujoco"], med
    assert med["projected-v1"] > 2 * med["mujoco"], med
    report["car_step_ms"] = med
if args.report:
    args.report.write_text(json.dumps(report, indent=2) + "\n")
