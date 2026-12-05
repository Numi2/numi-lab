"""Record a one-axis jaw fixture and cross-check its independent contact trace."""

import hashlib
import io
import json
import subprocess
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np
from mujoco import rollout

DT = 0.01


def effort_fixture(name):
    return f"""<mujoco model={quoteattr(name)}>
<option gravity="0 0 0" timestep=".01"/><default><geom condim="1" solref=".02 1" solimp=".98 .98 .001"/></default>
<worldbody><geom name="plate" type="plane" size=".1 .1 .01"/>
<body name="jaw" pos="0 0 .01"><joint name="slide" type="slide" axis="0 0 -1" damping="5"/>
<geom name="pad" type="sphere" size=".01" mass=".03"/></body></worldbody>
<actuator><motor name="squeeze" joint="slide"/></actuator></mujoco>"""


def oracle(xml, control):
    sensor = '<sensor><contact geom1="pad" geom2="plate" data="force" reduce="netforce"/></sensor>'
    model = mujoco.MjModel.from_xml_string(
        xml.replace("</mujoco>", sensor + "</mujoco>")
    )
    _, reaction = rollout.rollout(
        model, mujoco.MjData(model), np.zeros(3), control=control[None, :, None]
    )
    return -reaction[0, :, 2]


def replay(
    cli, folder, xml, control, measured_force=None, actuator="closure", unit="m"
):
    folder.mkdir(parents=True, exist_ok=True)
    fixture, motion, mapping = (
        folder / "fixture.xml",
        folder / "motion.csv",
        folder / "mapping.json",
    )
    base, document = folder / "base.numibench", folder / "Jaw closure.numibench"
    fixture.write_text(xml)
    columns = [np.arange(len(control)) * DT, control]
    column = f"ctrl.{actuator} [{unit}]"
    header = f"time [s],{column}"
    if measured_force is not None:
        if len(measured_force) != len(control) or not np.isfinite(measured_force).all():
            raise ValueError(
                "Each measured contact sample must be finite and synchronized"
            )
        columns.append(measured_force)
        header += ",normal.plate.pad [N]"
    np.savetxt(
        motion,
        np.column_stack(columns),
        delimiter=",",
        comments="",
        fmt="%.11g",
        header=header,
    )

    def run(*args):
        subprocess.run([cli, *args], check=True, stdout=subprocess.DEVNULL)

    run("--make-mechanism", fixture, base)
    run("--suggest-controls", base, motion, mapping)
    config = json.loads(mapping.read_text())
    channel = next(c for c in config["channels"] if c["column"] == column)
    if channel["target"] != "ctrl.0":
        raise ValueError("Unmapped jaw actuator")
    channel["modelUnit"] = unit
    if measured_force is not None:
        observation = next(
            c for c in config["channels"] if c["column"] == "normal.plate.pad [N]"
        )
        if observation["target"] != "pair.0.1":
            raise ValueError("Measured force must map to the plate/pad observation")
    mapping.write_text(json.dumps(config))
    run("--record-controls", base, motion, document, mapping)
    run("--verify-bench", document)
    mechanism = json.loads(document.read_bytes())["mechanism"]
    if (
        mechanism["backend"] == "mujoco"
        or "compatible_stages=0 " not in mechanism["diagnostics"]
    ):
        raise ValueError("Expected the independent native solver")
    trace = mechanism["trace"]
    return np.genfromtxt(io.StringIO(trace), delimiter=",", names=True)[
        "contact_normal_N"
    ], hashlib.sha256(trace.encode()).hexdigest()
