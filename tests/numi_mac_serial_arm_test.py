"""Exercise the Mac app's serial solver against an analytically soluble arm."""
import array
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

app = Path(sys.argv[1]).resolve() / "Contents"
library = app / "Resources/MetalRobo.metallib"
with tempfile.TemporaryDirectory() as scratch:
    root = Path(scratch)
    xml = ET.Element("mujoco", model="Six coaxial hinges")
    ET.SubElement(xml, "compiler", angle="radian")
    ET.SubElement(xml, "option", timestep="0.002")
    parent = ET.SubElement(ET.SubElement(xml, "worldbody"), "body", name="base")
    ET.SubElement(parent, "inertial", pos="0 0 0", mass="1", diaginertia=".01 .01 .01")
    for i in range(6):
        parent = ET.SubElement(parent, "body", name=f"link{i}", pos="0 0 .1")
        ET.SubElement(parent, "inertial", pos="0 0 0", mass="1", diaginertia=".01 .01 .01")
        ET.SubElement(parent, "joint", name=f"joint{i}", axis="0 0 1", range="-3 3")
        ET.SubElement(parent, "geom", type="sphere", size=".02", contype="0", conaffinity="0")
    motors = ET.SubElement(xml, "actuator")
    for i in reversed(range(6)):
        ET.SubElement(motors, "motor", name=f"motor{i}", joint=f"joint{i}", ctrlrange="-1 1")
    source = root / "model.xml"
    ET.ElementTree(xml).write(source)
    project = root / "Arm.numiproject"
    subprocess.run([app / "Helpers/metalrobo_numi_window_catalog_compile", "--mjcf", source,
                    "--output", project, "--metallib", library], check=True, stdout=subprocess.DEVNULL)
    clip = root / "clip.f32"
    clip.write_bytes(array.array("f", [.1, 0, 0, 0, 0, 0]*2).tobytes())
    common = [app / "MacOS/metalrobo_task_rollout", "--headless", "--scene-file",
              next(project.glob("*.numi-window.json")), "--action-clip", clip, "--chunk", "1", "--metallib", library]
    state, obs = root / "state.tsv", root / "obs.f32"
    def run(*args):
        return json.loads(subprocess.check_output([*common, *args], text=True))
    result = run("--steps", "2", "--state-trace", state, "--observation-trace", obs)
    assert result["physics_backend"] == "cpu-serial-arm" and result["failed_environment_steps"] == 0
    position = [float(x) for x in state.read_text().splitlines()[1].split()[1:7]]
    # The last body receives torque +0.1 and its parent receives -0.1.
    # In relative coordinates the last hinge accelerates at +20 rad/s².
    assert max(abs(x-y) for x,y in zip(position, [0, 0, 0, 0, -.0022, .0044])) < 1e-7
    observed = array.array("f")
    observed.frombytes(obs.read_bytes())
    # Actor observations precede the action and use the reversed motor order.
    assert list(observed[:6]) == [0]*6
    assert max(abs(x-y) for x,y in zip(observed[6:], [.4, -.2, 0, 0, 0, 0])) < 1e-6
    assert run("--steps", "2", "--metal-effort")["physics_backend"] == "metal-general"
    assert run("--steps", "2", "--envs", "2")["physics_backend"] == "metal-general"
    # Run a small forward/reverse torque pulse and coast through the old
    # 1,000-tick horizon. A reset would return both rotors to their start.
    (root / "pulse.csv").write_text("time,torque\n0,0.02\n0.1,-0.02\n0.2,0\n21,0\n")
    recipe = root / "pulse.json"
    recipe.write_text(json.dumps({
        "parameter": {"kind": "commandScale", "target": ""},
        "alternatives": [0.5], "primary": "joint5", "outputs": ["q:joint5"],
        "inputs": [dict(target="joint5", csv="pulse.csv", time="time", signal="torque", mode="hold")],
    }))
    record = root / "coasting.numistudy"
    exe = app / "MacOS/metalrobo_task_rollout"
    subprocess.run([exe, "--configure-study", project, recipe, record], check=True)
    study = json.loads(record.read_bytes())
    assert study["version"] == 4
    for variant in study["runs"]:
        values = variant["curve"]["value"]
        diagnostics = variant["diagnostics"]
        assert len(values) == 1051 and diagnostics["maximumEpisodeSteps"] > len(values)
        assert diagnostics["terminations"] == 0 and abs(values[998]) > 0.001
        assert max(abs(v - values[998]) for v in values[999:]) < 1e-5
    subprocess.run([exe, "--verify-study", record], check=True)
print("Verified serial-arm inertia, effort mapping, observation timing, continuous long studies and Metal fallback.")
