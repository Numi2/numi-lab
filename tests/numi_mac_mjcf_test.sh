#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf '%s\n' 'Usage: tests/numi_mac_mjcf_test.sh /path/to/catalog-compiler' >&2
    exit 2
fi
compiler=$1
repo=$(CDPATH= cd "$(dirname "$0")/.." && pwd -P)
source="$repo/tests/fixtures/workbench_pendulum.xml"
work=$(mktemp -d "${TMPDIR:-/tmp}/numi-mjcf.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM

"$compiler" --mjcf "$source" --output "$work/Original.numiproject"
mv "$work/Original.numiproject" "$work/Moved Project.numiproject"
moved="$work/Moved Project.numiproject"
cmp "$source" "$moved/source/model.xml"
"$compiler" --mjcf "$moved/source/model.xml" --gravity 0 --effort 0 \
    --output "$work/Control.numiproject"
"$compiler" --mjcf "$repo/tests/fixtures/workbench_mjcf_channels.xml" \
    --output "$work/Channels.numiproject"

python3 - "$work" "$repo/tests/fixtures/workbench_mjcf_channels.xml" <<'PY'
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

folder = Path(sys.argv[1])
moved = folder / "Moved Project.numiproject"
settings = json.loads((moved / "project.json").read_text())
assert settings["source_format"] == "mjcf" and settings["gravity"] == 8.75
control = json.loads((folder / "Control.numiproject" / "project.json").read_text())
assert control["gravity"] == 0 and control["effort"] == 0
channels = json.loads((folder / "Channels.numiproject/project.json").read_text())["action_channels"]
assert [(channel["source_motor"], channel["joint"]) for channel in channels] == [
    ("motor_beta", "beta"), ("motor_alpha", "alpha"),
]
args = json.loads((moved / "robot-project.numi-window.json").read_text())["arguments"]
assert args[args.index("--physics-substeps") + 1] == "10"
robot = ElementTree.parse(moved / "source/model.urdf")
joint = robot.find("./joint[@name='pivot']")
assert joint is not None and joint.attrib["type"] == "revolute"
assert abs(float(joint.find("origin").attrib["xyz"].split()[2]) - 0.8) < 1e-12
assert abs(float(joint.find("origin").attrib["rpy"].split()[2]) - 0.7853981633974483) < 1e-10
assert abs(float(joint.find("limit").attrib["upper"]) - 2.530727415391778) < 1e-12
assert float(joint.find("limit").attrib["effort"]) == 12
assert len(robot.findall("./link[@name='stand']/collision")) == 1
assert len(robot.findall("./link[@name='stand']/visual")) == 4
assert robot.find("./transmission/joint").attrib["name"] == "pivot"
for visual in (moved / "visual").glob("*.mrvpack"):
    assert str(folder).encode() not in visual.read_bytes(), visual

source = (moved / "source/model.xml").read_text()
assets = folder / "assets"
assets.mkdir()
(assets / "tetra.obj").write_text(
    "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 1 4 3\n"
)
(folder / "mesh.xml").write_text(
    source.replace('angle="degree"', 'angle="degree" meshdir="assets"')
    .replace("<worldbody>", '<asset><mesh file="tetra.obj"/></asset><worldbody>')
    .replace('<body name="stand">', '<body name="stand"><geom mesh="tetra" contype="0" conaffinity="0"/>')
)
(assets / "tetra-material.obj").write_bytes(
    b"# retained comment about mtllib\n\t mtllib\tunused.mtl\n \tusemtl example\n"
    + (assets / "tetra.obj").read_bytes()
)
plain_xml = (folder / "mesh.xml").read_text()
(folder / "material-library.xml").write_text(plain_xml.replace("tetra", "tetra-material"))
servo_xml = Path(sys.argv[2]).with_name("workbench_mjcf_servo.xml").read_text()
(folder / "servo-mesh.xml").write_text(
    servo_xml.replace("<worldbody>", '<asset><mesh name="tetra" file="assets/tetra-material.obj"/></asset><worldbody>')
    .replace('<joint name="hinge"', '<geom type="mesh" mesh="tetra" group="2" contype="0" conaffinity="0" density="0"/><joint name="hinge"')
)
cases = {
    "doctype": '<!DOCTYPE mujoco [<!ENTITY unrelated "ignored">]>\n' + source,
    "include": source.replace("<worldbody>", '<include file="other.xml"/><worldbody>'),
    "free": source.replace('<joint name="pivot"', '<freejoint/><joint name="pivot"'),
    "two-joints": source.replace('<joint name="pivot"', '<joint name="second"/><joint name="pivot"'),
    "timestep": source.replace('timestep="0.002"', 'timestep="0.003"'),
    "asymmetric": source.replace('ctrlrange="-6 6"', 'ctrlrange="-5 6"'),
    "unknown-joint": source.replace('joint="pivot"', 'joint="missing"'),
}
for name, xml in cases.items():
    (folder / f"{name}.xml").write_text(xml)
(folder / "duplicate-motor.xml").write_text(
    Path(sys.argv[2]).read_text().replace('name="motor_alpha"', 'name="motor_beta"')
)
PY

reject() {
    if "$compiler" --mjcf "$work/$1.xml" --output "$work/$1.numiproject" > "$work/$1.log" 2>&1; then
        printf 'Unexpectedly accepted %s\n' "$1" >&2
        exit 1
    fi
    grep -F -- "$2" "$work/$1.log"
}
"$compiler" --mjcf "$work/mesh.xml" --output "$work/Mesh.numiproject"
reject material-library 'Use embedded GLB materials or URDF colors'
"$compiler" --mjcf "$work/servo-mesh.xml" --output "$work/Servo mesh.numiproject"
python3 - "$work" <<'PY_CHECK'
from pathlib import Path
import sys
root = Path(sys.argv[1])
raw = (root / "assets/tetra-material.obj").read_bytes()
source = root / "Servo mesh.numiproject/source"
assert (source / "authored/assets/tetra-material.obj").read_bytes() == raw
visuals = list((source / "meshes").glob("visual-*.obj"))
expected = b"".join(line for line in raw.splitlines(keepends=True)
                    if line.split()[:1] not in ([b"mtllib"], [b"usemtl"]))
assert any(path.read_bytes() == expected for path in visuals)
PY_CHECK
"$compiler" --mjcf "$work/Mesh.numiproject/source/model.xml" --output "$work/Recooked Mesh.numiproject"
for pack in worldpack taskpack actuators sensors reality; do
    cmp "$work/Mesh.numiproject/robot.$pack" "$work/Recooked Mesh.numiproject/robot.$pack"
done
reject doctype 'without an XML document type'
reject include 'Expected a file inside the model directory'
reject free 'Use a freejoint on the sole top-level body'
reject two-joints 'Expected one <joint>'
reject timestep 'must divide the 20 ms control period'
reject asymmetric 'symmetric, enforced motor ctrlrange'
reject unknown-joint 'unknown joint'
reject duplicate-motor 'Motor names must be nonempty and unique'
printf '%s\n' 'Numi Mac MJCF passed translation, relocation, settings, and rejection checks.'
servo="$work/Servo.numiproject"
"$compiler" --mjcf "$repo/tests/fixtures/workbench_mjcf_servo.xml" --output "$servo"
"$compiler" --mjcf "$servo/source/model.xml" --output "$work/Rebuilt Servo.numiproject"
cmp "$servo/robot.worldpack" "$work/Rebuilt Servo.numiproject/robot.worldpack"
python3 - "$servo" <<'PY'
import array
import json
from pathlib import Path
import sys
project = Path(sys.argv[1])
channel, = json.loads((project / "project.json").read_text())["action_channels"]
assert (channel["command_unit"], channel["command_scale"], channel["maximum_effort"]) == ("rad", 2, 20)
assert channel["drive_coordinate"] == 0
control = array.array("f")
control.frombytes((project / "robot.actions.f32").read_bytes())
assert len(control) == 200 and abs(control[0] - .2) < 1e-6
PY
printf 'time_s,q.hinge,v.hinge,a.hinge\n0,0,0,0\n1,0,0,2\n' > "$work/states.csv"
"$compiler" --joint-effort "$servo" "$work/states.csv" "$work/drive.csv"
"$compiler" --joint-effort "$servo" "$work/states.csv" "$work/links.csv" --link-side
python3 - "$work" <<'PY'
import csv
import math
import pathlib
import sys
work = pathlib.Path(sys.argv[1])
def hinge(name):
    with (work / name).open() as stream:
        return [float(row["torque_Nm.hinge"]) for row in csv.DictReader(stream)]
drive, links = hinge("drive.csv"), hinge("links.csv")
assert len(drive) == len(links) == 2
assert abs(drive[0] - links[0]) < 1e-9
assert math.isclose(drive[1] - links[1], .2, abs_tol=1e-6)
PY
