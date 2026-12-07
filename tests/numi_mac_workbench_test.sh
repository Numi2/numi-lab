#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf '%s\n' 'Usage: tests/numi_mac_workbench_test.sh "/path/to/Numi Lab.app"' >&2
    exit 2
fi
app=$(CDPATH= cd "$1" && pwd -P)
repo=$(CDPATH= cd "$(dirname "$0")/.." && pwd -P)
rollout="$app/Contents/MacOS/metalrobo_task_rollout"
compiler="$app/Contents/Helpers/metalrobo_numi_window_catalog_compile"
library="$app/Contents/Resources/MetalRobo.metallib"
test -s "$app/Contents/Resources/resident_articulated_world.metallib"
work=$(mktemp -d "${TMPDIR:-/tmp}/numi-workbench.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM

# The workbench Python API declares Python 3.10 or newer.
python=${NUMI_MAC_TEST_PYTHON:-python3}
if ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    if [ -n "${NUMI_MAC_TEST_PYTHON:-}" ]; then
        echo 'NUMI_MAC_TEST_PYTHON must select Python 3.10 or newer.' >&2
        exit 1
    fi
    cat > "$work/find-python.cmake" <<'CMAKE'
cmake_minimum_required(VERSION 3.28)
find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)
file(WRITE "${CMAKE_CURRENT_LIST_DIR}/python-path" "${Python3_EXECUTABLE}")
CMAKE
    cmake -P "$work/find-python.cmake"
    python=$(cat "$work/python-path")
fi

if [ -x "$app/Contents/Helpers/numi-panda-cloth" ]; then
    "$python" "$repo/tests/numi_mac_cloth_storage_test.py" "$app"
    "$python" "$repo/tests/numi_mac_towel_peaks_test.py" "$app"
fi

source="$repo/assets/window/bench-pendulum.urdf"
"$compiler" --urdf "$source" --output "$work/Experiment.numiproject" --metallib "$library"
mv "$work/Experiment.numiproject" "$work/Moved Experiment.numiproject"
moved="$work/Moved Experiment.numiproject"
"$compiler" --urdf "$moved/source/model.urdf" --gravity 0 --effort 0 \
    --output "$work/Control.numiproject" --metallib "$library"
"$compiler" --urdf "$moved/source/model.urdf" --gravity 0 \
    --output "$work/Zero Gravity.numiproject" --metallib "$library"
for trial in original repeat control zero-gravity; do
    project="$moved"
    if [ "$trial" = control ]; then project="$work/Control.numiproject"; fi
    if [ "$trial" = zero-gravity ]; then project="$work/Zero Gravity.numiproject"; fi
    "$rollout" --scene-file "$project/robot-project.numi-window.json" --headless \
        --steps 100 --state-trace "$work/$trial.tsv" --contact-trace "$work/$trial.contacts" \
        > "$work/$trial.json"
done
cmp "$work/original.tsv" "$work/repeat.tsv"
"$python" - "$work" <<'PY'
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
project = folder / "Moved Experiment.numiproject"
for visual in (project / "visual").glob("*.mrvpack"):
    assert str(folder).encode() not in visual.read_bytes(), visual
positions = {}
for name in ("original", "repeat", "control", "zero-gravity"):
    stats = json.loads((folder / f"{name}.json").read_text())
    assert stats["failed_environment_steps"] == 0, stats
    assert stats["physics_backend"] == "metal-general", stats
    rows = (folder / f"{name}.tsv").read_text().splitlines()[1:]
    assert len(rows) == 100
    positions[name] = [float(row.split()[1]) for row in rows]
    peak = max(map(abs, positions[name]))
    assert peak < 1e-7 if name == "control" else peak > 0.2, (name, peak)
assert max(abs(a - b) for a, b in zip(positions["original"], positions["zero-gravity"])) > 0.15
PY

for fixture in channels contact; do
    "$compiler" --mjcf "$repo/tests/fixtures/workbench_mjcf_$fixture.xml" --effort 0 \
        --output "$work/$fixture.numiproject" --metallib "$library"
done
sed '/<geom name="pedestal_sphere"/i\
      <joint name="pedestal_hinge"/>\
' "$repo/tests/fixtures/workbench_mjcf_contact.xml" > "$work/moving-parent.xml"
"$compiler" --mjcf "$work/moving-parent.xml" --effort 0 \
    --output "$work/moving-parent.numiproject" --metallib "$library"
PYTHONPATH="$repo/python/metalrobo" "$python" - "$work" "$rollout" "$library" <<'PY'
import csv
import hashlib
from pathlib import Path
import struct
import subprocess
import sys

# The experiment wrapper is standard-library-only. Load it independently of
# the optional installed scientific stack when checking the packaged app.
from experiment import Experiment

work, rollout, library = map(Path, sys.argv[1:])

def open_experiment(fixture):
    return Experiment(work / f"{fixture}.numiproject", rollout=rollout, metallib=library)

def final_q(result, count):
    assert result.stats["failed_environment_steps"] == 0, result.stats
    return list(map(float, result.state_trace.read_text().splitlines()[-1].split()[1:count + 1]))

motors = open_experiment("channels")
first = motors.run(steps=4, actions=[(1, 0)], state_trace=work / "first.tsv")
second = motors.run(steps=4, actions=[(0, 1)], state_trace=work / "second.tsv")
alpha, beta = final_q(first, 2)
assert abs(alpha) < 1e-7 and abs(beta - 0.328) < 1e-5, (alpha, beta)
alpha, beta = final_q(second, 2)
assert abs(alpha - 0.328) < 1e-5 and abs(beta) < 1e-7, (alpha, beta)
assert first.action_clip == struct.pack("<2f", 1, 0)
assert first.stats["action_clip_sha256"] == hashlib.sha256(first.action_clip).hexdigest()
assert first.stats["action_clip_sha256"] != second.stats["action_clip_sha256"]
assert "action_clip" not in first.stats
saved_clip = work / "saved.f32"
saved_clip.write_bytes(first.action_clip)
replay = motors.run(steps=4, action_clip=saved_clip, state_trace=work / "replayed.tsv")
assert first.state_trace.read_bytes() == replay.state_trace.read_bytes()
assert first.stats["action_clip_sha256"] == replay.stats["action_clip_sha256"]

contact = open_experiment("contact").run(steps=20,
    state_trace=work / "contact.tsv", contact_trace=work / "force.tsv")
travel, = final_q(contact, 1)
assert abs(travel + 0.05) < 1e-4, travel
with contact.contact_trace.open() as stream:
    row = list(csv.DictReader(stream, delimiter="\t"))[-1]
assert row["active_contacts"] == "1", row
assert abs(float(row["peak_normal_force_n"]) - 9.81) < 0.2, row
assert {row["body_a"], row["body_b"]} == {"mover", "pedestal"}, row

moving_parent = open_experiment("moving-parent").run(steps=20,
    state_trace=work / "moving.tsv", contact_trace=work / "moving-force.tsv")
hinge, travel = final_q(moving_parent, 2)
assert abs(hinge) < 1e-7 and abs(travel + 0.5) < 1e-5, (hinge, travel)
assert moving_parent.stats["maximum_active_contacts"] == 0, moving_parent.stats

command = [
    rollout, "--headless", "--scene-file", open_experiment("contact").scene,
    "--metallib", library, "--steps", "20", "--contact-trace", work / "selected.tsv",
    "--contact-body",
]
subprocess.run([*command, "mover"], check=True, capture_output=True)
assert (work / "selected.tsv").read_bytes() == contact.contact_trace.read_bytes()
subprocess.run([*command, "numi_mjcf_world"], check=True, capture_output=True)
with (work / "selected.tsv").open() as stream:
    row = list(csv.DictReader(stream, delimiter="\t"))[-1]
assert row["active_contacts"] == "0" and float(row["peak_normal_force_n"]) == 0, row
unknown = subprocess.run([*command, "unknown"], capture_output=True, text=True)
assert unknown.returncode != 0 and "not present in the model" in unknown.stderr, unknown

vectors = {}
for body, other in (("mover", "pedestal"), ("pedestal", "mover"), ("numi_mjcf_world", "")):
    path = work / f"{body}.forces.tsv"
    result = open_experiment("contact").run(steps=20, contact_body=body, contact_force_trace=path)
    assert result.contact_force_trace == path and result.stats["failed_environment_steps"] == 0
    with path.open() as stream:
        samples = list(csv.DictReader(stream, delimiter="\t"))
    assert {int(row["tick"]) for row in samples} == set(range(1, 21))
    sample = samples[-1]
    assert sample["selected_body"] == body and sample["other_body"] == other, sample
    vectors[body] = [float(sample[f"world_force_{axis}_n"]) for axis in "xyz"]
    assert abs(float(sample["normal_force_n"]) - (9.81 if other else 0)) < 0.2, sample
assert all(abs(force) < 1e-6 for force in vectors["mover"][:2])
assert abs(vectors["mover"][2] - 9.81) < 0.2, vectors
assert vectors["mover"] == [-force for force in vectors["pedestal"]], vectors
assert vectors["numi_mjcf_world"] == [0, 0, 0], vectors
PY
for model in floating four_bar; do
    "$compiler" --mjcf "$repo/tests/fixtures/workbench_$model.xml" \
        --output "$work/$model.numiproject" --metallib "$library"
    "$rollout" --scene-file "$work/$model.numiproject/robot-project.numi-window.json" \
        --headless --steps 200 --state-trace "$work/$model.tsv" >"$work/$model.json"
done
"$compiler" --mjcf "$work/floating.numiproject/source/model.xml" \
    --output "$work/reimported.numiproject" --metallib "$library"
cmp "$work/floating.numiproject/robot.worldpack" "$work/reimported.numiproject/robot.worldpack"
sed 's/<joint name="parallel_cranks" joint1="output" joint2="input"\/>/<connect body1="coupler" body2="follower" anchor="0.55 0.3 0.25"\/>/' \
    "$repo/tests/fixtures/workbench_four_bar.xml" >"$work/cartesian.xml"
if "$compiler" --mjcf "$work/cartesian.xml" --output "$work/unsupported.numiproject" \
    --metallib "$library" 2>"$work/cartesian.log"; then
    printf '%s\n' 'An unsupported Cartesian equality was accepted.' >&2
    exit 1
fi
grep -qi 'connect' "$work/cartesian.log"
"$python" - "$work" <<'PY_TEST'
import json
import math
from pathlib import Path
import sys

work = Path(sys.argv[1])
for model in ("floating", "four_bar"):
    report = json.loads((work / f"{model}.json").read_text())
    assert report["failed_environment_steps"] == 0, report
    rows = [list(map(float, row.split())) for row in (work / f"{model}.tsv").read_text().splitlines()[1:]]
    assert len(rows) == 200
    if model == "floating":
        first = rows[0]
        diagonal = .03 / math.sqrt(2)
        assert abs(first[1] - (.25 + diagonal)) < 1e-6, first
        assert abs(first[2] - (.1 + diagonal)) < 1e-6, first
        assert abs(first[3] - (.77 - 9.81 * .005**2 * 10)) < 1e-6, first
        assert abs(first[6] - math.sin(math.pi / 8)) < 1e-6, first
        assert abs(first[7] - math.cos(math.pi / 8)) < 1e-6, first
        assert max(abs(row[8]) for row in rows) > .01
    else:
        assert max(abs(row[1]) for row in rows) > .15
        for _, crank, coupler, follower, *_ in rows:
            hinge_a = complex(-.3 * math.sin(crank), .3 * math.cos(crank))
            hinge_a += .55 * complex(math.cos(crank + coupler), math.sin(crank + coupler))
            hinge_b = complex(.55 - .3 * math.sin(follower), .3 * math.cos(follower))
            assert abs(hinge_a - hinge_b) < .001
PY_TEST
printf '%s\n' 'Numi Mac workbench passed relocation, motor routing, force, replay, floating base, and four-bar closure.'
