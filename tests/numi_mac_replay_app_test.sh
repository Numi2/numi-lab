#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf '%s\n' 'Usage: tests/numi_mac_replay_app_test.sh "/path/to/Numi Lab.app"' >&2
    exit 2
fi

app=$(CDPATH= cd "$1" && pwd -P)
repo=$(CDPATH= cd "$(dirname "$0")/.." && pwd -P)
rollout="$app/Contents/MacOS/metalrobo_task_rollout"
compiler="$app/Contents/Helpers/metalrobo_numi_window_catalog_compile"
work=$(mktemp -d "${TMPDIR:-/tmp}/numi-replay-app.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM

project="$work/Bench Pendulum.numiproject"
export NUMI_WINDOW_SCENE_CATALOG="$work/catalog"
"$compiler" --urdf "$repo/assets/window/bench-pendulum.urdf" --output "$project" \
    --metallib "$app/Contents/Resources/MetalRobo.metallib"
recorded=$("$rollout" --record-replay "$project" "Recorded from the app" 15)
"$rollout" --verify-replay "$project" "$recorded" --strict
branch=$("$rollout" --branch-replay "$project" "$recorded" 15 1 0.2)
"$rollout" --verify-replay "$project" "$branch" --strict
python3 - "$project/Replays" "$recorded" "$branch" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

replays = Path(sys.argv[1])
parent, branch = (replays / name for name in sys.argv[2:])
lineage = json.loads((branch / "run.json").read_text())["parent"]
assert lineage == {
    "id": parent.name,
    "after_control": 15,
    "run_sha256": hashlib.sha256((parent / "run.json").read_bytes()).hexdigest(),
}
actions = (parent / "actions.f32").read_bytes()
changed = (branch / "actions.f32").read_bytes()
assert len(actions) == len(changed)
assert actions[:60] == changed[:60] and actions[60:] != changed[60:]
trace = branch / "state.tsv"
rows = trace.read_text().splitlines()
assert rows[5].split("\t")[0] == "5"
fields = rows[5].split("\t")
fields[1] = "999"
rows[5] = "\t".join(fields)
trace.write_text("\n".join(rows) + "\n")
manifest = branch / "run.json"
record = json.loads(manifest.read_text())
record["evidence"]["state.tsv"] = hashlib.sha256(trace.read_bytes()).hexdigest()
manifest.write_text(json.dumps(record))
PY
if "$rollout" --verify-replay "$project" "$branch" >"$work/mismatch.log" 2>&1; then
    printf '%s\n' "Verified a modified physical trace." >&2
    exit 1
fi
grep -q 'Replay differs at control 5 in state.tsv' "$work/mismatch.log"
printf '%s\n' "Numi Mac replay recorded, verified, saved a branch, and reported a changed control."

# A saturated vertical servo must transmit its capped load to a static floor.
cat > "$work/press.xml" <<'XML'
<mujoco model="Vertical press">
  <compiler angle="radian"/>
  <option timestep=".002" integrator="implicitfast"/>
  <worldbody>
    <geom type="plane" size="1 1 .02"/>
    <body name="slider" pos="0 0 .2">
      <joint name="slide" type="slide" axis="0 0 1" range="-1 1"/>
      <geom type="sphere" size=".05" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="press" joint="slide" kp="500" kv="18" ctrlrange="-1 1" forcerange="-30 30"/>
  </actuator>
  <keyframe><key name="start" qpos="0" ctrl="-.5"/></keyframe>
</mujoco>
XML
press="$work/Press.numiproject"
"$compiler" --mjcf "$work/press.xml" --effort 0 --output "$press" --metallib "$app/Contents/Resources/MetalRobo.metallib"
"$rollout" --headless --scene-file "$press/robot-project.numi-window.json" --steps 90 --chunk 1 \
    --drive-effort-trace "$work/drive.f32" --contact-trace "$work/force.tsv" > "$work/status.json"
python3 - "$work" <<'PY'
import array
import json
from pathlib import Path
import statistics
import sys
root = Path(sys.argv[1])
assert json.loads((root / "status.json").read_text())["failed_environment_steps"] == 0
effort = array.array("f")
effort.frombytes((root / "drive.f32").read_bytes())
assert len(effort) == 90 and all(abs(x + 30) < .001 for x in effort[-30:])
rows = (root / "force.tsv").read_text().splitlines()[1:]
normal = [float(row.split("\t")[2]) for row in rows[-30:]]
assert abs(statistics.mean(normal) - (30 + 9.81)) < .5, normal
PY
