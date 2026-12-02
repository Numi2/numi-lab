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
