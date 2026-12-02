"""Check that the compact Panda task publishes identical samples across Metal submissions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("project", type=Path, help="compiled Panda tabletop .numiproject")
    args = parser.parse_args()
    executable = args.app.resolve() / "Contents/MacOS/metalrobo_task_rollout"
    project = args.project.resolve()
    scene, = project.glob("*.numi-window.json")
    steps = 370
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        env = {**os.environ, "NUMI_WINDOW_SCENE_CATALOG": str(work / "catalog")}
        reference = {}
        for chunk in (1, 7, 37, steps):
            observations = work / "observations.f32"
            outcomes = work / "outcomes.f32"
            command = [executable, "--scene-file", scene, "--headless", "--steps", str(steps),
                       "--chunk", str(chunk), "--physics-substeps", "4", "--action-clip",
                       project / "tabletop.actions.f32", "--observation-trace", observations,
                       "--outcome-trace", outcomes]
            run = json.loads(subprocess.check_output(command, env=env))
            if run["physics_backend"] != "metal-compact-articulation" or run["failed_environment_steps"]:
                raise RuntimeError(f"Compact Panda rollout failed with chunk size {chunk}")
            for path in (observations, outcomes):
                samples = path.read_bytes()
                if not samples or len(samples) % (steps * 4):
                    raise RuntimeError(f"Incomplete {path.name} with chunk size {chunk}")
                if chunk == 1:
                    reference[path.name] = samples
                if samples != reference[path.name]:
                    raise RuntimeError(f"{path.name} changed with chunk size {chunk}")
                print(chunk, path.name, len(samples), hashlib.sha256(samples).hexdigest())


if __name__ == "__main__":
    main()
