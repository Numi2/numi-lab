"""Pair 21 native Mac UR5e rollouts with the pinned C++ MuJoCo reference."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import struct
import subprocess

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("app", "project", "scene", "oblique", "fast_entry", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)
    env = dict(os.environ, NUMI_WINDOW_SCENE_CATALOG=str(out / "catalog"))
    engine = args.app / "Contents/MacOS/metalrobo_task_rollout"
    scene = args.project / "robot-project.numi-window.json"
    clips = {"oblique": args.oblique, "fast-entry": args.fast_entry}
    def native(clip, extra):
        return json.loads(subprocess.check_output([engine, "--headless", "--scene-file", scene,
                          "--action-clip", clip, "--steps", "200", *extra], env=env))
    rng = random.Random(64178)
    trials = []
    for block in range(21):
        motions = list(clips)
        rng.shuffle(motions)
        for motion in motions:
            clip = clips[motion]
            order = ["numi", "mujoco"]
            rng.shuffle(order)
            pair = dict(motion=motion, block=block, order=order)
            for name in order:
                if name == "numi":
                    run = native(clip, ["--chunk", "200", "--repeats", "2", "--replay-each-repeat"])
                    assert run["physics_backend"] == "cpu-serial-arm" and run["failed_environment_steps"] == 0
                    assert run["physics_substeps"] == 10 and run["steps_per_repeat"] == 200 and run["submission_count"] == 2
                    pair[name] = [1000 * v for v in run["repeat_elapsed_seconds"]]
                else:
                    times = subprocess.check_output([args.reference, args.scene, clip, out / (motion+".ref")])
                    pair[name] = [float(v) for v in times.split()]
                assert len(pair[name]) == 2 and all(v > 0 and math.isfinite(v) for v in pair[name])
            trials.append(pair)
            with (out/"pairs.jsonl").open("a") as log:
                print(json.dumps(pair), file=log)
    summary = {}
    for motion, clip in clips.items():
        directory = out / motion
        directory.mkdir()
        state, drive, forces = [directory / n for n in ("q.tsv", "drive.f32", "floor.tsv")]
        run = native(clip, ["--chunk","1","--state-trace",state,"--drive-effort-trace",drive,
                            "--contact-body","locomotion_ground","--contact-force-trace",forces,
                            "--observation-trace",directory/"step.obs"])
        assert run["failed_environment_steps"] == 0 and run["physics_backend"] == "cpu-serial-arm"
        batched = native(clip, ["--chunk","200","--observation-trace",directory/"batch.obs"])
        assert batched["submission_count"] == 1 and batched["failed_environment_steps"] == 0
        assert (directory/"step.obs").read_bytes() == (directory/"batch.obs").read_bytes()
        reference = [[float(x) for x in row.split()] for row in (out/(motion+".ref")).read_text().splitlines()]
        states = [[float(x) for x in row.split()] for row in state.read_text().splitlines() if not row.startswith("#")]
        drives = list(struct.iter_unpack("<6f", drive.read_bytes()))
        normals = {}
        with forces.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                tick = int(row["tick"])
                assert row["selected_body"] == "locomotion_ground"
                normals[tick] = normals.get(tick,0) + float(row["normal_force_n"])
        assert sorted(normals) == list(range(1,201)) and len(states) == len(reference) == len(drives) == 200
        assert all(q[0] == i+1 for i,q in enumerate(states)) and max(normals.values()) > 200
        qs = [math.degrees(q[j+1]-ref[j+1]) for q,ref in zip(states,reference) for j in range(6)]
        torque = [d[j]-ref[7+j] for d,ref in zip(drives,reference) for j in range(6)]
        force = [normals[i+1]-ref[0] for i,ref in enumerate(reference)]
        rows = [row for row in trials if row["motion"] == motion]
        times = {engine:[median(row[engine][index] for row in rows) for index in (0,1)] for engine in ("numi","mujoco")}
        result = dict(median_ms=times, numi_warm_wins=sum(r["numi"][1] < r["mujoco"][1] for r in rows),
                      peak_joint_deg=max(map(abs,qs)), rms_floor_n=math.sqrt(sum(v*v for v in force)/len(force)),
                      peak_torque_nm=max(map(abs,torque)), peak_numi_floor_n=max(normals.values()),
                      peak_mujoco_floor_n=max(ref[0] for ref in reference), clip_sha256=digest(clip))
        summary[motion] = result
        (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(motion, result, flush=True)
        assert result["peak_joint_deg"] <= .001 and result["rms_floor_n"] <= .001 and result["peak_torque_nm"] <= .005
        assert times["numi"][0] < times["mujoco"][0] and times["numi"][1] < times["mujoco"][1]

if __name__ == "__main__":
    main()
