#!/usr/bin/env python3
"""Find, reproduce and branch a Panda grasp loss using the packaged Mac runtime."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from metalrobo.experiment import Experiment
from metalrobo.replay import branch_replay, record_replay, verify_replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="a fresh Panda .numiproject")
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--worlds", type=int, choices=(128, 512), default=128)
    args = parser.parse_args()
    experiment = Experiment.open(args.project, app=args.app)
    healthy = np.fromfile(experiment.project / "tabletop.actions.f32", dtype="<f4").reshape(370, 9)
    starts_at = 325
    ramp_steps = 8
    minimum_load = 2.0
    worlds = np.broadcast_to(healthy[:, None, :], (370, args.worlds, 9)).copy()
    openings = np.linspace(.018, .030, args.worlds - 1)
    finger_commands = (openings - .035) / .04
    blend = np.minimum(np.arange(1, 371 - starts_at) / ramp_steps, 1)
    worlds[starts_at:, 1:, 7:] += blend[:, None, None] * (
        finger_commands[None, :, None] - worlds[starts_at:, 1:, 7:]
    )
    with tempfile.TemporaryDirectory(prefix="numi-panda-failure-") as temporary:
        work = Path(temporary)
        stream = work / "batch.f32"
        stream.write_bytes(worlds.astype("<f4", copy=False).tobytes())
        outcomes = work / "outcomes.f32"
        result = experiment.run(steps=370, environments=args.worlds, chunk=370, action_stream=stream,
                                outcome_trace=outcomes)
        if result.stats["failed_environment_steps"] or result.stats["task_graph"] != "resident":
            raise RuntimeError("The GPU batch did not accept every control")
        channels = result.stats["outcome_trace_channels"]
        scores = np.fromfile(outcomes, dtype="<f4").reshape(370, args.worlds, len(channels))
        grasp = scores[:, :, channels.index("grasp_reward")]
        if np.min(grasp[starts_at - 5:, 0]) < .039:
            raise RuntimeError("The unchanged world did not maintain its loaded grasp")
        failing = [
            index for index in range(1, args.worlds)
            if np.min(grasp[starts_at - 5:starts_at, index]) >= .039 and
            np.max(grasp[-5:, index]) < .001 and
            scores[-1, index, channels.index("lift_reward")] < .01
        ]
        if not failing:
            raise RuntimeError("The tested jaw commands did not produce a sustained grasp loss")
        lane = failing[0]
        clip = work / "failure.f32"
        clip.write_bytes(worlds[:, lane, :].tobytes())
        batch_state = work / "batch-state.tsv"
        batch = experiment.run(steps=370, environments=args.worlds, chunk=1, action_stream=stream,
                               state_trace=batch_state, state_trace_environment=lane)
        if batch.stats["failed_environment_steps"]:
            raise RuntimeError("The selected world did not complete its traced batch")
        force = work / "forces.tsv"
        solo_state = work / "solo.tsv"
        experiment.run(steps=370, action_clip=clip, contact_body="pick_object",
                       contact_force_trace=force, state_trace=solo_state)
        if batch_state.read_bytes().splitlines()[1:] != solo_state.read_bytes().splitlines()[1:]:
            raise RuntimeError("The selected batched world differed from single-world replay")
        loads = np.zeros((370, 2))
        with force.open(newline="") as source:
            for row in csv.DictReader(source, delimiter="\t"):
                jaw = row["other_body"]
                if jaw in ("panda_leftfinger", "panda_rightfinger"):
                    loads[int(row["tick"]) - 1, int(jaw == "panda_rightfinger")] += float(row["normal_force_n"])
        states = np.loadtxt(solo_state)
        if np.min(loads[starts_at - 5:starts_at]) < minimum_load or states[-1, 12] > states[starts_at - 1, 12] - .02:
            raise RuntimeError("The selected world lacks a supported hold followed by a drop")
        lost = np.flatnonzero(np.min(loads[starts_at:], axis=1) < minimum_load)
        if not len(lost):
            raise RuntimeError("No force-confirmed loss of bilateral load")
        control = int(lost[0]) + starts_at + 1
        original = record_replay(
            experiment, "grasp-loss", clip, label="Loss of bilateral grasp", failure_control=control,
            contact_body="pick_object", drive_effort=True,
        )
        verify_replay(experiment, "grasp-loss")
        tail = work / "branch.f32"
        tail.write_bytes(healthy[control:].tobytes())
        branch = branch_replay(
            experiment, "grasp-loss", "restore-grip", tail, after_control=control,
            label="Restore the original jaw targets",
        )
        verify_replay(experiment, "restore-grip")
        branch_states = np.loadtxt(branch / "state.tsv")
        if branch_states[-1, 12] <= states[-1, 12] + .02:
            raise RuntimeError("The recorded branch did not retain the cube above the failed result")
    print(json.dumps({
        "worlds": args.worlds, "failed_task_worlds": len(failing),
        "selected_world": lane, "first_force_confirmed_loss_control": control,
        "left_jaw_n": loads[control - 1, 0], "right_jaw_n": loads[control - 1, 1],
        "target_finger_m": openings[lane - 1], "failure_final_cube_z_m": states[-1, 12],
        "branch_final_cube_z_m": branch_states[-1, 12],
        "world_replay": str(original), "branch": str(branch),
    }, indent=2))


if __name__ == "__main__":
    main()
