# Panda Tabletop

Open **File → Open Robot or Project** in Numi Lab and select `panda.xml` or
`scene.xml` from the pinned [MuJoCo Menagerie Panda model](https://github.com/google-deepmind/mujoco_menagerie/tree/eea4c7431b63da8278b0ff31638e0b0e941cec0e/franka_emika_panda).
Keep the stock `assets` directory beside the XML. The app saves the
compiled project in `~/Library/Application Support/Numi Lab/Scenes`. Use
**File → Export Robot Project** to save a named copy.
The task starts with open fingers, approaches the cube, closes, lifts, and
holds. The app pauses at the final frame. **Command-R** replays the task
from the same initial pose.

- **Space** pauses or resumes. **Period** advances one 20 ms control tick
  while paused.
- **Command-I** shows joint coordinates and the cube position. The contact
  count covers the whole scene. The peak normal load is the largest solved
  normal impulse on the cube divided by the last physics substep duration.
  The body pair identifies the contact that produced it.

The importer accepts the unmodified stock Panda files from the linked revision.
It reads the MJCF's visual mesh bindings and materials. The compiled WorldPack
uses Numi's native Panda dynamics, fingertip colliders and independent finger
drives. The fixed mount uses the link origin as in the stock model. The cube
interacts with the fingers and workcell surfaces. MuJoCo's finger equality,
tendon drive and collision geometry remain in the stock reference. The
cross-engine check evaluates completion under shared joint targets.

## Headless replay and comparison

Use the scene the app compiled and the example Python runner in
`examples/panda_tabletop/compare.py`. It runs three native rollouts with
the same 370-tick arm trajectory, including an open-gripper control. Pass
`--mujoco-panda` with the original `panda.xml` to add the reference
(`python3 -m pip install mujoco==4.0.1` in a virtual environment). The
native-only run uses the Python 3.11+ standard library.

```sh
app="/path/to/Numi Lab.app"
scene="/path/to/Panda Tabletop.numiproject/panda-tabletop.numi-window.json"

python3 compare.py "$scene" \
  --rollout "$app/Contents/MacOS/metalrobo_task_rollout" \
  --metallib "$app/Contents/Resources/MetalRobo.metallib" \
  --mujoco-panda "/path/to/Panda Model/panda.xml" \
  --output /path/to/new-panda-results
```

The output contains state and contact traces, runtime and artifact identities,
and a JSON summary. The checks require zero failed native steps, identical
native state and contact replays, at least 60 mm of sustained lift during the
last second, a fingertip as the strongest loaded cube contact on every
hold sample, and at most 5 mm of lift in the open-gripper control. If
requested, the MuJoCo run uses the same 60 mm hold threshold. Each control
tick has four 5 ms physics substeps. The recorded runtime includes tracing.

Add `--return-to-table` to the comparison command to generate and replay a
678-control native placement clip. The clip preserves the original lift
and hold, lowers the cube, opens the gripper and retreats. The example
checks settled cube position, upward support, zero jaw force after release
and exact replay. It writes `return-to-table.actions.f32` for reuse with
the app's `--action-clip` option.

To measure fingertip loads, record the world-space force acting on the cube.

```sh
"$app/Contents/MacOS/metalrobo_task_rollout" --scene-file "$scene" \
  --headless --steps 370 --physics-substeps 4 --chunk 1 \
  --contact-body pick_object --contact-force-trace cube-forces.tsv
```

Group by `tick` and `other_body` and sum `world_force_z_n` for each finger
to measure vertical support. Sum `normal_force_n` per finger to measure grip
compression. Each tick samples its last 5 ms physics substep. A row with an
empty `other_body` marks an accepted step with zero contacts on the cube.
Reimport the Panda XML to apply the current tabletop drive calibration to an
existing scene.

You can also compile without opening the app. Use an empty output directory.

```sh
"$app/Contents/Helpers/metalrobo_numi_window_catalog_compile" \
  --mjcf "/path/to/Panda Model/scene.xml" \
  --output "/path/to/Panda Tabletop.numiproject" \
  --metallib "$app/Contents/Resources/MetalRobo.metallib"
```

To repeat the same trajectory with a different object, pass
`--panda-cube-mass` in kilograms and `--panda-cube-friction` as a coefficient
while compiling. Use a fresh output directory per variant. The comparison
reads those values from the compiled scene and applies them to the MuJoCo cube.

## Find and replay a grasp loss

Install the repository's `python` package in a virtual environment, then
run the sweep on a freshly compiled Panda project.

```sh
python3 failure_replay.py "/path/to/Panda Tabletop.numiproject" \
  --app "/Applications/Numi Lab.app" --worlds 512
```

The sweep varies the jaw position targets during a loaded hold. It retains
an unchanged control world, finds a world that loses the object and checks
the first loss of bilateral load using the native contact-force trace.
The script verifies the selected world's state against a one-world replay.
It stores the failure and a verified branch that restores the jaw commands
while preserving the original action, state, sensor, and contact prefix.
Open the project in Numi Lab and choose **Simulation → Replay Recorded Failure**
to inspect the event or the branch. The two saved runs can also be verified
from Python with `metalrobo.replay.verify_replay`.

## Apple M6 qualification

The 16 GiB M6 ran the compiled loaded tabletop scene through 370 controls
per world with four 5 ms physics substeps per control. These timings are
warm, with trace export disabled and every control accepted.

| Worlds | Numi full task | MuJoCo 4.0.1 CPU physics only | MuJoCo CPU task comparator |
|---:|---:|---:|---:|
| 128 | 86.28 ms | 395.86 ms | 388.87 ms |
| 512 | 334.67 ms | 1,591.54 ms | 1,527.66 ms |

The physics-only baseline used five interleaved pairs with a separately tuned
12-thread worker pool. The CPU task comparator used the same applied command
targets and added observation history, bilateral jaw loads, and task metrics.
Its measurements used a separate five-run series and its task metrics are
implemented independently. See [MuJoCo 4.0.1](https://github.com/google-deepmind/mujoco/releases/tag/4.0.1)
for the reference runtime.

The nominal one-world task took 18.12 ms warm. Across three object masses,
two additional jaw settings and the open-jaw control, state and contact
traces reproduced exactly. Loaded mean jaw forces agreed within 1.64% and
lift within 4 mm against the matched MuJoCo scenes. These results establish
simulation agreement for the measured workflows. A hardware comparison
requires calibrated force and slip measurements from the same grasp setup.


### Mac build 14 benchmark

Numi Lab 0.5.7 build 14 and native MuJoCo 4.0.1 ran the same 370 controls and
1,480 physics substeps on an Apple M6 with macOS 27.0. Fifteen paired
trials randomized engine order after the same primer and 350 ms idle interval.
First rollout begins after model loading. Warm timing uses the third rollout
of the same process. Full state and force traces were measured separately.
[Build source](https://github.com/Numi2/numi-lab/commit/15448177b2b7e572656e9e0851fe8d25cb8786f1)

| Case | First Numi / MuJoCo median, ms | Warm Numi / MuJoCo median, ms |
|---|---:|---:|
| 100 g cube | 27.28 / 37.95 | 18.11 / 20.94 |
| 400 g cube | 27.11 / 38.54 | 18.13 / 21.22 |
| Open gripper | 18.94 / 21.07 | 9.86 / 13.12 |

Across three masses, two additional jaw settings and the open-gripper control,
the arm-angle difference during hold was 0.027° RMS. Mean per-jaw normal force
differed by 0.23–1.64% across loaded cases. State and contact-force exports
repeated byte for byte in all six cases. The loaded first rollouts still
exceed the 21 ms target.
