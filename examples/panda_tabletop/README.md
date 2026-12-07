# Panda Tabletop

Use **File → Start Here… → Run the Panda tabletop grasp** in Mac build 25 or later to run the bundled project offline. To import the upstream model yourself, open **File → Open Model or Project** in Numi Lab and select `panda.xml` or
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
It reads the MJCF's visual mesh bindings and materials. New build 22 imports also read each link's inertias and apply the identified link 4 center of mass. **File → Edit Experiment… → Arm model** lets you save a copy with either the measured-motion model or the original FER model. Older projects and design studies retain their original physics when opened. [Calibration and reproduction](../mac_pilot/README.md#shipping-panda-inertias-in-build-22) The compiled WorldPack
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
repeated byte for byte in all six cases. The loaded first rollouts in build 14 exceeded the 21 ms target.


### Mac build 15 benchmark

On an Apple M6 running macOS 27.0, the notarized 0.5.7 build 15 ran one
Panda world for 370 controls and 1,480 physics substeps. Each case had 21
paired fresh processes. Case and engine order were randomized. Both engines
received the same primer and 350 ms idle interval. The first interval begins
after scene setup. Warm timing uses the third rollout in each process.
Numi ran the full Metal task graph. The native MuJoCo 4.0.1 comparator ran
the corresponding CPU physics trajectory with the applied controls. Its
separate state check matched the saved double-precision reference at every
control. Times below are medians except for the indicated 95th percentile.

| Case | First Numi / MuJoCo, ms | Warm Numi / MuJoCo, ms | Numi first p95, ms | First Numi runs under 21 ms |
|---|---:|---:|---:|---:|
| 100 g cube | 14.70 / 38.69 | 11.63 / 20.97 | 24.31 | 16 / 21 |
| 400 g cube | 19.20 / 39.28 | 11.58 / 21.37 | 22.89 | 18 / 21 |
| Open gripper | 12.34 / 21.76 | 5.69 / 13.21 | 14.95 | 21 / 21 |

Across three object masses, two additional jaw settings and an open-gripper
control, approach tracking differed by 0.955° RMS and hold tracking by at
most 0.027° RMS. Mean per-jaw normal force differed by 0.23–1.65% across the
loaded cases. The largest held lift difference was 3.95 mm with the 400 g
object. The six state and force exports reproduced on a second run.

The compact solver evaluates contacts at every microstep. For controls up
to 20 ms with 2–8 substeps, it can reuse the articulated inertia and bias for
up to eight controls. Changes in joint position or velocity trigger an earlier
evaluation. Contact responses expire on changes to the factor, island,
witness, or pose beyond the reuse bounds. Set
`NUMI_MAC_FULL_RATE_DYNAMICS=1` to evaluate the articulated dynamics at
every substep. The bundled Panda project's observations and outcomes matched
byte for byte at batch sizes 1, 7, 37, and 370 on the M4 Pro and M6.
Run `tests/numi_mac_panda_chunk_test.py APP PROJECT` to repeat that check.

## Experimental towel fold on macOS

Configure the Mac build with `-DNUMI_MAC_EXPERIMENTAL_CLOTH=ON` and build the ordinary `numi_lab_macos` target. The build fetches a pinned Numi Solver revision and installs its Metal library, weights and notice. The app runs offline.

Open **Start Here → Fold a towel with Panda (experimental)…**, choose **Panda fold trial**, and click **Run**. The 40 cm towel starts with an upright hem between the two rounded inner finger pads. The arm closes, lifts, folds, releases, and retreats. Compare with **Panda with open fingers**, or reduce **Finger friction** to 0.05. The same window includes a pinned towel, fingertip pressure and a two-layer drape.

**Play**, **Step** and the timeline inspect accepted states. **Peak contact** jumps to the largest finger load. **Worst residual** highlights the vertex where the largest unbalanced force occurred. **Save** preserves all substeps, controls, both finger reactions, material, asset identities and solver settings. **Verify replay** executes the saved joint controls again on the current Mac and reports position and impulse differences.

For headless verification use the installed helpers. Paths below are relative to the app's Contents directory.

```sh
r="$PWD/Resources"
p="$r/Examples/Panda Tabletop.numiproject"
Helpers/numi-panda-cloth "$r" "$p" fold 350 fold.json
Helpers/numi-panda-cloth "$r" "$p" open 350 open.json
Helpers/numi-panda-cloth "$r" "$p" low-friction 350 slip.json
Helpers/numi-panda-cloth "$r" "$p" rollback 1 rollback.json
Helpers/numi-panda-cloth "$r" "$p" --replay fold.json replay.json
MacOS/metalrobo_task_rollout --check-towel-view fold.json viewer.png
```

The optional numerical baseline uses `NUMI_TOWEL_MODE=vbd` and `NUMI_TOWEL_REPAIR_SWEEPS=48`. It uses the same geometry, integration step, residual tolerance, contacts, and recorded controls. The solver repository includes the independent `numi-cloth-audit` executable and `qualify.py` for overlap, corner error, slip, and integrated finger reaction.

For a complete run, place the solver’s `qualify.py` beside `numi-cloth-audit`. Run the following with NumPy and Shapely installed. The output directory must be new. Omit the M6 timing limit on the older Mac.

```sh
python verify_towel.py "/path/to/Numi Lab.app" /path/to/verification-tools /tmp/towel-qualification \
  --peer /path/to/other-mac-fold.json --max-tick-ms 20
```

For the bilateral Panda force acquisition format, control-clock checks, and signed impulse comparison, see [Measuring both Panda fingertips](towel_force_trial.md).

### First recorded tick after idle

For dense cloth performance checks, pass one or more `--mesh-budget SIDE=MS` limits to `verify_towel.py`. For example, `--mesh-budget 11=20 --mesh-budget 48=230` checks the 95th-percentile time for advancing and recording a control at each of those sizes. Choose limits from a reference run on the target Mac. If a time exceeds its budget, the command returns a failure and keeps the measured times and replay results in `result.json`.

Run `python3 verify_towel_idle.py "/Applications/Numi Lab.app" idle.json` for eight independent launches on one Mac. Each launch follows 30 seconds idle and completes all 350 controls and 1,400 physics substeps. The command fails if any first recorded tick takes 20 ms or longer. The report retains every measurement, the app build, and the helper and cloth shader hashes. It also records elapsed time from helper startup through the first physics tick. To confirm the result, repeat with a new report filename. Each run writes the full recording on the report volume and checks all 1,401 frames by file hash. Add `--reference trusted.numicloth` to compare every run with an independently recorded fold from the same build. Without a reference the first run supplies the comparison hash. On a Mac supported by the packaged GPU archive, use `--require-world-archive` to catch a helper that silently recompiles the world programs. The report includes the number loaded from the archive on each launch.

## Comparing time steps in a Panda fold

In the towel window, choose **Steps per control** and **Friction smoothing** before running the fold. Each control covers 20 ms. Fixed slip distance uses the original 0.1 mm smoothing length. Fixed slip speed uses a 0.02 m/s transition and scales the smoothing distance with each physics step. Both laws give the same coefficient at the original four steps per control. Saved recordings restore the law and step count.

Choose **Compare step sizes → Refine recording** to rerun the saved commands with twice as many steps, up to 32. The comparison checks cloth positions at the end of each control and averages the signed force on each finger across that entire interval. Click a difference to jump to the control with its largest value. Compatible recordings from an older build are replayed and checked against every saved physical frame before automatic refinement. **Open another recording** compares two saved runs from the same runtime. For a machine-readable report, run the app executable with `--compare-towel-steps FIRST.numicloth SECOND.numicloth`.

Time-step agreement measures numerical sensitivity. The fingertip measurement workflow uses the full 350-control, four-step reference and an independently instrumented fold.
