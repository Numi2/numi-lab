# Mac design comparison pilot

Use a private copy of the candidate and a model you have permission to share. Open the app on a Mac that has never opened the study. Keep the original model locally. A study can contain complete model assets, recorded commands and imported measurement data. Share the study only with the colleague you choose.

## Participant task

Bring a question about your own mechanism or electrical/thermal system. Choose a quantity with units and a limit that would change one of your design decisions. Starting from the app's first window, compare a baseline with three alternatives. Decide which designs meet the limit and explain your choice. Send your saved study to a colleague. Ask them to reproduce your conclusion on another Mac using that file. On a separate attempt, try another model of your choice.

## Observer record

Let the participant work unaided. Record elapsed time from launch to their first defensible comparison. If they stop or need help, record the point of failure and their own words. Keep failed attempts in the denominator. Record the recipient's finding independently. Distinguish a measured instrument trace from an analytical or simulator reference. Record CSV units, origin and overlap. Use anonymous participant codes and retain model files privately.

Copy [attempt.json](attempt.json) for each attempt into a private folder. Paths in the record are relative to its file. The observer records whether each person needed help, the decision, the outcome on a second model and each unresolved blocker. Preserve the original input's SHA-256 even when opening fails. Set the original model path to a regular file, such as the entry URDF, MJCF or circuit deck. The study is optional for failed attempts. Use the same anonymous code for a participant's separate attempts.

## Release decision

Run the assessor on the candidate Mac with the private attempt records and its installed executable. It checks file hashes, re-executes shared studies, summarizes completion and elapsed time, and lists outstanding blockers. It requires independent authors across mechanics and electrothermal work, an unaided comparison with three alternatives and an independently reproduced decision in each domain. It reports whether a participant returned with a distinct second model. The release owner reviews the private evidence and any recurring missing physics before authorizing a public release.

    python3 examples/mac_pilot/assess.py --app "/path/to/Numi Lab.app" --records /path/to/attempts

For a baseline measurement, supply a two-column CSV with headers such as
`time (s),value (°C)` or `time (s),value (rad)`. Record the sensor, units and collection conditions. The app compares observations within the simulated time interval. The pilot uses no automatic telemetry.

### Published hardware check

The [Notre Dame step-test assignment](https://ndcbe.github.io/controls/tclab/01.02-first-order-model-for-a-single-heater.html) documents the physical heater settings and calibration. Download the pinned CSV in [the reproduction script](tclab_holdout.py). Run the script with the candidate executable, the downloaded CSV and an output directory. It fits one thermal storage node to the first 400 seconds, embeds only the later measurements in a portable study and reports held-out temperature error. This check uses published hardware data. Unaided pilot sessions use separate records.

### UR5e hardware recording

Build 20 can reproduce a 23.9-second, six-joint comparison from the [INTO-CPS flex-cell physical twin](https://github.com/INTO-CPS-Association/DTaaS-examples/tree/c58082806fe6a8aca6c9abdeee1c0ca8b721206b/data/flex-cell/input/physical_twin). Download its original space-delimited RTDE file. Import the stock MuJoCo Menagerie UR5e scene to create a `.numiproject`. The script checks the recording and model hashes, initializes both engines from the first encoder reading, and advances them with identical 50 Hz targets. The second controller adds gravity and target-velocity compensation computed from the model. Both studies embed the six later encoder histories.

    uv run --no-project --with numpy --with mujoco==4.0.1 python examples/mac_pilot/ur5e_hardware.py "$app/Contents/MacOS/metalrobo_task_rollout" "$project" ur5e_actual.csv results

`Results.json` reports errors during the first eight seconds and across the remaining 795 encoder samples per joint. It compares Numi with hardware, with MuJoCo, and with a control that uses the published targets as estimates of position. The effort comparison uses native and MuJoCo actuator efforts in N·m. The hardware record labels motor current in A and controller-requested moment in N·m. Direct joint torque requires a separate measurement.

### Panda link-side torque

The NAD lift-and-hold recordings contain seven physical joint-torque measurements, observed positions and velocities, and nominal loads of 200–600 g. The publisher defines the channels and file split. [Pinned NAD dataset card](https://huggingface.co/datasets/frankzydou/NAD/blob/88838bce278e381a830a71af83e27dfbb1dac414/README.md)

Download the 35 CSV files under `data/franka/lift_hold` at that revision. Use the stock Panda tabletop project and the executable inside the build 21 or later Mac app. The script verifies recording hashes, runs the native instrument, evaluates the reference MJCF with MuJoCo, and writes per-trial CSVs and `Results.json`. Use an empty output directory.

```sh
uv run --isolated --no-project --with mujoco==4.0.1 --with numpy python panda_torque.py \
  --exe "$APP/Contents/MacOS/metalrobo_task_rollout" --project "$PANDA_PROJECT" \
  --data "$DATA_ROOT/data/franka/lift_hold" --output "$OUTPUT"
```

Scores give each recording equal weight. The five published test trials and the five reserved training trials are scored separately. A 0.4 s window with arm speed below 0.03 rad/s defines a hold. Moving samples require at least one joint at 0.10 rad/s. A local slope of recorded velocity estimates acceleration over ±0.048 s. Both conditions exclude the first and last 0.2 s and the discontinuous gripper-width transitions. The nominal point mass is placed 0.060 m along the hand’s positive local z axis from its center of mass. Its actual distribution is unknown.

The build 21 tabletop model uses Franka FER inertias. An additional comparison cooks the MuJoCo Menagerie rigid links, frames and tensors into a native project. That project exposes prescribed-motion effort with simplified display geometry and unused placeholder drives. Offsets in the results are a diagnostic learned exclusively from 25 training trials. Replay documents embed the unadjusted predictions.

#### Shipping Panda inertias in build 22

New Panda tabletop imports use the pinned Menagerie mass and inertia tensor for each link, hand and finger. The only fitted property is the center of mass of link 4, shifted by (7.05, 6.39, 4.45) mm in its local frame. This is an effective fit to one physical Panda. The same parameters apply at rest and during motion. The native world pack contains them for forward and inverse dynamics. Moving the COM also rebases body-relative collision and joint anchors to preserve the physical geometry.

To reproduce the fit, run `fit_panda_inertia.py --project PROJECT --data DATA/franka/lift_hold` with MuJoCo 4.0.1, NumPy and SciPy. It reads only 25 hash-pinned training recordings and reports leave-one-payload-out results. The fit uses equal weight per recording, a holding-to-moving weight of 0.04, ridge regularization and a 7.2 mm bound per axis. The other ten recordings measure regression against the previous pilot. The optional training offsets reported by `panda_torque.py` are excluded from the shipping model.

The full benchmark compares measured sensors with the shipping model and the unmodified MuJoCo stock model. A separate MuJoCo calculation applies the same three COM coordinates to verify numerical agreement. Future measurements on different trajectories, payloads and hardware are needed to establish transfer.

#### Tabletop payload attachment in build 23

Add `--tabletop-payload` to the benchmark command to score both continuous attachment and a pick-and-place attachment schedule for each engine. Both use the same recordings, motion windows, masses and point offsets. The schedule uses only recorded joint positions, time and jaw state. With closed jaws the payload is counted as carried when the hand payload point rises more than 3 mm above its estimated resting level. The resting level interpolates between median point heights within 0.1 s of the close and open events. This estimate is specific to the recorded lift protocol. The dataset supplies no independent table-contact force or load-transfer timestamp.

Each trial produces `tabletop-states.csv` with the explicit attachment column and `scheduled.csv` with native effort. Pair that state table with `sensors.csv` and the trial's nominal point payload to create a replayable Mac comparison. The reported MuJoCo comparison uses its own loaded and bare rigid-body calculations with the same attachment schedule.

The alternative `supported` result treats a closed grasp as attached throughout. Near the surface it applies an upward point force equal to the nominal weight multiplied by `clip(1 − clearance / 3 mm, 0, 1)`. This preserves payload inertia through load transfer. MuJoCo evaluates the same force using `mj_applyFT` at the payload point. Use `support-states.csv` to replay this comparison and inspect the assumed force at each sample. The support law is a model assumption. No force parameters are fitted to the sensor targets.
