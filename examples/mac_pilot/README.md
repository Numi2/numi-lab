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
