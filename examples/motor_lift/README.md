# Compare the motor-driven lift with hardware

In Start Here choose **Design a motor-driven lift** to compare two lifting schedules. Play or scrub a run to see the carriage move. Adjust the load, gearing or thermal parameters and run again. **Compare a lift with measured sensors** opens Team 865 qualification match Q2 with its applied voltage, encoder height and velocity, torque current and integrated drive temperature. The solid carriage follows the prediction. The outline follows the encoder.

The model couples back EMF, current regulation, gearing, gravity, dry and viscous friction, end stops, and heat transfer from the winding to the case and ambient. Current and thermal states refer to one motor. The model advances recorded voltage open-loop after initializing each run from its first available observation. The fitted dead load captures the average force needed to hold the carriage away from either stop. Position and speed samples after initialization are used for scoring or explicitly designated calibration. Winding temperature has no direct sensor in either dataset. The integrated TalonFX device sensor supplies the case-channel comparison. Electrical transients, compliance, controller feedback and cooling airflow could affect transfer to other lifts.

## Reproduce the measurements

Use Python 3 with NumPy. Supply the installed Mac app as an absolute path. The extraction tools operate inside the directory holding the downloaded logs.

~~~sh
scripts="$PWD/examples/motor_lift"
data="$(mktemp -d)"
python3 "$scripts/download.py" "$data"
cd "$data"
python3 "$scripts/extract_rustbelt.py"
python3 "$scripts/extract_team865.py" team865 team865-q2 team865-q12 team865-q19
python3 "$scripts/validate_lift.py" "$data" "/Applications/Numi Lab.app" "$data/results"
~~~

RustBelt's quasistatic up/down maneuvers calibrate the first lift. The dynamic up/down maneuvers test it. Team 865's championship practice match P2 calibrates a separate two-motor lift. Q2 and Q12 test transfer. After a revision informed by the initial Q2 failure, Q19 was reserved before scoring. The scripts produce a portable workbench file per evaluation and a JSON report with channel-wise sample count, RMS error, peak error, excursion and baseline. The velocity/current baselines predict zero. Position and drive temperature use the initial observation. The raw-log digests are in [recordings.sha256](recordings.sha256).

[RustBelt characterization](https://github.com/RustBeltRobotics/2025Reefscape/tree/212116d03619a3e50f11f858f4e965dc0f1ef9a8) · [Team 865 match recordings](https://github.com/Team865/FRC-2025/tree/64d61aee12963a141f911cd41acff68fecbf4030/logs/dcmp)

## Comparing the logged motor current

The measured lift example includes an effective current-channel response calibrated using leader voltage, signed torque current and measured speed on P2. Choose **Logged motor current (A)** and **Inspect largest error** to jump to a sample. The independent prediction uses simulated shaft speed. The readout with measured encoder speed diagnoses how much motion error contributes. Drive current supplies torque and heating. The fitted time constant includes controller and telemetry dynamics.

For a new mechanism import one or more calibration recordings, choose **Fit logged current**, then evaluate on other runs. The command-line equivalent is `--fit-lift-current INPUT OUTPUT`. Use `extract_team865.py --logger-time` for the original logger frame times. The default retains the 20 ms grid used by the earlier lift study. `validate_current.py --help` describes applying a frozen response to additional recorded runs.

## End-stop current comparison

In the measured lift example, choose **Compare motor current**. **Use electrical response** and **Use end-stop response** rerun the same recording. **Inspect largest error** selects the original reading where the chosen forecast differs most. Drive torque, heat and carriage motion use the same physical calculation in both modes.

For a different lift with bounded travel, mark instrumented runs as calibration and fit the electrical response first. Choose **Fit logged current → Fit end-stop response** to fit the additional observation model. Training requires independent changes in motor voltage and speed and current readings at both stops. The fit uses only marked runs. During prediction a second velocity calculation estimates sensitivity to travel limits. Its contribution decays over 20 ms after leaving a stop. The voltage and speed history supplies a 10 ms change in electrical demand. Both calculations use past and current voltage and the initial state. The model with measured encoder speed remains available as an electrical diagnostic. Documents containing this calibration require build 76 or later.

Team 865 practice P2 supplied the calibration. Separate Q70 and Q99 matches supplied four evaluation intervals on the original logger clock. Q70 ends inside a record after the scored intervals. The extractor requires complete coverage of each interval. To repeat the comparison with the installed app and Python with NumPy, run the following from the repository.

~~~sh
scripts="$PWD/examples/motor_lift"
executor="/Applications/Numi Lab.app/Contents/MacOS/metalrobo_task_rollout"
example="/Applications/Numi Lab.app/Contents/Resources/Examples/Measured lift.numibench"
data="$(mktemp -d)"
python3 "$scripts/download.py" "$data" --current-holdouts
cd "$data"
python3 "$scripts/extract_team865.py" --logger-time --allow-partial-tail team865-q70 team865-q99
python3 "$scripts/validate_current.py" "$executor" "$example" "$example" results team865-q*.csv
~~~

Use `--fit-lift-stop-current INPUT OUTPUT` to fit a workbench document after calibrating its electrical response. The resulting forecast concerns the motor controller’s signed current channel. A separate force measurement is required to assess carriage load.
