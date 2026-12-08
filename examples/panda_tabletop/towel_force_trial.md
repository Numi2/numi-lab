# Measuring both Panda fingertips during the towel fold

The reference is the seven-second, 350-control Panda fold with a 40 cm square towel and an upright 8 cm hem. In Numi Lab, open the full recording and choose **Measurement → Prepare measurement folder** in the fingertip inspector. The folder contains your exact fold, its reference motion, the applied controls and the acquisition tools. Run the commands below from that folder. To regenerate the reference into a new directory, use the following command.

```sh
python3 towel_force_trial.py export fold.numicloth regenerated-reference
```

`reference-actions.f32` contains 350 rows of nine little-endian float32 normalized actuator inputs. These values use the project's joint target offsets and scales. The reference motion CSV contains simulated joint angles in radians, finger translations in metres, and the two spherical pad centres in the Numi world frame. The export is a reference for a rig operator. Use the Panda's own validated control interface and limits.

Record the executed controls, actual encoder positions or surveyed pad positions, and independent forces on **both** jaws through approach, contact, fold and release. Save each sensor's serial, calibration, tare, sensor-to-jaw transform, and the transform from the robot base to the Numi world frame. Subtract sensor tare and the moving fixture's own load as applicable. Express each signed force in newtons on the jaw from the towel. Document the specimen, initial hem staging, pad shape and radius, table, grasp and material in the setup record. Use a common acquisition clock and a recorded control-start trigger. The comparator uses this trigger directly.

The executed control-event CSV must have columns `index,t_s`, with 350 zero-based control indices on the acquisition clock. The timing check allows half a physics interval of jitter.

The aligned CSV has one row per hardware timestamp. For each side, provide the measured pad centre and three force components. Preserve raw acquisition and calibration files along with the transformed CSV. Gaps above one 5 ms physics interval fail the coverage check.

```csv
t_s,left_x_m,left_y_m,left_z_m,left_x_N,left_y_N,left_z_N,right_x_m,right_y_m,right_z_m,right_x_N,right_y_N,right_z_N
```

Supply a JSON manifest with the following structure. Replace angle-bracket fields with trial values. Set limits from the measurement uncertainty and the intended use before evaluating the fold. The controls file must come from the executed rig control stream; copying the simulation export cannot establish execution.

```json
{
  "trial_id": "<acquisition ID>",
  "robot_model": "Franka Panda",
  "robot_serial": "<robot serial>",
  "specimen_id": "<physical towel ID>",
  "setup_record": {"path": "setup.pdf", "sha256": "<survey and calibration record SHA-256>"},
  "control_events": {"path": "controls.csv", "sha256": "<controller clock events SHA-256>"},
  "sync_trigger_id": "<recorded control-start trigger>",
  "trigger_s": "<hardware trigger time in seconds>",
  "force_convention": "world_N_on_jaw",
  "reference_recording_sha256": "<fold.numicloth SHA-256>",
  "samples": {"path": "bilateral.csv", "sha256": "<measured CSV SHA-256>"},
  "applied_controls": {"path": "executed.f32", "sha256": "<executed controls SHA-256>"},
  "sensors": {
    "left": {"serial": "<left transducer>", "calibration_id": "<left calibration>"},
    "right": {"serial": "<right transducer>", "calibration_id": "<right calibration>"}
  },
  "limits": {
    "max_pad_position_error_m": "<positive JSON number>",
    "force_vector_rms_error_N": "<positive JSON number>",
    "peak_magnitude_error_N": "<positive JSON number>",
    "impulse_vector_error_Ns": "<positive JSON number>"
  }
}
```

```sh
python3 towel_force_trial.py compare fold.numicloth trial.json
```

The tool reports each finger separately. It compares pad centres at recorded simulation times and integrates signed measured force by trapezoidal quadrature over each accepted substep. Peak values are the maximum magnitudes of these interval-average forces. RMS and impulse include all 1,400 intervals. A sensor mounted at the wrist measures the combined wrench and cannot resolve this bilateral comparison.

Each finger’s JSON result includes the largest measured force magnitude in the aligned input samples, its signed world-frame vector, and its time from the fold trigger. The separate interval peak averages the force over each 5 ms simulation step and feeds the published peak-error metric. A short contact transient can appear in the sample peak even when the interval average is smaller.

In the Mac fingertip inspector, select **Sample peak** to see the frame containing the highest individual sample, or **Interval peak** to see the largest interval average. An upward purple marker places an off-scale sample at its acquisition time. Select **Include sample peak in scale** to see its height. **Export CSV** preserves the sample’s time and signed vector once, on the row for its frame.

## Check the timing of both force channels

The exported rig template samples both fingertips and the controller acknowledgement together at 10 kHz. Before the loaded fold, apply a common timing stimulus through the two conditioning chains and the controller witness. On one independent clock, record CSV columns `t_s,trigger_V,left_V,right_V`. Include the whole pulse train, starting and ending with all three channels low. Use a capture rate fine enough to resolve your declared budget. Save the rig identity, filter settings and where the witness was injected with the setup record. Account separately for mechanical sensor response and the mapping to the pose logger.

To include the electrical check, replace `"timing_check": null` in the exported fold trial plan with your measured capture and declared limits. This example uses 350 pulses, three 1.65 V crossing thresholds ordered trigger, left, right, and a 160 µs budget. Set all of these for your own equipment.

```json
"timing_check": {
  "capture": "bench/scope.csv",
  "source": "measured",
  "pulses": 350,
  "thresholds_V": [1.65, 1.65, 1.65],
  "budget_us": 160
}
```

Use **Measurement → Compare raw trial**. The inspector reports the largest possible edge separation across all three pairs and the largest sampling gap. A declared timing failure makes the combined result fall outside limits, and the individual force scores remain available. Opening a report without this capture shows **Bench timing unmeasured**. The result folder preserves the analyzed CSV and its checksum.

For practice, the included `example-generated-scope.csv` contains three generated pulses. Run the command below in the measurement folder. For a generated trial plan set the timing source to `generated`. Use an independently captured waveform for a physical trial.

```sh
python3 check_clock_alignment.py example-generated-scope.csv --pulses 3 --thresholds-v 1.65 1.65 1.65 --budget-us 160
```

## Comparing a raw trial in Numi Lab

Choose **Measurement → Prepare measurement folder…** from the complete fold. The exported `fold-trial.template.json` identifies that exact recording. Copy the template into your acquisition folder, fill in the rig and specimen identifiers, measured poses, mounted checks, setup record and executed controls. Declare the accuracy limits before the loaded trial. Paths are relative to the plan file. Keep the three independent raw captures together with the acquisition records.

With that fold open, choose **Measurement → Compare raw trial…**. Select the completed plan and a folder for the results. The app checks the twelve mounted loads and the independent empty repeat before decoding the loaded fold. It opens both signed fingertip traces at their shared acquisition times, including comparisons that exceed the accuracy limits. The results folder preserves the report, input identities, mounted and blank checks, aligned samples and executed control stream. **Show results in Finder** locates the files.

For a pose logger on its own clock, add a `pose_acks` file to its run and supply `clock_limits` with `max_clock_residual_s` and `max_clock_drift_ppm`. For generated practice data select `"trial_kind": "synthetic_fixture"` in the plan. The capture receipts and mounted checks must agree with the selected kind. To use an older plan, copy the `reference_recording_sha256` from the exported template after checking the original acquisition was for that fold.

The same comparison can run from an exported kit with Python 3.9 or newer.

```sh
python3 finish_daq_fold.py fold.numicloth acquisition/plan.json results
```

A completed comparison outside its declared limits writes the report and returns exit code 2. An acquisition or setup error returns exit code 1.

## Checking whether the hand can follow this fold

Each exported reference includes the peak travel speed and count of 5 ms intervals above the stock hand’s rating for each finger. The calculation uses simulated finger joint displacement along the slide. Arm motion in world coordinates would give the wrong speed for this check. The published stock Franka Hand rating is 50 mm/s per finger. [Franka Hand product manual, mechanical data](https://franka.de/hubfs/Product%20Manual%20Franka%20Hand_R50010_1.2_EN.pdf#page=11)

On the original seven-second fold, the left and right fingers reach 150.5 and 148.5 mm/s. To investigate that exact release, the physical rig needs a hand that can follow the recorded pad trajectories with the instrumented pads installed. Survey the geometry and check travel, timing and unloaded tracking before comparing forces. A change of hand also changes its mechanics. Record the hand, pads and calibration used for the trial.

For the stock hand, create a separate simulation reference with slower jaw targets. The following commands assume the current measurement folder and an installed Numi Lab app. Set the app path to the installed version on your Mac.

~~~sh
app="/Applications/Numi Lab.app"
resources="$app/Contents/Resources"
python3 towel_force_trial.py limit-jaw-commands fold.numicloth stock-hand.f32 --speed-m-s 0.032
"$app/Contents/Helpers/numi-panda-cloth" "$resources" \
  "$resources/Examples/Panda Tabletop.numiproject" fold 350 stock-hand.numicloth 11 4 1 0.7 stock-hand.f32 tangent
"$app/Contents/MacOS/metalrobo_task_rollout" --export-towel-measurement stock-hand.numicloth "Stock hand trial"
~~~

These simulation settings are for the standard 11 × 11 fold. The new clip retains all seven arm command channels, the original sample times and the seven-second duration. Check the simulated travel in the new reference receipt. The speed limit on a target and the resulting motor travel differ. Use the new folder and its own recording hash for the slower trial. A physical two-sensor fold is required to establish agreement with either simulation.

## Acquiring a new bilateral trial

A concrete configuration uses one ATI Nano17 SI-12-0.12 transducer in the load path behind each removable pad, one matched ATI DAQ conditioner per sensor, and one NI PXIe-6368 in a supported PXI acquisition computer. Keep the 6.5 mm spherical pad centres and the opening measured at the contact surfaces. Survey the adapters, pad centres and sensor-to-world rotations. The transducer and its cable must have no parallel load path around the sensing element. Before mounting, establish that the adapters clear the other jaw and table through the entire recorded motion. These are proposed parts. The acquisition scripts have been checked with generated voltages on both Macs.

The Nano17 calibration lists 0.003125 N typical force resolution. The predicted peaks are about 0.7 N. Calibrate the installed fixture against independently known loads spanning that range, include both normal and tangential directions, check the unloaded jaw while loading its neighbour, and retain the measured noise, drift and cross-axis error. The vendor resolution alone cannot establish the uncertainty of this experiment. [ATI calibration data](https://www.ati-ia.com/pt-BR/products/ft/ft_models.aspx?id=Nano17)

The NI module has 16 differential inputs that sample simultaneously. Connect six conditioned bridge voltages per sensor and a third, electrically compatible input carrying a pulse when the controller actually applies each of the 350 control rows. Use a separate rising-edge hardware arm pulse about 250 ms before the first acknowledged control. At 2 kHz, a pulse at least 1.5 ms wide is visible across several samples. Record all channels for eight seconds on one clock. The first acknowledged row defines time zero. [NI input specifications](https://www.ni.com/docs/en-US/bundle/pxie-6368-specs/page/specs.html) · [NI sample clock](https://www.ni.com/docs/en-US/bundle/pxie-6368/page/ai-sample-clock-signal.html)

The DAQ computer runs NI-DAQmx, its Python package and NumPy. The Mac analysis needs only Python. Copy `towel_daq.template.json` to `rig.json`. Fill every null entry from the installed transducers' certificates, conditioning settings and mounted sign test. It contains:

- `device` (for example `PXI1Slot2`), `rate_Hz` (2000 or more), `start_trigger` (for example `/PXI1Slot2/PFI0`) and `ack_channel` (for example `PXI1Slot2/ai12`).
- `left` and `right`, each with its own `serial`, `calibration_id`, six ordered `channels`, a 3-by-6 `force_N_per_V` matrix and `force_sign` (+1 or −1). Convert the actual certificate and amplifier gain to newtons per conditioned volt. Establish sign using the mounted known-load test. Use the optional six-element `bridge_limit_V` field to reject voltages at the conditioning amplifier’s linear range when it is narrower than the ADC range. Preserve the original calibration and the gain and temperature-compensation configuration. The decoder supports linear calibration at the qualified temperature.

For both the loaded fold and a separate empty-gripper repeat, capture the actual pad centres and sensor orientations in the Numi world frame, and the actuator commands accepted by the physical controller. Use a read-only encoder or optical pose logger on the same clock, or map the controller timestamps to the acquisition clock using the recorded acknowledgements. Keep the trigger and original timestamps. Pose CSV columns are `t_s`, followed for each side by `left_x_m,left_y_m,left_z_m,left_qx,left_qy,left_qz,left_qw` and the equivalent right-side columns. Quaternions rotate sensor axes to world axes. Supply pose samples at least every 5 ms. The acquisition program reads inputs. The rig's existing control system executes the fold.

```sh
python3 capture_towel_daq.py record rig.json loaded
python3 capture_towel_daq.py record rig.json unloaded
python3 capture_towel_daq.py decode loaded loaded-decoded
python3 capture_towel_daq.py decode unloaded unloaded-decoded
python3 align_towel_daq.py loaded-decoded unloaded-decoded loaded-poses.csv unloaded-poses.csv aligned --max-baseline-position-m "$POSITION_LIMIT" --max-baseline-angle-deg "$ANGLE_LIMIT"
```

If the pose logger and DAQ have separate clocks, keep the raw pose timestamps in seconds. For each run, export an additional CSV with `index,t_s` for all 350 applied-control acknowledgements on the pose logger's clock. Pair the timestamp of the same physical acknowledgement edge on both systems. Recording a requested command or the host arrival time adds an unknown delay. The control index comes from the executed sequence. Keep pose samples before the first acknowledgement and after the end of the seven-second fold.

For two independent pose clocks, use the following command. When one run is already in DAQ time, omit its pose-event option. Set the timing budget in seconds and rate budget in parts per million from the acquisition setup before inspecting the trial. Half a physics step (2.5 ms) is the maximum supported timing budget.

```sh
python3 align_towel_daq.py loaded-decoded unloaded-decoded loaded-poses.csv unloaded-poses.csv aligned \
  --max-baseline-position-m "$POSITION_LIMIT" --max-baseline-angle-deg "$ANGLE_LIMIT" \
  --loaded-pose-events loaded-controller-events.csv --unloaded-pose-events unloaded-controller-events.csv \
  --max-clock-residual-s "$CLOCK_ERROR_LIMIT_S" --max-clock-drift-ppm "$CLOCK_DRIFT_LIMIT_PPM"
```

The alignment fits one offset and rate per run to its 350 indexed pairs. Every acknowledgement must fall within the declared timing budget. A missing control, a clock that jumps, excessive drift, or a gap in the measured trajectory can invalidate the comparison. The alignment receipt saves the clock parameters, largest error and associated control index, RMS timing error and event-file hashes for each run. A run already logged on the DAQ clock uses the original timestamps. The fitted residual measures agreement between acknowledgements; separately account for any fixed encoder latency or delay between the edge and the pose measurement.

Set those two limits from the mounted fixture's repeatability before exposing the contact trial. The alignment subtracts the unloaded fixture trace in each sensor's local axes, then rotates the difference to the world frame. It checks measured path agreement and stops on missing or clipped samples, duplicate channels, unexpected command timing or changed inputs. Match repeat speed and acceleration as well as positions, verify the unloaded subtraction on a second empty run, and include residual fixture inertia and drift in the uncertainty budget. A baseline run with the towel already pinched would remove part of the contact force.

### Using a tracked marker on each jaw

The two force transducers measure load. A rigid optical target on each jaw can supply pad position and sensor orientation when the gripper exports only its opening width. Track the targets on the same moving rigid parts as the pads. Keep them visible through contact and release. Survey the pad centres, sensor axes and the fixed tracker-to-world transform after mounting. Include the marker fit, optical timing and survey uncertainties in the trial's position and force budgets.

Copy `towel_marker_survey.template.json` to `marker-survey.json`. Enter the survey identifier and both tracker rigid-body IDs. Give translations in metres and active unit quaternions in x, y, z, w order. The tracker origin and its rotation are expressed in the Numi world frame. For each jaw, enter its pad centre in its marker frame and the rotation that maps sensor force vectors into that marker frame.

Add `"marker_survey": "marker-survey.json"` to the trial plan. For the baseline, blank and loaded runs, point each `poses` field at that run's original tracking CSV. It contains `t_s` and eight columns per marker ID. For a marker named `jawA`, they are `jawA_x_m,jawA_y_m,jawA_z_m,jawA_qx,jawA_qy,jawA_qz,jawA_qw,jawA_tracked`. These are the marker origin and rotation in the tracker frame. Use the tracker's measured visibility flag, with 1 for observed and 0 for lost. Retain observations spanning the fold, including its endpoints, with gaps of at most 5 ms. Disable gap filling on export. A tracker on its own clock needs the indexed acknowledgement events on that clock for each run and the clock limits described above.

The comparison interpolates the observed marker pose, then applies the surveyed pad offset and rotates each measured three-axis force into the world frame. It checks blank and loaded runs using the same survey and saves the survey in the result folder. The lower-level alignment command also accepts `--marker-survey marker-survey.json`.

### Measure the moving fixture's residual on each fingertip

Before handling the towel, choose RMS and peak force limits in newtons from the smallest force difference the experiment must resolve. Capture two independent empty-gripper repetitions with both transducers mounted. Use the same control sequence, calibrations and pose alignment settings planned for the loaded fold. For example, with poses already on the acquisition clock:

~~~sh
python3 align_towel_daq.py empty2-decoded unloaded-decoded empty2-poses.csv unloaded-poses.csv blank --max-baseline-position-m "$POSITION_LIMIT" --max-baseline-angle-deg "$ANGLE_LIMIT" --empty-repeat-limits "$BLANK_RMS_N" "$BLANK_PEAK_N"
python3 align_towel_daq.py loaded-decoded unloaded-decoded loaded-poses.csv unloaded-poses.csv aligned --max-baseline-position-m "$POSITION_LIMIT" --max-baseline-angle-deg "$ANGLE_LIMIT" --checked-empty-repeat blank
~~~

The blank receipt records the time-weighted vector RMS, peak magnitude and peak time separately for the two fingertips over all seven seconds. A failed blank retains those values for inspection. The loaded comparison checks the underlying blank trace and requires its original baseline, the same rig and a third independent acquisition. Keep the blank and aligned folders together with the trial. Residual fixture motion, electronics and repeatability all contribute to this empirical force floor. A passed blank alone cannot establish accuracy under towel contact.

Use the resulting `aligned/bilateral.csv` and `aligned/control-events.csv` in the trial manifest above, with `trigger_s` set to zero. Use the loaded run's independent executed control log for `applied_controls`; encoder tracking and the measured jaw path still have to pass. Preserve the raw captures, mounted calibration check and blank-run residual with the score. Completion requires a physical trial.

## Inspecting each finger in the Mac workbench

Save the exact recording used for the comparison. Run the comparator with a new output filename.

```sh
python3 towel_force_trial.py compare fold.numicloth trial.json --report fingertip-report.json
```

Open the .numicloth recording from Finder or File → Open Model or Project. For an existing JSON recording, choose File → Towel Physics and open it there. Choose **Import comparison…**. Select a finger to scrub its force trace, jump to its simulated peak, or inspect its largest force or pad-position error. The scene and inspector use the same recording time. Trial forces are signed world-frame averages over each simulation interval. The initial frame has no force interval. Open the limits badge for the four declared thresholds and scores. Choose **Export CSV…** to save both fingers’ signed components, magnitudes and synchronized errors for the full recording. Missing force intervals are empty cells.

Set `trial_kind` in the acquisition manifest to `hardware` for a physical acquisition or `synthetic_fixture` for generated inputs. Older manifests are displayed as unspecified. A report contains both synchronized traces and the SHA-256 of its reference recording. Comparisons outside the declared limits can still be inspected.

## Qualifying the mounted sensors with known loads

Keep the robot stationary and the control outputs disabled. Test the load path with both pads, adapters, cables and conditioners in their operating configuration. Use an independently calibrated force reference. Challenge the positive and negative local x, y and z directions of each pad in turn, with the other pad free. Use loads spanning the intended working range and include the neighbourhood of 0.7 N. Include the magnitude and direction uncertainty of the reference force.

Copy towel_mount.template.json to mount-plan.json. Enter the signed reference forces, their vector uncertainties in newtons, the reference instrument or mass and fixture identification, and the allowed vector error, cross-talk, return-to-zero drift and RMS noise. Declare the limits and time windows before looking at readings. Each eight-second capture starts with a hardware arm pulse. Keep the pad unloaded in the first window, apply a stable known load in the middle window and remove it before the final window. The default windows are 0.5–1.5 s, 4.5–5.5 s and 6.5–7.5 s after the arm pulse. No robot motion or command acknowledgements are required for static checks.

For each trial, use the same rig.json as the fold and the capture folder specified in the plan. For example:

    python3 capture_towel_daq.py record rig.json checks/left-x-negative
    python3 check_towel_mount.py mount-plan.json mounted-results.json

The report contains the six signed components for each applied load. The loaded-pad error includes the stated reference uncertainty. Cross-talk is the change at the opposite pad. Return-to-zero is the larger drift of the two pads. Noise is the largest three-axis RMS excursion within any stationary window. The checker verifies source hashes and continuity, expects one physical DAQ and one rig calibration, and requires all twelve signed directions. Use an additional unloaded motion repeat to quantify dynamic fixture subtraction. Preserve this static report, the blank-run residual, the raw fold and the acquisition metadata together.
