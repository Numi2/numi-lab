# Recorded servo and normal-force benchmarks

Both commands run the installed Mac application through its public import, run and replay interfaces. The numerical reference uses a separate MuJoCo 4.1.0 Python process. Supply the path to the app's Contents/MacOS/metalrobo_task_rollout as CLI. Python dependencies are mujoco==4.1.0 and numpy. The force calibration also uses scipy.

## UR5e hardware

Put the original space-delimited recording in SOURCE/original, and the Menagerie universal_robots_ur5e directory, including scene.xml and assets, in SOURCE/xml. The runner checks the recording and XML hashes and only edits the starting keyframe. [RTDE recording](https://github.com/INTO-CPS-Association/DTaaS-examples/blob/c58082806fe6a8aca6c9abdeee1c0ca8b721206b/data/flex-cell/input/physical_twin/ur5e_actual.csv) · [UR5e model](https://github.com/google-deepmind/mujoco_menagerie/tree/eea4c7431b63da8278b0ff31638e0b0e941cec0e/universal_robots_ur5e)

~~~sh
python hardware_servo.py "$CLI" "$SOURCE" "$OUT/arm"
~~~

The initial 401 samples reproduce the eight-second holding error. Rows 400–1195 form a second run initialized once at the boundary. The model uses target_q and, when mapped, target_qd. Encoder positions are used for scoring and the initial state. Gravity feedforward is calculated at each simulated pose. All actuator gains, force limits and inertias come from the model. The predeclared comparisons use held commands. Interpolating the continuous command trajectory is an additional comparison on the same recording. The report includes all joints, encoder excursions, target-to-encoder differences, aligned samples and independently replayable documents.

## Force hardware

Download BDS00001.txt, BDS00013.txt and BDS00028.txt into SOURCE from BDS/data. The three quiet-standing recordings each contain 6,000 vertical force samples from a 100 Hz force platform. BDSinfo.txt supplies the independently measured mass for each run. A rigid body is initialized at its computed equilibrium on a plane. Score the upward normal force against the entire measured Fz channel. The zero-load and 10% excess-mass predictions quantify the sensitivity of this test. [BDS data and dictionary](https://github.com/BMClab/datasets/tree/966a232eea2fea9c4a533c69af8e7968983cca4b/BDS) · [Experimental methods](https://peerj.com/articles/2648/)

Download Data_set.xlsx as SOURCE/force.xlsx. The default fit identifies a speed-dependent material profile at both measured heights. Each group has 60 trials. The reported mean drops the two highest and lowest readings. The published slope uses the force and time at the first sample strictly above 10 N. The report also records the historical fixed-10-N slope. The fit-legacy action reproduces the original low-height-only coefficient format, and verify accepts existing calibration files. [Workbook](https://osf.io/utcpd/) · [Experimental methods](https://doi.org/10.1371/journal.pone.0293959)

~~~sh
python hardware_force.py fit "$SOURCE" "$SOURCE/contact-fit.json"
python hardware_force.py verify "$SOURCE" "$OUT/force" --cli "$CLI"
~~~

## Impact onset and surface response

From this directory, pass the original workbook, one of the two supplied profiles, the installed CLI and an output directory. Each run writes eight independently replayable workbenches and a JSON report. The force model solves the first part of free fall analytically. It takes 12.5 µs steps through impact and evaluates all 16 sampling phases of the 5 kHz plate. The report includes the phase range and the result at half the integration step.

~~~sh
python impact_contact.py "$SOURCE/force.xlsx" force_profiles/measured-materials.json "$CLI" "$OUT/impact"
python impact_contact.py "$SOURCE/force.xlsx" force_profiles/low-height-transfer.json "$CLI" "$OUT/transfer"
~~~

The measured-material profile fits two drop heights per surface. To regenerate it, run the following command. Stiffness and damping vary with incoming speed through a power law between the measured heights. The transfer profile identifies that speed dependence on the bare plate, fits each covering only at 0.61 m and reserves the three high covering groups for testing. Transfer to Astroturf overpredicted peak force by 14.1%. The workbook stores separately sorted group summaries. It cannot identify an individual trial's force-time history. [Methods](https://doi.org/10.1371/journal.pone.0293959) · [Workbook](https://osf.io/utcpd/)

~~~sh
python fit_impact_contact.py "$SOURCE/force.xlsx" force_profiles/low-height-transfer.json "$OUT/refitted.json"
~~~

A retrospective leave-one-surface-out study estimates the two speed exponents from the other three materials using their low-height damping ratios. Its worst high-drop peak and rise-rate errors are 4.34% and 6.44%. The original vinyl, Sportflex and Astroturf transfer results remain in the first study.

~~~sh
python impact_transfer.py force_profiles/low-height-transfer.json force_profiles/measured-materials.json "$OUT/cross-material.json"
python impact_contact.py "$SOURCE/force.xlsx" "$OUT/cross-material.json" "$CLI" "$OUT/cross-material"
~~~

## UR5e contact recordings

The normal-axis model takes the programmed force magnitude and the recorded digital contact flag. It simulates the response of the 0.58 kg tool/controller at 50 Hz. Scoring uses the original OptoForce timestamps within each acquisition segment. A pause longer than 50 ms starts a new document. The recorder maps measured forces to the named contact. Only the 75 cm reach supplies calibration for the dynamics and steady response. Compare the other eight reaches with the same coefficients. The results JSON includes per-event peak and plateau errors, the ideal setpoint baseline and the separate MuJoCo result. The zip contains every segment of all 90 source recordings. [Experiment](https://www.mdpi.com/1424-8220/26/5/1709) · [Original numeric figures](https://gitlab.com/kair_robotics/pomiary_sila/-/tree/900d505168bdca221b8c88a106ceef80222f6e16/time_plots)

~~~sh
python force_hardware/toolstudy.py eval "$SOURCE/time_plots" force_profiles/tool-normal.json "$CLI" "$OUT/tool"
python force_hardware/replay.py "$CLI" "$OUT/tool/tool-workbenches.zip" "$PEER_ZIP" "$OUT/replay.json"
~~~

## Robotiq 2F-140 grip force

The optical estimator uses DIGIT images from one jaw and scores force against a PapillArray on the opposite jaw. In a working directory containing the original archive named digit.zip, use the scripts below with D set to the absolute path to force_hardware. Preprocessing requires Pillow and NumPy. Training also requires scikit-learn, SciPy and joblib. The portable model needs NumPy for inference. The first force field is the published ground truth. Sample IDs align images with their labels and are excluded from inference. The author split reserves two indenters for development and two for testing. [Dataset and code](https://aurova.ua.es/force_tactile/) · [Acquisition method](https://arxiv.org/html/2410.22825v1)

~~~sh
python "$D/preprocess_jaw.py" train dev
python "$D/spatial_jaw.py" train dev
python "$D/jaw_eval.py"
python "$D/jaw_spatial_fit.py"
python "$D/jaw_portable.py" export
python "$D/preprocess_jaw.py" test
python "$D/spatial_jaw.py" test
python "$D/jaw_portable.py" test
~~~

For static command-based validation, supply Robotiq's Universal Robots manual dated February 26, 2024. PyMuPDF and Pillow extract visible 2F-140 curve segments from figures 4-2 through 4-7. Overlapping curves whose colors cannot be identified contribute no samples. Four register values per speed/material anchor the endpoint model. The normalized register response for each interior check uses other materials, with the speed and metal/elastomer family when available. The reduced symmetric fixture accepts only the predicted drive efforts. The exported recording contains separately simulated left and right contact channels. Dwell times in this study are authored. The reference reports static load-cell readings. [Manufacturer's test and curves](https://s3.amazonaws.com/com-robotiq-website-prod-assets/website-assets/support_documents/document/Robotiq_2F-85_and_2F-140_Instruction_Manual_Universal_Robots_20240226.pdf#page=58)

~~~sh
python "$D/gripper_chart.py" extract robotiq.pdf jaw-registers.csv
python "$D/gripper_chart.py" score jaw-registers.csv
python "$D/register_transfer.py" jaw-registers.csv jaw-register-results.json jaw-register-transfer.json
python "$D/jaw_bench.py" "$CLI" jaw-register-transfer.json "$OUT/jaw-static"
python "$D/check_results.py" "$OUT/impact/impact-results.json" "$OUT/tool/tool-results.json" jaw-test-result.json "$OUT/jaw-static/jaw-static-results.json"
~~~

## Transferring the impact response to another surface

The backing-aware profile uses the measured 0.61 m drop and layer thickness for the target. Three other materials supply the speed response. The 1.39 m target drop is reserved for scoring each fold. At a 3.125 µs integration step, worst high-drop errors across the four previously studied surfaces were 4.684% for published rise rate and 2.529% for peak. The alternate fixed-10-N convention gave 5.671% on bare plate. A new material still needs independent validation. The original three-argument transfer command reproduces the earlier damping-ratio model. [Smith and Ditroilo](https://doi.org/10.1371/journal.pone.0293959)

~~~sh
python impact_transfer.py force_profiles/low-height-transfer.json force_profiles/measured-materials.json "$OUT/backed.json" --workbook "$SOURCE/force.xlsx"
python impact_contact.py "$SOURCE/force.xlsx" "$OUT/backed.json" "$CLI" "$OUT/impact"
~~~

## Replaying measured gripper closure

The Robotiq 2F-85 study uses encoder aperture and the HBM S9M/500 N load cell with ClipX readout. Patni and colleagues list a Kinova Gen3 for the 2F-85 setup. Seven recordings calibrate parallel elastic, relaxation and sliding elements for black and white foam. The native fixture receives branch extensions derived from the encoder. The recorded contact channel measures the compressive load through the specimen. A second run can estimate one stiffness multiplier from the first complete squeeze and release. Its scoring starts at 34 s, beyond the samples used to register clocks or fit that multiplier. Two manual-speed files omit encoder timestamps and use an assumed 100 Hz cadence. [Methods](https://doi.org/10.1007/s00170-024-13678-6) · [Data](https://osf.io/dxsg8/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Across the six scored recordings, the fixed material passed the waveform limit six times and the peak limit twice. After one setup squeeze all six passed both limits. Waveform RMS ranged from 2.70 to 4.41 N and worst absolute peak error was 14.05%. The six include two exploratory manual-speed captures. These comparisons use later cycles on the same two fixtures.

Run these commands from examples/mechanisms with NumPy, SciPy and MuJoCo 4.1.0. CLI is the path to metalrobo_task_rollout in the Mac app. The fetcher verifies each source against its SHA-256 before installation. The force profile can be regenerated with foam_material.py, passing the downloaded source directory and an output JSON path.

~~~sh
python force_hardware/fetch_force_recordings.py foam "$SOURCE/foam"
python force_hardware/foam_native.py "$SOURCE/foam" force_profiles/foam-compression.json force_profiles/foam-sources.json "$CLI" "$OUT/fixed"
python force_hardware/foam_native.py "$SOURCE/foam" force_profiles/foam-compression.json force_profiles/foam-sources.json "$CLI" "$OUT/calibrated" --commission
python force_hardware/check_transfer.py "$OUT"
~~~

For a single-clock capture, supply a CSV containing time_s, aperture_mm and normal_force_N. Use measured jaw separation and an independently tared contact load on a common clock. Supply a continuous segment of at most 100 s with gaps of at most 20 ms. Output includes the replayable Closure.numibench and the measured force, Numi prediction and MuJoCo result at 100 Hz. Adding --commission uses one complete squeeze within the first 18 seconds and scores the remainder. The supplied profiles cover only the two measured foam fixtures.

~~~sh
python force_hardware/replay_aperture.py capture.csv force_profiles/foam-compression.json white_foam "$CLI" "$OUT/capture"
~~~

## UR5e bilateral contact timing

PoseIt records a Weiss WSG-50 on a UR5e. The estimator learns an aperture threshold from ten training grasps and predicts contact independently of the held-out pads' readings. Each pad is evaluated against its 84 raw taxels using observed whole-second bins. Reports include thresholds of 30, 100 and 200 counts, false contacts, missed contacts, first and last observed contact error, pad activity and missing bins. The two manifests contain the pilot's nine test recordings and a subsequent replication on 31 different recordings. Some closing jaws produce little or no signal on one or both pads. Each pad's response and the independent load-cell benchmark have different physical units. [Kanitkar, Jiang and Yuan](https://arxiv.org/abs/2209.05022) · [PoseIt data, CC BY-SA 4.0](https://github.com/Robo-Touch/PoseIt/tree/5e290eb024f25b1f4aa602724e6869e512aca434)

~~~sh
python force_hardware/fetch_force_recordings.py poseit "$SOURCE/poseit"
python force_hardware/pose_contact.py "$SOURCE/poseit" force_profiles/poseit-split.json "$OUT/pose-pilot"
python force_hardware/pose_contact.py "$SOURCE/poseit" force_profiles/poseit-replication.json "$OUT/pose-replication"
~~~

## UR5e and Robotiq 2F-140 through closure

The AUROVA supplementary video shows ten grasps with an exterior view of the two jaw housings and a time-stamped PapillArray normal-force plot. The example pairs measured housing travel with the orange ground-truth curve in newtons. Each CSV retains the optical closure, a second tracker for sensitivity checks, the measured force and gaps in the plotted reference. The manifest identifies the source frames, scale checks, source clocks and hashes. [Study and video](https://aurova.ua.es/force_tactile/) · [Acquisition methods](https://arxiv.org/abs/2410.22825)

The reduced fixture infers when the closing jaws slow against the object, then ramps motor effort. Further inward jaw travel relieves part of the spring compression. The native solver applies that effort to the jaw and reports the resulting pad contact. The measured fingertip force is used only for scoring and workbench inspection. Optical travel is expressed in projected housing widths. The footage supplies a display clock and leaves the hardware synchronization error unknown.

Run from examples/mechanisms with NumPy and MuJoCo 4.1.0. Each object produces comparison.csv, a full replay and a Measured contact workbench with clickable errors for the uninterrupted measured prefix. Later measured intervals remain in the CSV. The first command uses one calibration from five objects. The second uses a separate calibration for each object, fitted on the other nine.

~~~sh
python force_hardware/aurova_closure.py force_profiles/aurova-closure "$CLI" "$OUT/aurova-fixed"
python force_hardware/aurova_closure.py force_profiles/aurova-closure "$CLI" "$OUT/aurova-excluded" --object-held-out
~~~

On signed Mac build 0.5.7 (33), the object-excluded comparisons gave a median waveform RMS error of 0.74 N, a worst RMS error of 1.69 N and a worst peak error of 1.87 N. The median 10–90% mean loading-rate error was 9.2%, with a worst error of 19.0%. The fixed five-object calibration reached 0.85 N mean RMS on the five evaluation objects. Its green-toy peak was 9.32 N against 7.35 N measured. These ten published examples informed model development. They support a retrospective check of the camera-driven fixture. Encoder-driven force validation on a fresh physical trial remains open.

### Percent-error targets and new encoder captures

The following command checks each object's mean 10–90% loading rate and the green toy's peak against strict percentage limits. It writes every result to `scores.json` and each individual decision to `qualification.json` before returning a failure if any target is missed. The shipped profile exceeds the 1% target on all ten loading rates.

~~~sh
python force_hardware/aurova_closure.py force_profiles/aurova-closure "$CLI" "$OUT/grasp-targets" --object-held-out --max-loading-rate-error-pct 1 --peak-error-limit 2 1
~~~

For a new 2F-140 acquisition, supply synchronized `time_s,aperture_mm,normal_force_N` columns. Record the actual jaw opening and an independent, tared normal-force channel. Start with 250 ms of open jaws and include a single grasp. Supply a separately measured conversion between millimeters of jaw closure and the camera calibration's projected housing width. The command holds that scale and the published motor calibration fixed, drives the fixture from past encoder samples, and scores the force at its acquisition timestamps. The report includes input and calibration hashes. Timestamp monotonicity is checked in software. The instrument record must establish clock synchronization.

~~~sh
python force_hardware/encoder_grasp.py "$CAPTURE" force_profiles/aurova-closure/manifest.json "$CLI" "$OUT/encoder-grasp" --mm-per-housing-width "$MM_PER_HOUSING_WIDTH"
~~~

For a strict loading-rate check, append `--max-bracketed-rate-error-pct 1`. The report varies the two measured threshold-crossing times within their acquisition intervals while holding measured amplitude fixed. It reports the smallest and largest resulting error. Passing requires the entire range to fall below the requested limit. A range that straddles the limit is unresolved and the command returns a failure status. This checks timing resolution only. Load-cell calibration, force bandwidth and clock alignment require separate instrument evidence.

### Check repeatability of the displayed loading rate

Pass `--chart-readings force_profiles/aurova-closure/chart-readings.json` to the closure benchmark to score each grasp against multiple views of its measured 10–90% loading event. The original score and every object holdout stay available. Together with `--max-loading-rate-error-pct 1`, the command requires agreement within 1% with the nominal trace and every supplied view. The 143 eligible chart windows come from the same ten grasps. For the dice, printed-axis readings range from 30.06 to 32.02 N/s. The smallest possible worst error against these two readings is 3.15%. This measures agreement between video readouts. A timestamped load-cell trace provides a separate physical reference.

### Reconstruct recorded loading from independent tactile force

For a completed grasp with a separate calibrated tactile estimate, pass `--recorded-tactile-slew DIRECTORY --tactile-calibration-rms-n RMS` to the benchmark. Supply one `OBJECT_ID.csv` per object with `time_s,digit_estimated_normal_N`. The encoder check accepts the same options with a single CSV file. Both sensors use elapsed time from the start of the recording. Keep missing optical observations blank and supply the independently measured RMS of the force calibration in newtons. Preserve the separate load-cell file for scoring.

The offline estimator compares the duration of three portions of the tactile rise to the motor's predicted peak. It limits upward motor effort when the discrepancy exceeds the supplied force uncertainty. Each score records the input hash, estimated slew and whether the limiter engaged. The computation uses the complete recorded event.

With two separately reconstructed optical force traces, add `--reconcile-tactile-rates` to a run that already supplies `--digit-estimates`, `--recorded-tactile-slew` and `--tactile-calibration-rms-n`. The estimator compares their absolute rates on the recorded clock. When the two estimates support a peak correction, it rescales the effort. When they support a change in duration beyond the supplied uncertainty, it retimes the initial loading segment using the original jaw sample interval. When both open-jaw tares independently indicate a peak bias greater than twice the calibration RMS, it can correct peak and rate together. Existing limited grasps keep their effort. The score includes both input identities, rates, decision and correction where applicable. Both optical inputs may come from the same camera. Independent jaw load-cell measurements remain the physical reference.

For a calibrated 2F-140, append `--linkage-response PATH/TO/linkage-response.json` to the same command. On a bench run the bundled `force_profiles/aurova-closure/linkage-response.json` uses the historical median object dimensions as approximate contact widths and excludes the scored object from its response fit. Encoder mode reads the observed aperture at simulated load onset and uses the pooled profile. The local linkage Jacobian comes from the factory finger dimensions. The loader applies its timing change only if both optical estimates support the complete change in rise duration. The profile should be evaluated on an independent capture for the gripper and pads in use. [Robotiq 2F-140 geometry](https://github.com/robotiq/robotiq-ros/blob/2aa9724d6f74a24595ae1eadd9eae0176d447966/grippers/robotiq_description/urdf/robotiq_2f_140.xacro)


### Estimate normal force from recorded DIGIT images

With Python 3.11 or newer, Pillow and NumPy, fit an optical force profile on the original AUROVA ZIP. The command checks the archive hash, fits only on training images and selects regularization on development images after removing exact image overlap with training. The profile combines absolute force and force differences between adjacent indenter image IDs. Development data set the mixing weights separately for native and compressed images. The test command scores the original test images. For new captures, provide a CSV with `time_s,image` and paths to native 240 × 320 DIGIT RGB frames in the calibrated orientation. The output reports signed sensor estimates in newtons at the original timestamps, including baseline error. Use the encoder workflow above for a prediction driven by jaw motion. [AUROVA dataset and study](https://aurova.ua.es/force_tactile/)

~~~sh
python force_hardware/digit_force.py fit "$SOURCE/force_digit_dataset.zip" "$OUT/digit-profile.json"
python force_hardware/digit_force.py evaluate "$SOURCE/force_digit_dataset.zip" "$OUT/digit-profile.json"
python force_hardware/digit_force.py estimate "$OUT/digit-profile.json" frames.csv "$OUT/digit-force.csv"
~~~

The Mac app includes this workflow in `Contents/Resources/GripperCalibration`. Run its `grip-calibration --help` for the installed commands. Set `NUMI_GRIP_PYTHON` to the Python interpreter containing the dependencies. The installed `benchmark` command uses the app's own solver and bundled reference recordings. Open the resulting `.numibench` file in Numi Lab to inspect the replay.

On images extracted from video, pass `--view display` to `estimate`. To run a sensor-assisted grasp, supply the resulting CSV to `encoder_grasp.py --digit-estimates FILE`, or supply a folder with one `OBJECT_ID.csv` per recording to `aurova_closure.py --digit-estimates FOLDER`. Use the same elapsed clock for the images and jaw signal and capture 250 ms with the jaws open. The motor drives initial loading. As load approaches stall, the calibrated fingertip reading limits the inferred squeeze. An independent load-cell channel scores the result. The green toy reached 7.364 N against 7.352 N on the published recording. Its 10–90% loading-rate error was 4.32%.

Add `--detect-drive-stop --object-held-out` to the grasp benchmark to infer when the drive stops taking up jaw travel. Each object's calibration excludes that recording. Combined with `--digit-estimates`, green-toy peak and loading-rate errors were 0.154% and 0.402%. Across all ten objects the median rate error was 4.36% and the worst was 25.77%. The standard sensor-assisted model gave 9.20% and 18.94%. For a new encoder recording, `--drive-stop-profile force_profiles/aurova-closure/drive-stop.json` selects the fit on all ten original objects. It requires the same base calibration. Accuracy on a fresh 2F-140 acquisition remains open.

### Commission the 2F-140 drive on a recorded setup

Fit the motor's effort ceiling and loading slew from one or more synchronized encoder and independent load-cell captures at known, repeatable gripper settings. Keep the mechanical contact fixture and jaw-stall detector fixed. Each recording contributes its peak and 10–90% loading rate with equal weight in relative terms. Fit with SciPy, save the result, then apply that profile to a separate capture with the same physical jaw scale.

~~~sh
python force_hardware/calibrate_grip_effort.py force_profiles/aurova-closure/manifest.json "$OUT/drive-profile.json" "$CALIBRATION_LOG" --mm-per-housing-width "$MM_PER_HOUSING_WIDTH"
python force_hardware/encoder_grasp.py "$SEPARATE_LOG" "$OUT/drive-profile.json" "$CLI" "$OUT/grip-check" --mm-per-housing-width "$MM_PER_HOUSING_WIDTH" --max-bracketed-rate-error-pct 1 --max-peak-error-pct 1
~~~

The profile records the base-model hash, both gain ratios, a digest of each capture's parsed samples and the fitting error for each input. A calibration replay remains available for inspection. Scoring those same samples with a strict target returns a failure status. A different digest alone cannot establish that a recording came from a different physical trial. Preserve the grip settings, instrument timestamps, original files and trial identifiers with the profile.

On the ten AUROVA demonstrations, individually identifying the ceiling and slew from each measured force trace reproduces that trace's peak and mean loading rate. The gains vary across grasps and are unavailable in the original camera data. Object-excluded testing is necessary to establish accuracy for unknown settings.


### Independent compression-machine recording

The CTU workbook records both crosshead positions and two load cells on one clock. For the RP1725 specimen, fit the first loading stroke at 10 and 50 mm/s, then predict the separate 30 mm/s acquisition using its crosshead travel. Each force channel is zeroed against its initial preload. The scoring reference is their mean. This fixture describes loading of the foam between two 59 mm square plates. [Raw workbook](https://osf.io/download/crujp/) · [Instrument and geometry](https://osf.io/download/g6pjf/)

~~~sh
curl -fL https://osf.io/download/crujp/ -o "$SOURCE/ctu-compression.xlsx"
python force_hardware/ctu_compression.py fit "$SOURCE/ctu-compression.xlsx" "$OUT/ctu-model.json"
python force_hardware/ctu_compression.py test "$SOURCE/ctu-compression.xlsx" "$OUT/ctu-model.json" --cli "$CLI" --out "$OUT/ctu-held-out"
~~~

Install openpyxl in addition to NumPy and MuJoCo 4.1.0 for the workbook reader. On the held-out stroke the predicted loading rate was 24.331 N/s and the two-cell mean was 24.383 N/s. The peaks were 26.931 N and 27.069 N. The peak and rate errors were 0.509% and 0.216%. This is an independent fixture and specimen. Fresh Robotiq force qualification remains open.

To reproduce the eight-specimen comparison, fit each specimen from its 30 and 80 mm/s acquisitions. Freeze that model file before evaluating the independent 50 mm/s acquisition. Each specimen uses the common travel available at all three speeds. The scores include both load cells, peak error, interpolated 10–90% rate error, the raw-sample timing check at 1%, native traces and the MuJoCo comparison.

~~~sh
python force_hardware/ctu_compression.py panel-fit "$SOURCE/ctu-compression.xlsx" "$OUT/ctu-panel-model.json"
python force_hardware/ctu_compression.py panel-test "$SOURCE/ctu-compression.xlsx" "$OUT/ctu-panel-model.json" --cli "$CLI" --out "$OUT/ctu-panel"
~~~

## UR5e and Robotiq 2F-85 contact timing

The GBTI demonstrations provide a measured closure register and a separately timestamped fingertip signal. The recorder stores the sensor values directly. Keep the readout in its original units until a calibration for that sensor is available. Users 1 and 2 fit the model, User 3 selects the readout, and User 4 supplies fifteen held-out grasps. Supply the original HDF5 archive with Python 3.11 or newer, h5py, NumPy, SciPy and MuJoCo 4.1.0. [Raw recordings](https://github.com/brenhertel/GBTI-Grasping-Dataset/tree/fbd65dde7171f46e2c5da25477d8b8070af4e0fb) · [Study](https://arxiv.org/abs/2607.09515)

~~~sh
curl -fL https://raw.githubusercontent.com/brenhertel/GBTI-Grasping-Dataset/fbd65dde7171f46e2c5da25477d8b8070af4e0fb/Grasping_Demos.h5 -o "$SOURCE/Grasping_Demos.h5"
python force_hardware/gbti_contact.py "$SOURCE/Grasping_Demos.h5" "$OUT/gbti" --cli "$CLI"
~~~

All fifteen held-out grasps are included in scores.json. Across the cube and plate the median onset error was 60 ms, and the five cube releases were early by a median of 1.00 s. In each of the five fourth-user mug recordings the raw channel equals −645 for over 92% of the original samples. The published downsampled data reproduce the anomaly. On the full split, balanced loaded/unloaded classification accuracy was 87.4%. The tared readout and the simulated reaction have separate units.
