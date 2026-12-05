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
