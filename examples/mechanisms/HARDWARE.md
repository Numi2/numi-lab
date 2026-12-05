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

Download Data_set.xlsx as SOURCE/force.xlsx. The vertical bare-plate experiments dropped a 2 kg medicine ball from 0.61 m and 1.39 m onto a Kistler 9286AA sampled at 5 kHz. Fit the two compliant contact coefficients on the lower height only, freeze the file, then run both heights. Each group contains 60 trials. The published group mean trims the highest and lowest two. The report also gives the range and RMS error over all 60 peaks. The numerical slope uses the 10 N onset threshold and the time from the first above-threshold sample to peak. The workbook provides per-trial summary measurements. Time-resolved impact impulse and tool or gripper forces require separate recordings. [Workbook](https://osf.io/utcpd/) · [Experimental methods](https://doi.org/10.1371/journal.pone.0293959)

~~~sh
python hardware_force.py fit "$SOURCE" "$SOURCE/contact-fit.json"
python hardware_force.py verify "$SOURCE" "$OUT/force" --cli "$CLI"
~~~
