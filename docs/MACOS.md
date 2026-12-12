# Numi Lab for Mac

Numi Lab runs on Apple silicon with macOS 26 or later. Expand the preview
ZIP and open **Numi Lab.app**. The app starts a PX4 X500 flight demo
with the bundled native engine, Metal shaders, and scene assets. The
preparation indicator stays visible while Metal initializes.

[Verified Mac progress through build 82](MAC_PROGRESS_2026-12-08.md) covers the Panda fold, measured engineering workflows, release timing and open hardware comparisons.

| Control | Action |
| --- | --- |
| Pause / Resume or Space | Hold the current frame and pause physics, or continue the run. |
| Restart or Command-R | Return the current simulation to its initial state and resume it. |
| Period while paused | Advance one control tick. |
| Inspect, View → Simulation State, or Command-I | Show accepted state, select a coordinate or contact force to plot, and collect CSV samples. |
| Drag, Shift-drag, scroll | Orbit, pan, and zoom the camera while running or paused. |
| Reset View, R, or Command-0 | Return to the scene's authored camera. |
| Command-W or Command-Q | Close the simulation and exit the app. |

**File → Show Scene Library** opens `~/Library/Application Support/Numi Lab/Scenes`.
Copy a compiled Numi Window catalog there with its asset folders intact, then
reopen the app. The app adds the catalog's robot, environment, and task options
to the toolbar. Compatible policy packs can live in the sibling `Policies`
folder. Use the [source viewer](NUMI_CLI.md) for building catalogs and training.

The **Open** toolbar button and **File → Open Model or Project** both import a fixed-base URDF with its optional
same-name SRDF or a supported MuJoCo MJCF XML model. Cooked scenes are stored
in the scene library. **File → Edit Experiment** saves a new copy with its own gravity,
friction, and effort amplitude. **File → Export Robot Project** creates a
portable `.numiproject` package with the source, assets, settings, native
packs, and recorded replays. Open it to compile the project into the local library. Each project
must include a movable, actuated joint with a positive authored effort limit
and at least one visual. Relative OBJ, STL, and GLB meshes must live under
the URDF directory. Visual primitives support box, sphere, and cylinder.
Collision meshes use closed convex OBJ or STL. Start with **Bench Pendulum**
from the robot selector.

### Thermal, electrical and coupled experiments

In the toolbar choose **New Experiment** and select **Heat Transfer**, **RC Circuit**, or **Circuit with Heating**. You can also find them in **File**. The starting experiment runs when it opens. Select a node in the plot and drag the sample slider to inspect its value and time. Editing a parameter clears the previous result. Choose **Run** to compute the changed experiment. Return to the flight or robotics window and press **Resume** to continue it.

Use **Add Node** and **Add Connection** to build your own topology. For heat transfer, set temperature in °C, capacity in J/K, constant heat input in W and resistance in K/W. For circuits, set node voltage in V, capacitance to ground in F, injected current in A and resistance in Ω. Check **Fixed** for an ideal boundary. Enter zero capacity for an algebraic junction whose value is solved from its connections. In a coupled experiment, choose **Resistor heat to** to send the electrical loss into a thermal node. Several resistors can heat the same node.

**Save As** writes an editable `.numinet` document. Reopen it from Finder or **Open Model or Project**. **Export CSV** saves all nodes at every step, including the initial state. **Verify CSV** recomputes the current experiment and compares each sample and channel label with the exported trace.

Saving a network after **Compare measurements…** embeds the original sensor CSV and its column setup in the `.numinet` file. All CSV columns travel with it, including unused columns. Open the file on another Mac to rerun the model and inspect the same readings. **Inspect errors → Export original CSV…** restores the exact source bytes. Removing the recording and saving produces a model-only file. Measured network files require build 78 or later.

From the installed app, `--attach-network-recording MODEL CSV OUTPUT.numinet` accepts an optional `--mapping SETUP.json`. Run `--compare-network OUTPUT.numinet` to recompute the comparison or `--export-network-recording OUTPUT.numinet RESTORED.csv` to extract the logger file.

**Open** also accepts text SPICE `.cir` netlists with a title, positive resistors, grounded capacitors, independent constant current sources, grounded DC voltage sources, one `.tran STEP STOP [UIC]` and `.end`. Engineering suffixes include `m` for milli and `meg` for mega. With UIC, capacitor IC values set the starting voltage. Otherwise Numi solves the DC operating point first. Unsupported devices and directives report their input line. To try an RC charge, save the following as `charge.cir` and open it.

```spice
Capacitor charge
V1 supply 0 DC 5
R1 supply output 1k
C1 output 0 100u
.tran 1m 500m UIC
.end
```

The native CPU solver uses fixed-step backward Euler. It factors each domain's conductance and capacity matrix once. For one-way electrothermal coupling, it evaluates resistor power from the accepted end-of-step voltage and applies it to the thermal solve. Resistances and capacities remain constant. Halve the timestep to estimate integration error. Network projects currently support up to 64 nodes, 512 links and 10,000 time intervals. These are lumped models. Spatial heat diffusion meshes, semiconductor devices and temperature-dependent electrical feedback require additional physics.

```sh
numi="/Applications/Numi Lab.app/Contents/MacOS/metalrobo_task_rollout"
"$numi" --new-network electrothermal heater.numinet
"$numi" --run-network heater.numinet heater.csv
"$numi" --verify-network heater.numinet heater.csv
```

### MJCF support

Use an `.xml` file with named bodies, explicit mass and inertia, up to one
hinge or limited slide per body, and at least one direct joint motor with
positive scalar gear and symmetric control limits. The importer preserves
joint pivots, quaternion orientations, limits, actuated-joint damping, and
the authored downward gravity and timestep. A single top-level floating
articulation can use `freejoint` or `joint type="free"`. Local includes and
nested defaults can supply supported joint, geom, and motor attributes.
Local convex OBJ and STL meshes support per-axis scale. The timestep must
divide the 20 ms control period into 1–100 equal substeps. Body geoms can be
boxes, spheres, and cylinders with standard collision masks or both masks
set to zero for visual-only geometry. An optional horizontal world plane at
Z = 0 uses Numi's ground contact. The viewer still shows its stage grid for
models without a colliding ground.

The Apple silicon app also opens the stock MuJoCo Menagerie UR5e arm and its
floor scene in Finder or **File → Open Model or Project**. This path uses
MuJoCo 4.0.1 to resolve the MJCF during import. In build 16, a single
supported fixed-base, six-hinge servo arm runs on Numi's double-precision
Apple silicon CPU solver. It uses articulated inertia, saturated drives,
joint limits, capsule and cylinder contacts, and coupled friction pyramids.
The Metal viewer consumes the accepted poses. Multiple environments,
unsupported mechanisms, forced Metal runs and existing Metal replays use the
Metal task graph. Position servo commands preserve their authored ranges, units,
home pose and torque caps. The replay timeline shows the fraction of the
torque limit reached by the most heavily loaded drive. The project retains
original XML, meshes and the supplied model license in `source/authored`.

On the Apple M6, build 16 ran 21 paired trials per wrist motion against the
native MuJoCo 4.0.1 reference. Each post-load rollout executed four simulated
seconds in 2,000 steps. The table reports warm medians and errors across all
200 controls.

| UR5e wrist motion | Numi (ms) | MuJoCo (ms) | Speedup | Peak joint error (°) | Floor force RMS error (N) | Peak torque error (N·m) |
|---|---:|---:|---:|---:|---:|---:|
| oblique | 0.714 | 4.498 | 6.30× | 0.0001606 | 0.0001456 | 0.0005907 |
| fast-entry | 0.728 | 4.971 | 6.83× | 0.0000112 | 0.0000299 | 0.0001390 |

The M4 Pro and M6 produced byte-identical joint, observation, torque and
contact traces across nine motions. Each Mac verified originals and branches
recorded on both hosts. The M6 viewer rendered both 200-control wrist
checkpoints. [Timings, physics traces and replay evidence](https://github.com/Numi2/numi-lab/releases/tag/v0.5.7-build16)

Build 15 ran nine 200-control stock UR5e trajectories on an M4 Pro and an M6.
Every corresponding joint-state, observation, torque, contact and floor-force
export matched byte for byte. In the oblique wrist press, the peak joint
difference from MuJoCo 4.0.1 fell from 16.518° in build 14 to 0.00182°.
Summing every normal reaction against the floor on both engines gave 42.985 N
RMS error in build 14 and 0.00292 N in build 15. The formerly reported 50.51 N
used the largest native contact against the sum of reference contacts.

In a faster entry into sliding contact, build 15 differed by 0.00208° at the
worst joint, 0.02461 N RMS in total floor force, and 0.456 N·m at the largest
drive-torque transient. Coupled friction pyramids can use up to 640 solver
sweeps. An entire stationary impulse sweep can terminate the iteration early.
The optional `tests/numi_mac_ur5e_contact_oracle.py` checks the oblique press
and three additional slides plus two arm self-collisions against pinned MuJoCo 4.0.1. These are
engine-to-engine comparisons on the stock floor scene.

The native importer reports the
unsupported rolling contact on the stock Go2 and tendon and closed-link
constraints on the stock Robotiq 2F-85.

Normalized action rows follow the MJCF motor declaration order. The project's
`project.json` lists each channel's joint, effort limit, and authored motor
name when present. When recooking an older project, use the regenerated
channel map to align existing action clips.

For joint couplings, `equality/joint` accepts two independent hinge coordinates
or two independent slide coordinates of the same type and a zero-offset linear
ratio. The [four-bar fixture](../tests/fixtures/workbench_four_bar.xml) uses
two couplings to close a parallelogram. Models that use Cartesian loop
constraints such as `connect`, custom contact parameters, or unsupported
elements report an error with the XML line that needs attention. Numi Lab runs
imported projects with its own Metal solver and contact model. Exported projects
keep a portable source model and the compiled packs. The [floating arm](../tests/fixtures/workbench_floating.xml)
and [pendulum](../tests/fixtures/workbench_pendulum.xml) can be opened directly.

**View → Export State Samples** writes up to the latest 300 samples, taken
about five times a second while the inspector is open. Headless
`--state-trace` and `--contact-trace` require `--chunk 1` and sample every
control tick. Contact readback reports the active contact count and strongest
normal force from the last accepted physics substep. Add `--contact-body NAME`
to restrict both values to a body. Use `--contact-force-trace forces.tsv`
with `--contact-body NAME` to export each contact's signed world-space force
and normal force in newtons. The forces act on the selected body and include
the tangential components. Sum the rows for each tick and opposing body to
measure its net contribution. The
[Python experiment API](#script-a-run) can compile and run the same project.

Choose the pinned MuJoCo Menagerie `panda.xml` or `scene.xml` in the regular
**File → Open Model or Project** dialog to open the native Panda tabletop
workflow. Use **File → Edit Experiment** to vary the cube’s mass and static
friction in a separate project. Reopening an exported copy restores those
settings. The [Panda example](../examples/panda_tabletop/README.md) lists
the supported revision and the headless comparison commands.

## Replay a failure

Open a robot project and choose **Simulation → Record Authored Run**. Give
the recording a name and mark a control. The app runs the project's authored
action clip once from reset and stores the accepted trace in the project.
Panda recordings include cube contact forces and last-substep drive terms.

Choose **Simulation → Open or Verify Replay** to inspect a stored run.
Drag the timeline slider to an accepted control and choose **Replay** to
reconstruct and pause there. **Verify** reruns the clip and reports the
first differing trace and control, or the count and first control of
portable Panda reward rounding. **Branch** applies a single constant
actuator command after the selected control. Choose **Save Branch** to
verify the prefix and store the result, or **Preview Only** to try it in
the viewer. **File → Export Robot Project** shares the model and its
recorded runs and branches in one package.

The same commands are available from the app executable:

```sh
numi="/Applications/Numi Lab.app/Contents/MacOS/metalrobo_task_rollout"
"$numi" --record-replay "My Robot.numiproject" "Baseline"
"$numi" --verify-replay "My Robot.numiproject" RUN_ID
"$numi" --branch-replay "My Robot.numiproject" RUN_ID 15 1 0.2
```

The first command prints the run ID. Branch actuator numbers are one-based.
Use `--strict` with `--verify-replay` to require identical raw rewards.

Python's `metalrobo.replay` module records, verifies, and saves branches inside
the same project. A recorded run binds the action clip and physics packs to
accepted state and task observations, with optional contact vectors and the
compact solver's last-substep drive terms. The timeline shows the Panda arm's
tracking error and measured jaw contact load per control. A command at its
normalized limit and a solver drive term at its authored force or torque
limit are separate fields. Copy or export the whole `.numiproject` to share
the run. Checkpoints reconstruct solver history from the recorded reset and
action prefix. Panda verification requires exact state, actions, observations,
drive terms, contact forces and event flags. Across Apple GPUs, derived Panda
reward scores may differ by up to two Float32 representable values or round a
subnormal to zero. Verification reports those differences in
`replay_reward_rounding_count`. Use `verify_replay(..., strict=True)` to require
identical reward bytes too. Recordings retain their original evidence.
See the [Panda failure example](../examples/panda_tabletop/README.md#find-and-replay-a-grasp-loss).

The bundled X500 Flight Demo repeats a climb, turn, and descent from a
fixed camera. All four propellers follow the simulated motor speeds and
turn in their modeled directions. The viewer draws them at 1% speed so
their rotation is visible at the display frame rate. Pause or single-step
the demo with the same controls.

The Mac viewer renders at 1920 × 1080 on launch. Set
`NUMI_MAC_RENDER_720P=1` when launching the app executable from Terminal
to use 1280 × 720. Run with `NUMI_MAC_PROFILE_PLAYBACK=1` to log completed
presentations and simulation steps during continuous playback.

## Build and check

From the source checkout on Apple silicon with Xcode, CMake 3.28 or later,
and Ninja:

```sh
./tools/package_macos.sh /path/to/output
```

The command checks the packaged app on Metal before writing a signed
local-preview ZIP and a SHA-256 checksum. Its workbench checks use Python 3.10
or newer. Set `NUMI_MAC_TEST_PYTHON` to select an installed interpreter.
The default package includes precompiled Metal pipelines for the base M1
through M5 GPUs and a shader library for runtime compilation. To build a
smaller local preview that compiles pipelines on first use, configure CMake
with `-DNUMI_MAC_AOT_PIPELINES=OFF`.

The local preview uses an ad-hoc signature. For distribution with Gatekeeper,
set `NUMI_MAC_SIGN_IDENTITY` to a Developer ID Application identity and
`NUMI_MAC_NOTARY_PROFILE` to a configured `notarytool` Keychain profile.
The packaging tool submits, staples, and verifies that build.

For a separate signing Mac, copy the staged app there and run
`tools/sign_macos_app.sh "/path/to/Numi Lab.app" "$NUMI_MAC_SIGN_IDENTITY"`
on the copy. This signs the helper executables, dynamic libraries and app
with the signing Mac's certificate. Submit the signed app to Apple, staple
the accepted ticket and verify the copy extracted from the final ZIP with
`xcrun stapler validate` and `spctl --assess --type execute -vvv`.

After extracting the archive, run the native smoke check from a path outside
the checkout. It requires a logged-in macOS desktop and uses real Metal
simulation and presentation.

```sh
"/path/to/Numi Lab.app/Contents/MacOS/metalrobo_task_rollout" --check
```

The check waits for the first frame, restarts the simulation, verifies recovery
from an invalid scene selection, and renders each available bundled scene.

### Precompile pipelines for the base M6 GPU

For a build toolchain that supports `applegpu_g18g`, append that architecture to
`NUMI_MAC_GPU_ARCHITECTURES` at CMake configure time. With an older toolchain,
build the bake executable and inputs on the build Mac:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=26.0
cmake --build build --target numi_lab_macos_pipeline_inputs
```

Copy `build/metalrobo_numi_mac_bake_pipelines`, `build/shaders/MetalRobo.metallib`
and `build/shaders/NumiLab.mtlp-json` into one directory on a base M6 Mac. Run
the following there:

```sh
./metalrobo_numi_mac_bake_pipelines MetalRobo.metallib NumiLab.mtlp-json \
    MetalRobo-G18G.binary.metallib
shasum -a 256 MetalRobo.metallib NumiLab.mtlp-json > inputs.sha256
```

Copy the resulting archive and `inputs.sha256` back into one directory on the
build Mac. Package from the original build directory with
`NUMI_MAC_BUILD_DIR=build NUMI_MAC_G18G_ARCHIVE_DIR=/absolute/path/to/capture`
in the packaging command's environment. CMake checks both input hashes and
the GPU architecture before adding the capture to the offline archive.

Verify a fresh launch on the M6 with `NUMI_MAC_PROFILE_PIPELINES=1`. With the
app's cache absent and its user catalogs isolated, the viewer should report an
archive hit for every pipeline and promptly present its first frame.


## Script a run

```python
from pathlib import Path
from metalrobo.experiment import Experiment

experiment = Experiment.compile(
    Path("assets/window/bench-pendulum.urdf"),
    Path("My Pendulum.numiproject"),
    app=Path("/Applications/Numi Lab.app"),
    gravity=9.81,
    effort=0.12,
)
result = experiment.run(steps=200, state_trace=Path("state.tsv"))
print(result.stats["environment_control_steps_per_second"])
```

Supply `actions=[(0.1,), (0.2,)]` to drive a one-actuator project directly.
The native runner broadcasts each row across environments and holds the
last row when the sequence ends. A result from explicit action rows retains
the packed bytes in `result.action_clip` and records their SHA-256 under
`result.stats["action_clip_sha256"]`. Save the bytes with
`Path("actions.f32").write_bytes(result.action_clip)` and pass that path as
`action_clip` to replay them. Pass an MJCF XML path to the same
`Experiment.compile` call to run an imported MJCF model. The authored
gravity and timestep apply unless you pass `gravity` to `compile` or
`physics_substeps` to `run`. See the [matched MuJoCo fixture](../examples/bench_pendulum/README.md)
and [iOS target](IOS.md).

Export forces from a single environment with
`experiment.run(contact_body="mover", contact_force_trace=Path("forces.tsv"))`.
Use `action_stream` for distinct controls per world. Store little-endian
Float32 values in control, world, then actuator order. `outcome_trace` and
`observation_trace` return little-endian Float32 values in control, world,
then channel order. The run report supplies the channel names or width.
`drive_effort_trace` samples generalized drive terms on the compact solver
at the final physics substep of each control. Prismatic terms use newtons
and revolute terms use newton-metres.

### Design comparisons in the build 17 candidate

Open **File → Start Here** to open a model, try a design question or resume a saved study. In an edited network, **Compare designs** lets you choose a resistance and an output node. In an imported mechanical project, **File → Compare Designs** sweeps the scale applied to the entire authored command clip and tracks one actuated joint's position. Position commands are scaled about zero. The pinned baseline stays at its authored setting.

Use the engineering question, alternative values and upper limit to define a decision. The table evaluates the final or maximum signed value with units. The chart overlays the designs, a half-step baseline when available, and a matched reference when available. Each table row reports the maximum change at common sample times under timestep refinement. A single refinement provides a sensitivity estimate. For a single storage node with fixed boundaries and constant input, the network reference solves the linear differential equation analytically. The bundled pendulum baseline includes a separately generated MuJoCo 4.0.1 reference matched by source and command hashes and gravity.

**Add baseline data** accepts a two-column measured or reference CSV. Use headers such as `time (s),value (rad)`. The comparison uses linear interpolation over the common time interval and displays the sample count, RMS and maximum discrepancy. Imported reference data keep their filename and remain separate from measured data in the saved study.

**Save Study** writes a portable `.numistudy` containing the source, settings, curves, imported data and decision criterion. Mechanical studies carry the source assets and control clip, so the recipient can compile the model and rerun it without the sender's project folder. **Reproduce from model** checks all native, refined and analytical samples, with absolute tolerances of 0.0001 in the selected joint unit for mechanics and 1e-10 in the output unit for networks. An imported external reference travels with the study. Rerunning the external tool or instrument is a separate operation.

The [private pilot protocol](../examples/mac_pilot/README.md) records user-owned models, unaided decisions, completion time and independent handoffs before the next public release.

### Fitting a measured heater step

In build 18, choose **Start Here → Fit a heater step from CSV**. Select the elapsed-time column in seconds and sensor column in °C, enter the applied constant power in watts and the elapsed time at which calibration ends. The test starts from thermal equilibrium. Both fits use only readings through the cutoff. Later readings appear on the chart with separate single-node and two-node RMS errors. The two-node model uses one heated body and a sensor with finite thermal storage. A single measured channel constrains the response time constants and steady-state gain. Individual material properties need independent measurements.

The portable study includes the observations, cutoff, power, both native models and predictions. **Reproduce from model** refits the earlier readings and checks the resulting temperatures. An upper design limit is optional for these experiments.

From a running electrical, thermal, or electrothermal network, choose **Compare measurements…** to overlay a sensor CSV on the simulated nodes. Give each measured column the node's name or ID and unit, such as `Supply (mV)` or `Heater [K]`. Use `time (s)` or `time (ms)` on the simulation clock. The app matches columns in any order and converts readings to volts or degrees Celsius. Use **Inspect errors** to jump to a channel's largest absolute error or save the report with the measured file hash and the full network settings used. The report gives the signed difference (simulation minus measurement), RMS error, bracketing simulation frames, and the number of readings included and excluded. Fixed boundaries with scheduled inputs use matching output times. Other nodes use linear interpolation within the simulation interval.

Network diagnostics report the number of step matrix builds. When a drive changes between output samples, the solver reuses the electrical and thermal factors for exactly matching substep lengths. Each simulation keeps its normal output-grid factors and up to eight split lengths. Boundary and source values are evaluated at every event. Use `--network-diagnostics PROJECT` to inspect the integration steps, input events, cache size and residual.

After importing a recording, edit the network and choose **Run** to rescore the same readings. **Compare settings…** opens a portable design study with the measured channels and source hashes. Choose **Configure…** to change the parameter or alternatives. After **Run comparison**, open **Recording errors…** to rank settings within each channel. Enter a fitting cutoff in seconds to rank on the earlier readings and evaluate the later readings separately. The cutoff belongs to the saved study. A window with fewer than two usable readings shows its sample count and an unavailable RMS. Selecting a time opens that setting’s largest absolute error over the whole recording. The source CSV can be moved after the study is saved.

The Mac executable also accepts the following commands.

```sh
"$cli" --make-recording-study model.numinet sensors.csv heater settings.numistudy 400
"$cli" --score-recording-study settings.numistudy
"$cli" --verify-study settings.numistudy
```


For the same comparison from the command line, run `--compare-network PROJECT.numinet measurements.csv`. **Verify CSV** still checks exact replay of an exported simulation.

To fit the published TCLab step from its original logger file, run the following command.

```sh
"$app/Contents/MacOS/metalrobo_task_rollout" --fit-thermal-step tclab-data.csv Time T1 1.6 400 heater.numistudy
```

Open **Compare Designs → Inspect errors…**, or **Inspect errors → Compare traces and limits…** in a measured network. Enter an **Absolute error limit** in the selected signal’s unit and choose **Apply**. **First outside** and the previous and next buttons move the cursor to readings whose absolute error strictly exceeds the limit. A reading equal to the limit is within it. The limit follows the signal across designs and comparison sources. The study saves the value and unit and supports undo and redo.

Use `--set-error-limit DOCUMENT SIGNAL MAXIMUM OUTPUT` to set a limit, or use `clear` for the maximum to remove it. `--check-error-limits DOCUMENT` reports every configured signal per design and source, with signed errors, times, bracketing frames and original logger reading numbers where available. Add `--recordings-only` to restrict the check to recorded or measured channels and calibration or held-out readings. A missing comparison or fewer than two eligible readings cannot pass. Any observed violation is reported. `--require-within` returns a failure status if any comparison is outside or insufficient. Limits apply at the eligible sample times under the displayed sampling policy.

Any design study can use a multi-column measured or reference CSV through **Add baseline data**. Select the time and signal columns and confirm their units. Existing two-column files with the canonical time and value headers open directly.

### Recorded inputs and design sweeps on Mac

In **Compare Designs**, choose **Configure…**. Map a CSV time column in seconds and a command column to each input. Specify a gain in the target units and choose held or linearly interpolated samples. Each network node accepts a source in W or A, or a fixed boundary temperature or voltage. The network solver takes an internal step at each input change, even between plotted frames. Passive RC netlists also accept grounded voltage and independent current sources with seven-argument PULSE and piecewise-linear PWL waveforms. Robot commands use normalized values from −1 to 1. Held changes must align with the 20 ms control clock.

Choose the quantity to vary, enter up to eight alternatives and select the outputs to record. Each sweep varies one quantity while retaining the baseline. Networks support resistance, capacity, initial or boundary value, source level and input gain. Robot projects expose applicable command scales and physical model settings. **Inspect run…** shows a common time cursor with each output in its own units. Attach measured CSV columns to individual outputs to compare them at their observed times. Robot studies record joint positions, effective commands, available actuator efforts and peak normal force across contacts.

The inspector shows the integration backend, internal step count and timestep range. Networks report the maximum normalized linear-system residual. Mechanics reports the iteration settings exposed by the native solver. A half-step rerun measures output sensitivity and flags a design decision that changes at the finer timestep. A small numerical residual measures the solve of the discrete equations. Accuracy against hardware is measured separately.

Use **Edit → Undo** and **Redo** in network and study windows. Removing a network node and its connections is one edit. Incomplete text fields are recoverable as well. After an interruption, launch normally or choose **File → Recover Unsaved Experiments**. Recovered documents can be edited, saved and replayed. Clean closes retire their recovery copies.

For repeatable batch work, run the bundled executable with `--configure-study MODEL RECIPE.json OUTPUT.numistudy`, then `--verify-study OUTPUT.numistudy`. The [two-heater example](../examples/mac_pilot/two_heater_experiment.py) generates two networks and a recipe with both recorded heater commands and two held-out sensor channels.

### Continuous mechanical studies

Build 20 integrates a mechanical study from its initial state through its final control tick. It sets the episode horizon beyond the duration and checks for resets or terminations before accepting a trace. The run inspector reports the termination count. Older saved studies can reproduce their original results. Run the comparison again to regenerate them with continuous timing and save a new copy. Continuous mechanical studies use document format 4 and require build 20 or later. [UR5e hardware example](../examples/mac_pilot/README.md#ur5e-hardware-recording)

### Start and export an experiment

Build 25 includes the complete Panda tabletop experiment and a measured Panda torque comparison. In **File → Start Here…**, choose **Run the Panda tabletop grasp** to open a writable copy in the scene library. Use **Compare Panda torque with sensor measurements** to inspect and replay a published mounted-tool recording. The same start window opens an RC circuit, a heater comparison or a pendulum study. The examples work offline.

**Export CSV…** in design comparisons and joint effort results writes the original measurement and simulation time samples, units, and signal names. For a comparison with multiple designs, the export also identifies each run and parameter value. To export a saved document in a script, run:

```sh
"$APP/Contents/MacOS/metalrobo_task_rollout" --export-results "Experiment.numistudy" "Results.csv"
```

In a design study, choose **Compare traces → Inspect errors**. Select a design and a signal, then choose **Largest error** to jump to the reading with the greatest absolute discrepancy. The inspector shows the signed difference (prediction minus comparison), units, time, and bracketing solver frames. The slider and chart select individual readings. Imported baseline measurements, held-out readings, model references, and half-step solutions appear under their own names.

Continuous signals use linear interpolation at the comparison times. Recorded robot commands apply through the interval ending at the recorded frame. Switched fixed network boundaries and per-step contact peaks use coincident recorded times. The sample count shows how much of the source trace contributed. Fitted heater studies also retain the original logger reading number and time.

When importing oscilloscope data, select the time and signal columns. Blank spreadsheet headings receive unique column labels. Choose **Start at the first reading** for a trace with samples before its trigger. Use the same setting for the source waveform and the observation. The inspector and CSV retain the logger clock and reading number. Saved mappings retain the file name, source columns and SHA-256 of the imported bytes. In a study recipe, set the optional timeZero field to firstReading on the input and observation mappings.

**Export these errors** writes the selected comparison. To export every available comparison from a saved study, run

```sh
"$APP/Contents/MacOS/metalrobo_task_rollout" --export-study-errors "Experiment.numistudy" "Errors.csv"
```

### Compare measured joint effort

Choose **File → Compare Joint Effort…**, select a cooked fixed-base arm and its state CSV, and optionally add a payload and measured CSV. Enter the payload offset in metres from the selected body's center of mass, in body axes. Save the comparison and inspect the model and sensor traces with the shared time cursor. Each measured channel shows its RMS error. **Replay from model** recomputes the effort from the world and state samples embedded in the document. Double-click the saved `.numieffort` to open it on another Mac with build 21 or later.

Use `time_s` and `q.<joint>` columns for every scalar moving joint. Positions use radians for hinges and metres for sliders. For moving data add `v.<joint>` and `a.<joint>` for every joint in SI units. Measured columns use `measured_Nm.<joint>` for torque and `measured_N.<joint>` for linear force. The comparison estimates rigid link-side effort for prescribed motion, including gravity and any specified point mass. Transmissions, contact, payload rotational inertia, and joint friction require separate measurements or modelling.

Build 24 also accepts a fixed-base URDF directly in **Compare Joint Effort…**, `--joint-effort` and `--save-effort`. Use the URDF joint names in the state and measurement headers. The calculation uses each link's authored mass, center of mass, inertia and joint transforms, including fixed mounting frames between links. It skips display and collision meshes. A URDF-based effort document embeds the source XML and replays on another Mac running build 24 or later. Include the mounted tool in the URDF when its inertia is known. Use a separately declared point load only for additional mass.

Build 23 supports pick-and-place effort recordings. Include a numeric `payload_attached` column in the state CSV and enter the point payload when importing. Use 1 while the arm carries the full point mass and 0 while detached. The results window shows its state at the shared cursor. A scheduled comparison requires build 23 or later for replay. Omit the column for a continuously mounted tool. For direct `--joint-effort` CSV evaluation, pass `--payload-schedule` alongside `--point-load`. To include known table support while the gripper holds the object, add `payload_support_z_N` in world +z at the payload point. Enter zero when detached. The shared cursor shows the force alongside the attachment state. The calculation includes the object’s inertia while attached. It does not solve pickup impacts or estimate contact force from sensors.

The bundled executable supports `--save-effort MODEL STATES.csv OUT.numieffort [--measurements SENSOR.csv] [--point-load BODY KG X Y Z]` and `--verify-effort OUT.numieffort`. For direct CSV output use `--joint-effort MODEL STATES.csv OUT.csv --link-side`. Omitting `--link-side` includes the model's reflected rotor inertia and configured body damping. The calculation runs in FP64 on the CPU. [Reproduce the Panda comparison](../examples/mac_pilot/README.md#panda-link-side-torque)

## Motor-driven lift and imported mechanisms

Start Here offers a motor-driven lift and a recorded elevator run. Import sensor CSVs, map columns with units, reserve complete runs for evaluation and fit using calibration runs. Compare predictions with observations, inspect the worst run for a signal, save the study and export CSV. [Hardware datasets and reproduction](../examples/motor_lift/README.md)

Choose **Inspect a mechanism** to compile an MJCF file with its assets, inspect its bodies, joints, actuators and collision geometry, and run a controlled motion. The workbench can change a moving body's mass and principal inertias together, control amplitude, actuator ranges and hinge/slide limits. It plots a selected state or total normal contact force, displays sampled geometry poses and can overlay a MuJoCo reference. Primitive geometry uses the compiled dimensions. Mesh previews use compiled triangle geometry, normals and material colors. Use **Show hidden geom groups** to inspect collision proxies authored in groups 3–5. Models requesting no-slip iterations open with the bundled MuJoCo solver. Control-click the preview and choose **Save Preview Image…** to capture the current camera and replay position. Export the model with the default camera at a recorded instant with `--render-bench MECHANISM.numibench FRACTION OUTPUT.png` (fraction 0–1). A saved study embeds the compiled model and recorded results.

An open mechanism keeps its compiled model loaded across **Run**, **Compare** and **Parameter sweep**. Each trial starts from the model's initial state or first keyframe. Run plays the recorded motion and draws the summed normal contact force. Compare adds the stock MuJoCo trace for the same inputs. In Parameter sweep, enter two to 32 distinct drive fractions or moving-body mass scales. The saved document includes each setting and its peak normal force. Replaying the document verifies the sweep. Models with recorded controls support mass sweeps.

The packaged command-line tool supports the same workflow. The workbench benchmark measures a full Run request with poses and forces from either backend. The window benchmark uses one open document for both solvers. Before each click it selects the solver, resets playback to the resting frame and allows 120 ms for the window to settle. It times the Run button action through drawing the new force trace and rendering the first changed pose. An even pair count gives each solver the first click equally often. The JSON records the executed solver, click order and window occlusion. A locked desktop can still produce drawable timings. Measuring physical display latency requires a visible display. The force strip draws as soon as the completed run arrives. On a Metal-capable Mac, the preview submits the first solved pose directly to its visible drawable with the existing camera and scene geometry. The normal SceneKit view continues playback and handles camera gestures. Both solvers use this path. A `metal_frame_complete_ms` measurement accompanies completed direct draws. For an untimed pixel check, pass a pair count of 1 and append a capture directory to the window benchmark. Each solver writes two images of the resting pose and one of the first motion frame from the actual drawable.

```sh
"$APP/Contents/MacOS/metalrobo_task_rollout" --sweep-bench compared.numibench sweep.numibench drive 0.04 0.08 0.12
"$APP/Contents/MacOS/metalrobo_task_rollout" --verify-bench sweep.numibench
"$APP/Contents/MacOS/metalrobo_task_rollout" --benchmark-workbench sweep.numibench workbench.json 101 8617
"$APP/Contents/MacOS/metalrobo_task_rollout" --benchmark-workbench-window sweep.numibench desktop.json 64 8813
```

Build 87 was measured on Apple M6 with the console locked, using the same stock MuJoCo 4.1.0 workbench path, compiled models and 100 steps per Run. Across ALOHA, Cassie, Crazyflie 2, Panda, Shadow Hand, G1, Go2 and UR5e, the two seeded 64-pair sessions favored Numi on all eight robots for both draw endpoints. The geometric mean of the paired speedups was 1.219× for GPU-completed first motion and 1.272× for the first full contact-force trace. ALOHA's median motion times were 12.92 ms for Numi and 17.36 ms for MuJoCo. Its force trace took 11.03 ms and 15.56 ms respectively. The smallest 95% lower bound adjusted for all 16 endpoints using order-balanced blocks was 1.095×. G1 was sensitive to which engine ran first. These timings cover one active document. An earlier two-window test left Crazyflie inconclusive, and physical monitor scanout remains unmeasured.

Build 88 resets the worker's simulation state for every request and reuses its allocated storage. Small traces, normal-force samples and poses pass through shared memory. Long traces fall back to files. The force strip can draw the complete sampled column while the other plots are prepared. New saves keep compiled assets larger than 1 MiB in the checksummed binary section of the same document. Existing JSON and binary documents still open.

With solver revision 5, independent drive trials on an unedited model can share the compiled asset and run concurrently. Each lane has its own physics state. The workbench checks all steps and returns peaks in the order entered. Mass changes, range edits and historical solver revisions use the serial path. A recorded control sequence can be swept by mass. No previously solved trajectory supplies a new Run.

To compare two packaged builds, use a folder containing only matching mechanism workbenches. The output folder must be new. The comparison keeps the raw JSON and hashes the applications' executables, helpers and inputs. The optional speedup floors apply to the geometric mean across documents. To check the 32-setting sweep against serial full traces in a single build, enable the extra check per process.

```sh
python3 tests/numi_mac_workbench_benchmark.py "$PREVIOUS_APP" "$APP" "$STUDIES" "$RESULTS" --pairs 12 --run-pairs 21 --seed 9137
NUMI_BENCHMARK_SWEEPS=1 "$APP/Contents/MacOS/metalrobo_task_rollout" --benchmark-workbench sweep.numibench workbench.json 51 8831
```

On the same eight 100-step studies, build 88 reduced elapsed time for a fresh Run with a loaded model by factors of 1.39× on M4 Pro and 1.35× on M6 relative to build 87. A separate 12-pair repeat measured 1.29× and 1.34×. For 32 drive settings the packaged worker comparison measured 9.87× and 8.64× respectively. Compare showed little change on M4 Pro, including a regression on ALOHA. A locked M6 measured 1.24× to first motion and 1.33× to the completed force trace against build 87. Against stock MuJoCo 4.1.0 in the build 88 workbench the corresponding paired gains were 1.30× and 1.41×. These are geometric means over eight models. The saved trajectories, reference traces and poses were byte-identical across both machines and build 87.

The mechanical workbench uses MuJoCo 4.1.0 for compilation, model assembly and collision geometry. Its Numi CPU solver identifies the active contact and friction bounds, solves the resulting system, and checks every bound before accepting the forces. It reuses the assembled inertia factor for unconstrained and single-row problems. Euler and implicitfast advance the solved forces through MuJoCo’s integrators. RK4 uses the workbench stage integrator. It supports rigid, stateless drives, pyramidal friction, and Euler, RK4 and implicitfast stepping within its documented size limits of 128 velocities and 512 active rows. Unsupported cases return an error. The **MuJoCo reference** runs the packaged upstream stepper. The existing Panda and UR5e task workflows retain their specialized backends.

To reproduce the ten-model comparison and an additional closed-loop linkage, run the following from the repository root. The script verifies original file hashes, compiled topology and parameters, compares against a separate load of each original in MuJoCo, exercises model edits and checks replay. Timings sum 100 simulation steps and exclude import, plotting and CSV output.

~~~sh
uv run --with mujoco==4.1.0 python examples/mechanisms/qualify.py "/Applications/Numi Lab.app" /tmp/numi-models /tmp/numi-results
~~~

Build 30 uses Numi's independent unilateral active-set solver for supported dense, single-tree RK4 mechanisms with floating rotations and pyramidal contacts. Numi chooses the warm start, solves for the active constraints and computes the forces. The bundled runtime supplies geometry, Jacobians, inertia and linear algebra. Both **Numi automatic** and **Numi active-set** use this path. Run diagnostics count these stages under `unilateral_stages` and upstream constraint calls under `compatible_stages`. Recorded workbenches retain their numerical revision for replay. Running an existing workbench again upgrades the new run to revision 4.

Build 29 defaults to **Numi automatic**. Constrained RK4 stages with a free or ball joint use the bundled MuJoCo constraint solve, including its warm start and rotation convention. Other supported stages use Numi's active-set solver. When friction bounds cycle, Numi searches along the Newton direction using the assembled inertia and Jacobian. Automatic mode can use the bundled constraint solve if that bounded search fails. **Numi active-set (independent constraints)** always uses Numi's constraint solve and reports a convergence error if its budget is exhausted. The graph and run diagnostics identify which solver ran.

**Replay saved results** uses the solver revision saved in each document. Fresh runs record revision 3. Build 26 and 27 documents retain their original replay paths.

The Mac CI workflow checks an uninterrupted ten-second ant trajectory against a separate MuJoCo process using the original XML and exact recorded drive inputs. It checks three drives, a perturbed pose, the car's integration time relative to MuJoCo, a cycling friction case and short-lived helper latency. A document integration test counts helper launches on import, run, comparison, repeated comparison, replay and export. Use event-driven child completion for app helpers and convergence or an exact fixed point for new contact sweeps. Run the world-contact, rod and unified-quality Metal probes when changing those kernels.

For comparative timings use the bundled helper with `--run-mechanism MODEL.mjb TRACE.csv projected 100 .08 0 1`. Substitute `mujoco` for the reference. Both report time inside the steps and time for the complete recorded rollout. Use `--time-mechanism` with the same arguments to step without intermediate observations and write the final state. The external-model benchmark alternates both backends on the same compiled models.

~~~sh
python3 examples/mechanisms/benchmark.py "/Applications/Numi Lab.app" /tmp/numi-results /tmp/numi-timing.json --blocks 31
~~~

### Replay a recorded mechanism

Open **Inspect a mechanism**, select MJCF or URDF, and choose **Import recording…**. A CSV can drive any authored actuator or apply joint forces and torques directly, including on passive URDF joints. For example, “applied.shaft [Nm]” supplies an external torque to the shaft, while “effort.shaft [Nm]” compares a measured torque with the force contributed by the model’s actuators. Select the time column and its unit. Numi suggests matches for names such as “ctrl.servo [deg]”, “shaft.position [deg]”, “v.shaft [rpm]”, “effort.height [mN]”, “contact_normal [N]”, and “normal.floor.foot [N]”. Review each suggestion. Unmatched columns are ignored. For a motor whose control unit the model does not declare, specify the actuator's native unit and the unit in the log. An actuator command in transmission coordinates can differ from the joint coordinate when a gear ratio is present.

For a direct hinge or slide position servo, map the recorded position command to **Gravity-compensated servo targets** and its optional commanded speed to **Servo target velocities**. For example, use `servo.elbow [rad]` and `refvel.elbow [rad/s]`. Both inputs use actuator transmission coordinates. Playback computes gravity at the simulated pose and uses the authored gains, gear and limits. The aligned CSV includes the effective actuator command. Use linear interpolation for a continuously varying planned trajectory and hold for discrete command updates. The raw actuator mapping remains available for recordings that already include feedforward. [Hardware validation and reproduction](../examples/mechanisms/HARDWARE.md)

Choose hold or linear interpolation. Playback starts at the model's initial state or first keyframe. Unmapped actuators keep their initial control values. The inspector reports how many integration steps each command exceeded its actuator range. Recordings support up to 10,001 rows, 128 columns including time, and 10,000 model steps. Time must increase strictly. Mapped data must be finite.

Click the worst channel in a tracking or force group, or choose a measured signal and click **Inspect worst error** to see its exact solver frame, joint and strongest matching active contact. Orange identifies relevant geometry. A yellow marker locates the contact point. A joint can have a tracking error in free space. Pair and total force channels sum contact normal forces. Actuator effort is a generalized force or torque. Each error uses the measured signal's model unit. The detail shows the original timestamp, nearest solver time, measured value and simulated value.

**Export aligned CSV…** preserves every input row, both time bases and both values. **Edit mapping…** can save or load a mapping for another log with the same columns. Saving the study embeds the original CSV, mapping, model, sampled values and peak frames for offline replay. The bundled command-line executable also supports this workflow.

~~~sh
cli="/Applications/Numi Lab.app/Contents/MacOS/metalrobo_task_rollout"
"$cli" --suggest-controls model.numibench trial.csv mapping.json
"$cli" --record-controls model.numibench trial.csv recorded.numibench mapping.json
"$cli" --inspect-errors recorded.numibench errors.json
"$cli" --render-error recorded.numibench q.0 example.png
"$cli" --export-recording recorded.numibench aligned.csv
"$cli" --verify-bench recorded.numibench
~~~
