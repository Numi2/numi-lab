<div align="center">

# numi-lab

**An Apple-native physics and robotics laboratory.**

`C++23` · `Metal` · `Objective-C++` · `Swift` · `MLX`

<img src="docs/media/numi-lab-franka-exploration.gif" alt="Franka exploring forward, right, and left in numi-lab" width="100%" />

</div>

numi-lab keeps robot physics, contact, task execution, policy inference, and
sensor generation in native Apple GPU memory. Swift schedules rollouts. MLX
updates policies. Python is an optional learning and data boundary; it does
not step the production simulator.

This is a pre-release research engine. It is not a finished robot product and
does not yet establish real-robot transfer.

Numi Lab is not a G1, locomotion, recovery, or dodge product. Those are useful
qualification workloads over one shared simulator. The platform goal is a
general robotics laboratory for Apple Silicon: many robots, scenes, tasks,
materials, sensors, controllers, and learning systems executing through the
same compiled native physics path.

[BirdFlowMetal](https://github.com/Numi2/numi-gpu-physics-pigeon-sim/tree/main/Integrations/NumiLab) owns the Crow and Dove research, including the bird fixtures, navigation experiments, and archived evidence index. It uses this repository’s shared physics runtime.

[Numi Lab branch history and recovery](docs/branch-history/README.md)

## Run your first simulation on Mac

The Numi Lab Mac preview opens directly into a live X500 flight demo
on Apple silicon with macOS 26 or later. It bundles the simulator, Metal
shaders, the X500 flight demo, and the Bench Pendulum experiment. In the toolbar, choose **New Experiment** to model heat transfer, an RC circuit, or a circuit heating a thermal network. Open a supported SPICE RC netlist or save a custom topology as a portable network experiment. [Mac app controls and packaging](docs/MACOS.md)

From an Apple Silicon Mac with Xcode and the build prerequisites, run this
from the Numi Lab source checkout:

```sh
./tools/numi window
```

The first launch builds the native viewer and prepares the Metal pipelines.
It opens the bundled X500 flight scene without a model download or policy
setup. Pause or resume in the toolbar and close the window to stop the run.
To check live Metal presentation, run `./tools/numi window --check`.
[Window options](docs/NUMI_CLI.md)

## Platform scope

- **Physics:** rigid bodies, floating and fixed articulations, coupled contact,
  terrain, rods, deformables, tactile fields, and stable cross-domain coupling.
- **Robotics:** locomotion, manipulation, recovery, mobile manipulation,
  multi-robot interaction, and research surgical mechanisms.
- **Sensing:** proprioception, contact, plantar pressure, RGB-D, identities,
  motion, tactile observations, and future task-authored sensor combinations.
- **Intelligence:** native policies, generated motion, demonstrations,
  foundation-model proposals, imitation, reinforcement learning, and recovery.
- **Scale:** persistent batched Metal execution, deterministic replay,
  transactional failure isolation, unified-memory accounting, and profiling.
- **Extensibility:** robot mechanics plus `WorldPack`, `TaskPack`,
  `InteractionPack`, and `PolicyPack` artifacts—not new robot-specific shader
  modes or a fixed catalog of tasks.

The durable platform direction is described in
[Numi Lab platform direction](docs/PLATFORM_DIRECTION.md).

## What runs today

- Fixed- and floating-base articulated dynamics with authored inertias,
  actuators, joint limits, collision geometry, and free rigid bodies.
- Deterministic broadphase, analytic narrowphase, persistent manifolds,
  coupled Coulomb friction, terrain, and transactional state publication.
- Resident batched Metal worlds with native reset, randomization,
  observations, rewards, termination, policy inference, and rollout capture.
- Robot-independent `TaskPack` tables, generated motion/contact
  `InteractionPack` references, and fingerprinted `PolicyPack` actors.
- Native RGB, metric depth, normals, identities, motion, and tactile outputs
  from authored presentation and sensor geometry.
- Swift rollout and PPO scheduling with MLX restricted to the learning
  backend.
- Provider-neutral foundation-policy action chunks, including a qualified
  GR00T N1.7 G1 execution path through Core ML on Apple Silicon.
- Fingerprinted motion-provider proposals, including native ARDY G1 and generic
  ARDY Core prompt-to-motion inference on arm64 Apple Silicon.
- Provenance-locked measured-surface robots with bounded actuation,
  transactional deformable-surface mechanics, and accepted aerodynamic-load
  telemetry.
- Bundled Unitree G1, Franka, measured dove, and research PSM models.

## NumiSolver: the production physics path

The production contact solver is named `temporalCone`. `numisolver` is the
development branch carrying the current G1 recovery work.

Each 20 ms G1 control interval is normally divided into four physics
microsteps. On every microstep numi-lab:

1. refreshes implicit drive effort from the current joint state;
2. predicts articulated motion with ABA;
3. rebuilds transforms, collision, manifolds, Jacobians, and response terms;
4. solves normal and two-axis friction together as a circular or elliptical
   Coulomb cone;
5. integrates immediately and repeats from the accepted state.

The complete horizon is encoded into native Metal command buffers. Normal
stepping has no CPU contact-count readback, solver fallback, or Python
scheduling boundary. Work is parallel across environments and independent
islands. Failed environments roll back without publishing partial state.

This has the temporal refresh behavior that makes TGS useful, but it is our
own exact-cone Metal implementation—not PhysX TGS and not a renamed PGS loop.
A slower `qualityNewton` mode exists for numerical comparison; it is not the
throughput rollout path.

## Selected qualification workloads

The following runs exercise measured-surface flight and recovery alongside G1
standing, disturbance response, perception, generated motion, destructive
contact, and get-up learning. They are evidence for shared simulator
capabilities, not the product boundary.

### Measured dove flight and recovery

The `numisolver` branch includes a surface-native robotic form of the
provenance-locked Deetjen OB-F03 dove: 2,157 surface vertices, 3,968 triangles,
four surface components, and 24 bounded actuator channels. The immutable
source surface remains the morphology. Numi adds component actuation, a
floating root, aerodynamic loading, flight and fatal-drop tasks, transactional
state publication, and accepted force/torque telemetry through the same native
Metal world used for policy rollouts.

![Nine measured-dove recovery environments in the native Numi viewer](docs/media/numi-dove-recovery-viewer.png)

The native viewer renders the live articulated surface with unified body,
wing, and tail attachments; layered tail feathers; smoothed body normals; and
opaque, depth-correct two-sided materials. It presents one environment at
wall-clock speed by default and can switch among 1, 4, or 9 environments for
inspection. Stop, run/pause, playback speed, page navigation, orbit, and zoom
controls remain independent of the fast batched training path.

From a BirdFlow workspace with the dove capability installed:

```sh
numi dove robot
numi dove robot-probe
numi dove runtime-probe
numi dove runtime-benchmark 64 32
numi dove authority-sweep 2048 36
numi dove aero-audit 19
numi dove fatal-drop 22 0 180
```

The probes cover provenance and topology admission, deterministic replay,
whole-control-step rollback, actuator response, accepted loads, batched device
execution, aerodynamic invariants, and drop/recovery comparisons. The measured
source is nonperiodic; sustained reflected traversal, the mirrored right wing,
and all robot parameters outside that source are explicit simulator
assumptions. See [Measured-surface mechanics](docs/MEASURED_SURFACE_MECHANICS.md)
for the execution contract and current physical boundary.

### Prompt-to-G1 motion imagination

Numi runs the
INT4 ARDY Llama 3 text encoder and native ARDY G1 Horizon52 ONNX model on arm64
Apple Silicon. Its 34-joint G1 skeleton is converted through NVIDIA's authored
joint frames directly to the official 29-DoF mechanism—without human-skeleton
IK. Raw model joints remain in the evidence while the executable reference is
the closest sequence satisfying Unitree position and velocity limits. The
generic ARDY Core model remains available through `--model-family core`.
Rendered physical evidence is published only after actuation, gravity,
collision, and contact in NumiSolver. The workflow begins with:

![ARDY-G1 run-forward kinematic proposal on the Unitree G1 mechanism](docs/media/ardy-g1-run-forward-kinematic.gif)

The run-forward clip above is the Apple-Silicon ARDY model's kinematic
proposal after exact G1 joint-frame conversion and authored mechanism-limit
projection. It demonstrates prompt-to-G1 motion intent; it is deliberately not
presented as a dynamically realized run. NumiSolver execution remains the
authority for momentum, support, gravity, slip, impact, and whether the robot
stays upright.

```sh
numi motion imagine-g1 \
  --prompt 'do backflip' \
  --seed 4
```

The provider bridge preserves the complete temporal proposal—52 native G1
frames or 40 Core frames—and never invents flight, touchdown, foot locks, or a
settling pose. InteractionPack may use the joint-space proposal as controller
intent, while the root remains a simulated outcome. NumiSolver applies the
compiled world's gravity every physics substep and resolves whether the robot
takes off, lands, slips, falls, or recovers. `imagine-g1` performs that physical
realization by default; its GIF and MP4 are forward-kinematic renders of
accepted solver states, not of the provider root trajectory. A failed physical
realization stays visible as a failed result; presentation code must not repair
it.

![G1 forward locomotion retained from native training](artifacts/g1-legs-locomotion-60min-20260805/retained-policy/retained-good-locomotion-episode.gif)

This is a render of a real locomotion-policy run executed inside the Numi Lab
simulator and scene, using accepted solver states rather than synthesized
motion.

### Native G1 standing

The actor was converted once to `PolicyPack` and runs through numi-lab's
native Metal inference engine with a zero velocity command. On Apple M4, the
retained 20-second run completed all 1,000 control steps with:

- mean pelvis height: `0.785 m`;
- mean tilt: `0.009 rad`;
- tracking score: `0.9998`;
- failed physics steps: `0`;
- termination: the expected 20-second timeout only.

![Twenty-second native G1 standing rollout](docs/media/g1-standing-native-20s.gif)

[Full H.264 capture](docs/media/g1-standing-native-20s.mp4)

The animation is rendered by numi-lab's native `sensor_reference` path from
the accepted state trace. No external simulator supplies pixels or
intermediate motion.

### Physical disturbance and recovery workload

The balls below are ordinary dynamic scene bodies in the same broadphase,
manifold, island, and temporal-cone solve as G1.

![Native G1 struck by four dynamic balls](docs/media/g1-standing-ball-disturbance-20s.gif)

[Full H.264 disturbance capture](docs/media/g1-standing-ball-disturbance-20s.mp4)

The current randomized physical-ball training task launches four spheres from
independent directions with per-episode variation in position, height,
velocity, and launch time. In an identical 8-environment, 500-step evaluation:

| Policy | Peak tilt | Mean tilt | Standing steps | Physics failures |
| --- | ---: | ---: | ---: | ---: |
| Recovery initializer | `0.771 rad` | `0.0146 rad` | `3,992 / 4,000` | `0` |
| After 153,600 physical training steps | `0.087 rad` | `0.00557 rad` | `4,000 / 4,000` | `0` |

These are simulator results. The trained experimental policy artifact is not
currently bundled in the repository.

### Perceptive dodge workload

The G1 dodge TaskPack now exposes only deployable proprioception plus four
ball-only 16x9 masked-depth frames at sparse offsets `0, 3, 8, 18`. Authored
Visual Presentation instance IDs perform the mask on Metal; depth history,
normalization, reset, physics, reward, and inference stay device-resident.
Exact ball tracks are critic-only. Link-CBF shaping uses compiled collision
envelopes for every collidable robot link and each authored projectile radius.

The native task and visual kernels are qualified on Apple M4. No trained dodge
policy or G1/ball visual packs are bundled yet, so this is an implemented
training path—not a claimed dodge result.

### Generated intent, physically accepted

The minimal `raise left hand` InteractionPack example demonstrates the
generated-intent boundary without a projectile or learned policy. On Apple M4
it completed all 50 native control steps standing, with zero physics failures
or terminations; accepted-state kinematics measured a `0.190 m` left-wrist
rise relative to the pelvis. The reproducible example and stricter claim
boundary are documented in
[World engine: InteractionPack](docs/WORLD_ENGINE.md#interactionpack-generated-intent-solved-outcome).

Across tasks, generated actions become distillation targets only in proportion
to solver-measured physical outcomes. Stable partial progress is retained;
failed or terminated transitions cannot be attributed to the teacher as
successful behavior. Dodge supplies one set of outcome signals, while
manipulation, recovery, locomotion, and contact-rich tasks supply their own.

### Deliberately destructive test

![G1 struck by light balls followed by 1 through 8 kg spheres](docs/media/g1-twelve-ball-escalation.gif)

[Full H.264 escalation capture](docs/media/g1-twelve-ball-escalation.mp4)

This continuous 8.5-second inspection run does not reset after falling. The
`6 kg` impact knocks G1 down; the `7 kg` and `8 kg` impacts and three seconds
of aftermath remain visible. All 425 control steps completed with zero physics
failures. This demonstrates continuous native dynamics under a destructive
load, not successful recovery.

### Get-up workload status: not solved yet

The Stage-I supine task now has ten frames of proprioceptive history, a
privileged critic, full-body contact, and generic height, support, body-up,
and standing-completion operators.

A 300-update run completed 460,800 physical environment steps with zero
physics failures. Relative to its untouched initializer:

| Metric | Initial | Trained |
| --- | ---: | ---: |
| Mean pelvis height | `0.0623 m` | `0.0848 m` |
| Maximum pelvis height | `0.126 m` | `0.137 m` |
| Mean tilt | `1.533 rad` | `1.445 rad` |
| Standing steps | `0` | `0` |

The policy learned a better rolling and bracing behavior, not a get-up.
Trajectory refinement remains gated until discovery produces a real standing
transition.

## Native sensors and presentation

![RGB, depth, normals, and authored identities from one numi-lab frame](docs/media/metalrobo-sensor-gallery.webp)

The panels above share one camera, timestamp, physics state, and authored
scene. RGB is tone-mapped only for presentation; policy RGB remains
scene-linear. Depth is metric and identity outputs remain integer typed.

Presentation comes from cooked USD, USDZ, GLB, or glTF assets. numi-lab does
not synthesize a visible robot from collision geometry. The G1 and Franka
images use their official upstream visual meshes.

### Authored surgical workcell

![Dual Franka arms in the numi-lab surgical workcell](docs/media/numi-lab-franka-surgery-room.gif)

The scene combines two official-mesh Franka arms facing an operating table
with a sterile drape, instrument tray, suturable tissue phantom, unsutured
incision, curved needle, and coiled suture presentation. Both arms start from
one accepted Numi Lab pose, with a rigid station transform applied to the
second arm. The second robot and surgical props are authored presentation, not
yet a compiled dual-robot physics task; this media does not claim coordinated
motion, needle contact, tissue deformation, suturing, task completion,
clinical validity, or hardware execution.

## Architecture

```text
URDF / authored world
        +
TaskPack
        +
InteractionPack (optional generated joint/contact intent)
        +
PolicyPack
        |
        v
compiled indices, capacities, tables and fingerprints
        |
        v
persistent Metal world
  physics + contact + tasks + inference + sensors
        |
        v
compact rollout batches
        |
        v
Swift scheduler -> MLX learner -> next PolicyPack
```

| Layer | Responsibility |
| --- | --- |
| C++23 | Robot/world compilation, packs, topology, capacities, public contracts |
| Metal Shading Language | Dynamics, collision, contact solving, tasks, inference, rendering, tactile sensing |
| Objective-C++ | Pipeline creation, heaps, buffers, command encoding, submission tickets |
| Swift | Rollout length, chunking, reset requests, completion, policy revisions |
| MLX | Actor/critic optimization and PolicyPack publication |

## Build

Requirements: Apple Silicon, the current Xcode/Metal toolchain, CMake 3.28 or
newer, Ninja, SQLite3, and LibXml2.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Run focused checks rather than every executable:

```sh
./build/bin/metalrobo_task_program_check
./build/bin/metalrobo_tactile_check
./build/bin/metalrobo_visual_platform_probe
```

Codex can operate the same native runtime through the deliberately small,
self-describing Numi CLI:

```sh
./tools/numi doctor
./tools/numi context
./tools/numi codex install
./tools/numi train --help
./tools/numi evaluate --help
```

Capabilities are executable overlays rather than a fixed robotics schema, so a
user or Codex can add `.numi/commands/<name>` without changing the CLI. See
[the Numi CLI contract](docs/NUMI_CLI.md).

Native rollout example:

```sh
./build/bin/metalrobo_task_rollout \
  --metallib build/shaders/MetalRobo.metallib \
  --envs 32 --steps 48 --chunk 8 \
  --scene terrain --native-policy
```

MLX is pinned by the Python package to `mlx>=0.32,<0.33` on Apple Silicon.

## Repository map

| Path | Current owner |
| --- | --- |
| `include/metalrobo` | Public C++, C, and shared CPU/Metal contracts |
| `src/core` | Models, pack compilers, world construction, CPU references |
| `src/metal` | Native physics, solvers, tasks, inference, rendering, sensors |
| `src/apple` | Apple-native asset and environment cooking |
| `bindings/swift` | Swift rollout and policy interfaces |
| `python` | MLX learning, datasets, export, and independent oracle tools |
| `apps` | Focused checks, examples, cookers, and benchmarks |

Only current subsystem contracts remain under `docs`:

- [World authoring and packs](docs/WORLD_ENGINE.md)
- [Metal execution and TemporalCone](docs/METAL_WORLD.md)
- [Numerical rules](docs/NUMERICS.md)
- [Visual presentation](docs/VISUAL_PLATFORM.md)
- [Foundation policies on Apple Silicon](docs/FOUNDATION_POLICIES.md)
- [Tactile geometry](docs/TACTILE_GEOMETRY_BRIDGE.md)
- [Measured-surface mechanics](docs/MEASURED_SURFACE_MECHANICS.md)

## Roadmap

- Solve G1 get-up, recovery, locomotion, and dexterity in one native stack.
- Scale persistent Metal worlds, exact contact, inference, and sensors to the
  full Apple GPU memory and execution envelope.
- Train vision-tactile policies directly from synchronized native RGB-D,
  force, deformation, and robot state.
- Close the loop from authored worlds to sim2sim qualification and deployed
  Apple-native robot control.

## Provenance and boundaries

- G1 mechanics and visual assets are pinned to official Unitree sources; the
  retained standing actor is a fingerprinted third-party artifact.
- The FR3v2 gallery above uses official Franka visual assets. The plastic-bag
  experiment below uses pinned Panda meshes from MuJoCo Menagerie.
- The G1 and FR3v2 gallery images and animations above are native numi-lab
  renderer outputs captured on Apple M4. They are not generated concept art.
- The measured-dove image is a native `MeasuredDoveRobotLab` viewer capture on
  Apple M4. Its blue left-wing outline follows the source component; the
  orange right wing is the robot's explicitly mirrored counterpart.
- The dVRK PSM showcase below is an authored offline presentation render
  preserving Numi Lab's robot identity and scene
  conventions; it is not evidence of native-renderer or hardware execution.
- Internal agreement, stable simulation, and simulator policy performance are
  not proof of real-world fidelity, safety, or transfer.
- The PSM uses the pinned JHU Classic arm and Large Needle Driver kinematic,
  limit, effort, and actuator-coupling records. Its jaw transmission is an
  executable generalized gear constraint. Body masses/reset/drives come from
  pinned ORBIT-Surgical records; collision shapes and inertias remain explicit
  research approximations because the public sources do not provide identified
  hardware tensors. It is robotics research infrastructure, not a clinical or
  biomechanical simulator.

Third-party sources and required notices are recorded in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Copyright © 2026 Numan Thabit. All rights reserved. Third-party components
remain subject to their respective copyrights and licenses.

## dVRK PSM in Numi Lab

![dVRK PSM in a Numi Lab surgical scene](docs/media/numi-lab-dvrk-psm-high-quality.png)

## Thin plastic bag, coins and Franka pickup

[![Eight-second native Metal bag simulation](docs/media/plastic-bag-franka-approved.gif)](https://github.com/Numi2/numi-lab/blob/numisolver/docs/media/plastic-bag-franka-approved-8s.mp4)

**[Watch the full normal-speed video](docs/media/plastic-bag-franka-approved-8s.mp4)** · [Side view](docs/media/plastic-bag-franka-approved-side-8s.mp4)

A 75 µm flexible pouch with ten thin metal coins is dropped, picked up at its opening corner by finite Franka fingertip contacts, then released onto the table. The eight-second run contains 1,921 native Metal states at 240 Hz; videos sample those states at 30 fps. Blender provides the presentation render and does not simulate the motion.

[Preserved solver, measurements and limitations](examples/plastic_bag_franka/approved_20261024) · [Complete source, checkpoint and replay archive](https://github.com/Numi2/numi-lab/releases/tag/plastic-bag-franka-approved-2026-10-24)


### Empty bag comparison

[![Empty pouch: air drop, high corner pickup and release](docs/media/plastic-bag-franka-empty.gif)](https://github.com/Numi2/numi-lab/blob/numisolver/docs/media/plastic-bag-franka-empty-8s.mp4)

**[Watch the complete normal-speed empty-bag run](docs/media/plastic-bag-franka-empty-8s.mp4)** · [Side view](docs/media/plastic-bag-franka-empty-side-8s.mp4)

The same film material and contact solver, with zero active coins: air drop, finite fingertip corner pickup, a 0.50 m commanded lift, then release and table impact. Its folds and hanging shape emerge from the unloaded film dynamics. The eight-second run records 1,921 native Metal states at 240 Hz. Blender only renders the saved states.

Measured film-corner lift: **0.501 m**. Omitting empty coin-only dispatches reduced median GPU time by **1.06%** across six paired eight-interval measurements; saved states and final checkpoint bytes matched in every pair. This timing is scoped to those intervals. Film, self-contact, table and gripper passes and solver tolerances were retained.

[Source, exact identities, measurements and limits](examples/plastic_bag_franka/empty_20261024) · [Complete native replay and preserved rejected paths](https://github.com/Numi2/numi-lab/releases/tag/plastic-bag-empty-franka-2026-10-24)

Air drag remains absent for this material comparison. Robot joints are prescribed; saved-state housing clearance is not continuous whole-robot contact dynamics. Stable replay is not experimental material validation.


### Bottom-seal bag — 12 × 16 inches

[![New 12 × 16 inch bottom-seal plastic bag](examples/plastic_bag_franka/bottom_seal_12x16_20261025/construction_preview.png)](examples/plastic_bag_franka/bottom_seal_12x16_20261025)

New empty **304.8 × 406.4 mm** lay-flat construction using the same **75 µm LDPE** material and film shader. A continuous tube carries the two side folds; **only the bottom is heat sealed**, and the top is open. Native construction mass is approximately **17.18 g**. The indexed mesh has 2,721 dynamic nodes and 5,376 triangles, with bending continuity through the side folds. The bottom weld is an ideal line joint with a 5 mm visual band. These are construction views; dynamics have not been run for this variant.

[Native source, construction mesh, material settings and limits](examples/plastic_bag_franka/bottom_seal_12x16_20261025)


### Two Franka handoff — empty bag

[![Empty pouch passed between two Franka grippers](docs/media/plastic-bag-franka-handoff.gif)](https://github.com/Numi2/numi-lab/blob/numisolver/docs/media/plastic-bag-franka-handoff-8s.mp4)

**[Watch the complete normal-speed handoff](docs/media/plastic-bag-franka-handoff-8s.mp4)**

The first arm picks up the empty pouch by its opening corner. The second grips the opposite opening corner, the first releases and retreats, then the second holds the bag. Eight simulated seconds, 1,921 native Metal states at 240 Hz, zero coins and zero fixed film nodes. Both finite fingertip contacts contribute friction, spring energy and actuator work; rotating-pad material velocity is included. Blender only presents the saved states.

Measured second-hand contact begins at **6.196 s**; the last first-hand contact is at **6.575 s**. The receiving hand supports the bag alone for **1.425 s**. Every saved state passes the authored solid-housing/film and inter-arm surface-crossing checks.

The receiver uses a gentle pinch of approximately **0.4 N per jaw**. The receiver has an explicitly authored **12 mm forward pad extension**; native FK and visible contact faces match. Articulated poses were rebound to this fixture with the exact world pad input bytes retained; film forces, work and motion are unchanged. Its central rigid carrier has a leading tip recessed by 10 mm (4 × 8 × 4 mm), also included in the visible geometry and crossing checks. Robot joints are prescribed, and saved-state clearance is not continuous whole-robot collision dynamics. The approved film material and energy tolerances are preserved; the finite pad edge-entry model remains a documented limitation, and gentle preload is a scene choice rather than a repair of that discontinuity; its material constants remain uncalibrated and air drag is absent. The first five seconds retain the approved older gripper-model prefix; corrected rotating-pad dynamics continue its exact state thereafter.

[Source, measurements and limits](examples/plastic_bag_franka/handoff_20261024) · [Full native replay, checkpoints and preserved rejected attempts](https://github.com/Numi2/numi-lab/releases/tag/plastic-bag-franka-handoff-2026-10-24)


## Rights

Numi Lab source code is rights reserved. Third-party components and bundled
assets retain the terms listed in [Third-party notices](THIRD_PARTY_NOTICES.md).
