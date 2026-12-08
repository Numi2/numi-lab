# Numi Lab for Mac · progress through build 82

**8 December 2026.** Numi Lab 0.5.7 build 82 is Developer ID signed, notarized by Apple and installed on the M4 Pro Mac mini and M6. The build came from revision `19abe1a78c3f550c3da3349baa42601a6052827d` on the product’s `numisolver` branch. [Source revision](https://github.com/Numi2/numi-lab/commit/19abe1a78c3f550c3da3349baa42601a6052827d) · [Mac build and regression checks](https://github.com/Numi2/numi-lab/actions/runs/47956075720)

## What a Mac user can do

Open a Panda towel recording and inspect force on either jaw. **Measurement → Prepare measurement folder** exports that recording, its motion and controls, a 10 kHz configuration for two transducers, and a timing checker. **Compare raw trial** takes the rig checks, two empty acquisitions, the loaded fold and measured pad poses. An optional bench capture records the timing witness and both conditioned sensor signals. The app shows the force result and the bench timing result independently. The results folder preserves the scope data, comparison and input checksums. Older reports open with **Bench timing unmeasured**. [Acquisition instructions](../examples/panda_tabletop/towel_force_trial.md)

The downloadable **Panda timing practice.zip** contains a seven-second recording and a complete generated trial. Open the recording, choose **Compare raw trial**, select **trial-plan.json** and choose an output folder. The left pulse reaches +0.600 N at 3.5431 s. The right pulse reaches −0.720 N at 3.5432 s. Both occur in physics frame 709. The generated bench capture bounds edge separation at 60 µs against a 160 µs budget. The force comparison exceeds its declared limits. Both Macs independently processed the portable folder and produced the same comparison bytes.

## Performance and accuracy

| Measured operation | Earlier build | Build 82 | Scope |
| --- | ---: | ---: | --- |
| Score 70,001 synchronized force pairs on M4 Pro | 0.756 s | 0.566 s | Eight alternating pairs of full scoring processes |
| Score the same force pairs on M6 | 0.669 s | 0.501 s | Eight alternating pairs of full scoring processes |
| Compare an entire raw trial on M6 | 7.669 s | 7.481 s | Six alternating pairs using the Mac app, three 80,000-sample captures and twelve mounted-load checks |

Build 81 was the baseline. Build 82 uses the observed force directly at acquisition timestamps and interpolates only the two boundaries of each simulation interval. Median paired scoring time fell 25.4% on each Mac. End-to-end raw comparison time fell 2.6% on the M6. Every paired run produced the same report bytes as its baseline. A second generated signal used irregular sample times and triangular force pulses with known integrals. Across 8,400 signed interval-force components, the largest absolute difference from independent decimal integration was 2.4 × 10⁻¹⁴ N.

| M4 Pro idle before a fresh process | First controls under 20 ms | Median first control | Slowest first control | Median native entry through first recording |
| --- | ---: | ---: | ---: | ---: |
| 30 s | 8/8 | 16.96 ms | 19.16 ms | 56.40 ms |
| 60 s | 8/8 | 16.11 ms | 18.45 ms | 55.98 ms |

The native Panda executable before its code signature matched build 81 byte for byte. Each launch ran all 350 controls and recorded four 5 ms physics steps per control. These are first recorded simulation-control timings on an already booted Mac. Native startup includes device and pipeline preparation. Earlier builds had occasional misses, including 21.87 ms after 60 seconds idle in build 79 and 21.24 ms after 30 seconds in build 80. Build 81 passed all eight at each idle duration. Cross-Mac replay of build 82 reproduced all 1,401 states, with zero differences in cloth positions, arm joints, jaw travel and both simulated fingertip force vectors.

## Progress toward a general Mac simulation workbench

| Area | Verified milestone |
| --- | --- |
| Robot models and measurements | The workbench imports fixed-base URDFs, including mounted tools. A full UR5e study retains its 20 source meshes, commands and two settings. Builds 80 and 81 reproduced all 43,020 selected simulated values across the two Macs. The build 81 audit checked 4,770 baseline readings against the six hardware encoders. All were within the study’s 0.01 rad limit. |
| Gripper force modelling | In the paired tactile 2F-140 evaluation, eight of ten nominal loading rates fell within 1%. Marble and cup exceeded the target, and an alternate optical reconstruction put four inside 1%. A fresh synchronized encoder and load-cell trial remains open. |
| Electromechanical lift | On two held-out robot matches, a calibrated end-stop response reduced signed-current RMS error from 8.50 A to 6.56 A across 13,499 readings in build 76. One interval still had a larger peak miss. The measurement was motor-controller current. |
| Thermal and electrical studies | Saved studies preserve logger data, channel mappings and units. The M6 reproduced the M4 Pro’s 800 samples per heater channel. Users can set per-signal limits, jump to the first crossing or worst error, and switch between the measured range and tolerance bands. |
| Mac usability and storage | Build 80 moved study preparation to the document’s volume. Build 81 opened the full UR5e study with 119 MiB free on the M6 startup disk. A full test volume produced a named-drive error and preserved the document. The M6 desktop recovered edited documents after forced termination. Build 81 increased the visible span of a small shoulder-error trace from 4 to 47 pixels. |

The historical milestones are tied to the [lift build](https://github.com/Numi2/numi-lab/commit/9d517702aaf83d0a0b49aa1159985dbbf13f5e72), [network workbench](https://github.com/Numi2/numi-lab/commit/8d5a4286b84e372b6aa3884d968243a8fd527333), [trace limits](https://github.com/Numi2/numi-lab/commit/d943cd3546617151ca84650b833c36d57c932cc5), [portable study fix](https://github.com/Numi2/numi-lab/commit/89e1f20788c9bb40992b8b19679361f72c53a396) and [measured-error inspector](https://github.com/Numi2/numi-lab/commit/1a7c8d02933fdb1d19ebfce2841ecbfd27642dd3).

## What remains open

The same physical Panda fold still needs simultaneous force measurements at both fingertips. The original motion reaches about 150 mm/s per finger, above the stock Franka Hand’s 50 mm/s rating. The original-fold kit calls for an instrumented hand capable of that motion. The slower stock-hand kit has its own trajectory and recording. The hardware comparison also needs actual pad poses, executed controls, mounted calibration, two empty repetitions and a loaded fold. The electrical timing witness covers the signal paths traversed during that test. Mechanical response and pose timing require their own measurements.

The current evidence supports specific Mac workloads. A general speed and accuracy advantage over MuJoCo has yet to be demonstrated across a representative set of models, contact regimes and problem sizes. Build 82 benchmarks the force-analysis changes against build 81. The MuJoCo results belong to earlier, workload-specific comparisons.

[Release measurements, every first-control timing and archive checksums](verification/mac-build-82.json)
