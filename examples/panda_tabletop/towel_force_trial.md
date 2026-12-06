# Measuring both Panda fingertips during the towel fold

The reference is the seven-second, 350-control Panda fold with a 40 cm square towel and an upright 8 cm hem. Export its applied normalized input stream and predicted joint and pad trajectories from the full recording.

```sh
python3 towel_force_trial.py export fold.json reference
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
  "reference_recording_sha256": "<fold.json SHA-256>",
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
python3 towel_force_trial.py compare fold.json trial.json
```

The tool reports each finger separately. It compares pad centres at recorded simulation times and integrates signed measured force by trapezoidal quadrature over each accepted substep. Peak values are the maximum magnitudes of these interval-average forces. RMS and impulse include all 1,400 intervals. A sensor mounted at the wrist measures the combined wrench and cannot resolve this bilateral comparison.
