"""Check signed interval averages, time alignment and summary compatibility without a robot."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from finish_daq_fold import finish
from towel_force_trial import score, stock_hand_travel


class TowelReportTest(unittest.TestCase):
    def test_hand_speed_checks_each_slide_independently(self):
        motion = [{"q": [arm] * 7 + [left, right]} for arm, left, right in
                  [(0, .02, .02), (1, .0202, .0206), (2, .0204, .0206)]]
        travel = stock_hand_travel(motion, .005)
        self.assertAlmostEqual(travel["left"]["peak_m_s"], .04)
        self.assertAlmostEqual(travel["right"]["peak_m_s"], .12)
        self.assertEqual(travel["left"]["intervals_above_rating"], 0)
        self.assertEqual(travel["right"]["intervals_above_rating"], 1)
        self.assertFalse(travel["within_travel_speed"])

    def test_raw_plan_binds_both_recording_and_acquisition_type(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference, plan, result = (root / name for name in ("fold.numicloth", "plan.json", "result"))
            reference.write_bytes(b"reference")
            plan.write_text(json.dumps({"reference_recording_sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "exact fold"):
                finish(reference, plan, result)
            roles = ("baseline", "blank", "loaded")
            spec = dict.fromkeys(("trial_id", "robot_serial", "specimen_id", "sync_trigger_id"), "test")
            spec["reference_recording_sha256"] = hashlib.sha256(reference.read_bytes()).hexdigest()
            for role in roles:
                (root / role).mkdir()
                (root / role / "capture.json").write_text(json.dumps({"source": "synthetic_fixture"}))
                spec[role] = {"capture": role}
            plan.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "Capture source"):
                finish(reference, plan, result)
            self.assertFalse(result.exists())

    def test_time_aligned_signed_vectors(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dt = 0.005
            pad = [0, 0, 0, .0065, 0, 0, 0]
            frames = [dict(steps=i, status=0, pads=[pad, pad], action=[0]*9) for i in range(1401)]
            reference = root / "fold.json"
            reference.write_text(json.dumps(dict(scene="panda-fold", controlSubsteps=4, dt=dt, frames=frames)))
            def artifact(name):
                return dict(path=name, sha256=hashlib.sha256((root/name).read_bytes()).hexdigest())
            (root/"setup").write_text("Generated signal fixture")
            (root/"input").write_bytes(bytes(350*9*4))
            with (root/"events.csv").open("w", newline="") as f:
                writer=csv.writer(f)
                writer.writerow(["index", "t_s"])
                writer.writerows((i,i*4*dt) for i in range(350))
            with (root/"signals.csv").open("w", newline="") as f:
                writer=csv.writer(f)
                writer.writerow(["t_s",*(f"{s}_{axis}_{u}" for s in ("left","right") for u in ("m","N") for axis in "xyz")])
                writer.writerow([-dt, 0,0,0, 99,0,0, 0,0,0, 0,-99,0])
                for k in range(2801):
                    writer.writerow([k*dt/2, 0,0,0, 2 if k==3 else 0,0,0, 0,0,0, 0,-6 if k==9 else 0,0])
            limits = dict.fromkeys(("max_pad_position_error_m","force_vector_rms_error_N","peak_magnitude_error_N","impulse_vector_error_Ns"),1e-4)
            manifest=dict(trial_id="fixture",robot_serial="robot",specimen_id="cloth",sync_trigger_id="trigger",
                          robot_model="Franka Panda",force_convention="world_N_on_jaw",trigger_s=0,
                          reference_recording_sha256=artifact("fold.json")["sha256"],setup_record=artifact("setup"),
                          applied_controls=artifact("input"),control_events=artifact("events.csv"),samples=artifact("signals.csv"),
                          sensors={s:dict(serial=s,calibration_id="fixture") for s in ("left","right")},limits=limits)
            path=root/"trial.json"
            path.write_text(json.dumps(manifest))
            summary=score(reference,path)
            report=score(reference,path,include_trace=True)
            self.assertNotIn("traces",summary)
            self.assertEqual(summary["fingers"],report["fingers"])
            self.assertEqual(report["fingers"]["left"]["measured_sample_peak"],
                             dict(time_s=3*dt/2, vector_N=[2,0,0], magnitude_N=2))
            self.assertEqual(report["fingers"]["right"]["measured_sample_peak"],
                             dict(time_s=9*dt/2, vector_N=[0,-6,0], magnitude_N=6))
            self.assertAlmostEqual(report["fingers"]["left"]["measured_interval_peak_N"],1)
            self.assertAlmostEqual(report["fingers"]["right"]["measured_interval_peak_N"],3)
            self.assertFalse(report["within_limits"])
            self.assertEqual(report["trial_kind"],"unspecified")
            self.assertEqual(report["trial_manifest_sha256"],artifact("trial.json")["sha256"])
            self.assertEqual(report["limits"],limits)
            for side in ("left","right"):
                self.assertEqual(len(report["traces"][side]["interval_forces_N"]),1400)
                self.assertEqual(len(report["traces"][side]["pad_positions_m"]),1401)
            self.assertAlmostEqual(report["traces"]["left"]["interval_forces_N"][1][0],1)
            self.assertAlmostEqual(report["traces"]["right"]["interval_forces_N"][4][1],-3)


if __name__ == "__main__":
    unittest.main()
