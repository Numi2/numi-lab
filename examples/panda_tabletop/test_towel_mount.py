"""Exercise mounted-load acceptance with two different synthetic transducers."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from capture_towel_daq import FIELDS, SIDES, file_id
from check_towel_mount import AXES, METRICS, check


class MountedLoadTest(unittest.TestCase):
    def test_signed_challenges_and_crosstalk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig = dict(device="Fixture", ack_channel="Fixture/ai12")
            for j,side in enumerate(SIDES):
                rig[side] = dict(serial=side, calibration_id=side, force_sign=(-1)**j,
                                 channels=[f"Fixture/ai{k+6*j}" for k in range(6)],
                                 force_N_per_V=[[2 if axis==k else 0 for k in range(6)] for axis in range(3)])
            plan = dict(load_reference="Synthetic independent loads", limits=dict.fromkeys(METRICS, .01),
                        windows_s=[[0,.125],[.125,.25],[.25,.375]], trials=[])
            p = root/"plan.json"
            for j,side in enumerate(SIDES):
                for axis,label in enumerate(AXES):
                    for sign in (-1,1):
                        index = len(plan["trials"])
                        name = str(index)
                        d = root/name
                        d.mkdir()
                        (d/"rig.json").write_text(json.dumps(rig))
                        force = .7*sign
                        with (d/"bridge.csv").open("w",newline="") as f:
                            w = csv.writer(f)
                            w.writerow(FIELDS)
                            for i in range(750):
                                volts = [.04]*12
                                if 250 <= i < 500:
                                    volts[6*j+axis] += force*(-1)**j/2
                                w.writerow([i,*volts,0])
                        receipt = dict(source="synthetic_fixture",device_serial="fixture",rate_Hz=2000,
                                       samples=750,bridge_sha256=file_id(d/"bridge.csv"),
                                       rig_sha256=file_id(d/"rig.json"))
                        (d/"capture.json").write_text(json.dumps(receipt))
                        plan["trials"].append(dict(side=side,axis=label,force_N=force,
                                                   reference_uncertainty_N=.002,capture=name))
            p.write_text(json.dumps(plan))
            report = check(p,synthetic=True)
            self.assertTrue(report["passed"])
            self.assertEqual(len(report["trials"]),12)
            with self.assertRaisesRegex(ValueError,"acquisition source"):
                check(p)
            d = root/"0"
            with (d/"bridge.csv").open(newline="") as f:
                table = list(csv.reader(f))
            for row in table[251:501]:
                row[7] = ".07"
            with (d/"bridge.csv").open("w",newline="") as f:
                csv.writer(f).writerows(table)
            with self.assertRaisesRegex(ValueError,"receipt"):
                check(p,synthetic=True)
            receipt = json.loads((d/"capture.json").read_text())
            receipt["bridge_sha256"] = file_id(d/"bridge.csv")
            (d/"capture.json").write_text(json.dumps(receipt))
            report = check(p,synthetic=True)
            self.assertFalse(report["passed"])
            self.assertAlmostEqual(report["trials"][0]["opposite_pad_N"],.06)
            # Swap the polarity of the independent references. The raw sensor signal stays unchanged.
            for trial in plan["trials"][:2]:
                trial["force_N"] *= -1
            p.write_text(json.dumps(plan))
            flipped = check(p,synthetic=True)
            self.assertGreater(flipped["trials"][1]["loaded_error_N"],1.39)
            self.assertFalse(flipped["passed"])
            plan["trials"][1]["force_N"] *= -1
            p.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,"both signs"):
                check(p,synthetic=True)


if __name__ == "__main__":
    unittest.main()
