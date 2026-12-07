"""Exercise bilateral signed-force reconstruction and reject damaged acquisitions."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from capture_towel_daq import FIELDS, SIDES, decode, file_id, read_config
from align_towel_daq import align, fit_pose_clock, measured_pad, read_marker_survey, rotate, table

class MarkerSurveyTest(unittest.TestCase):
    def test_rotating_jaw_and_world_survey(self):
        half = math.sqrt(.5)
        survey = {"format": "numi.marker-survey.v1", "survey_id": "bench-test",
                  "tracker_origin_in_world_m": [1, 2, 3], "world_from_tracker_xyzw": [0, 0, half, half],
                  "left": {"marker_id": "A", "pad_center_in_marker_m": [.01, .02, 0],
                           "marker_from_sensor_xyzw": [0, half, 0, half]},
                  "right": {"marker_id": "B", "pad_center_in_marker_m": [0, .02, 0],
                            "marker_from_sensor_xyzw": [0, 0, 0, 1]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "survey.json"
            path.write_text(json.dumps(survey))
            resolved = read_marker_survey(path)
            # Left marker rotates 90 degrees around x between two tracked samples.
            # The midpoint is 45 degrees even with opposite quaternion signs.
            a = [2, 0, 0, 0, 0, 0, 1]
            b = [2, 0, 0, -half, 0, 0, -half]
            other = [0, 2, 0, 0, 0, 0, 1]
            series = ([0, .004], [a+other, b+other])
            point, axes = measured_pad(series, .002, 0, resolved)
            self.assertLess(math.dist(point, [1-.02*half, 4.01, 3+.02*half]), 1e-12)
            self.assertLess(math.dist(rotate(axes, [1,0,0]), [-half,0,-half]), 1e-12)
            point, axes = measured_pad(series, .002, 1, resolved)
            self.assertLess(math.dist(point, [-1.02, 2, 3]), 1e-12)
            self.assertLess(math.dist(rotate(axes,[1,0,0]), [0,1,0]), 1e-12)
            survey["left"]["marker_id"] = "B"
            path.write_text(json.dumps(survey))
            with self.assertRaisesRegex(ValueError, "separate tracked"):
                read_marker_survey(path)
            path.write_text("t_s,A_x_m,A_tracked\n0,0,1\n.004,0,0\n7,0,1\n")
            with self.assertRaisesRegex(ValueError, "Missing measured marker"):
                table(path, ["A_x_m"], tracking_columns=["A_tracked"])


def exercise(out):
    rate=2000
    matrix=[[int(r==c) for c in range(6)] for r in range(3)]
    cfg=dict(device="Fixture",rate_Hz=rate,ack_channel="Fixture/ai12", start_trigger="/Fixture/PFI0")
    for j,s in enumerate(SIDES):
        cfg[s]=dict(channels=[f"Fixture/ai{6*j+i}" for i in range(6)],serial=f"fixture-{s}",calibration_id=s,
                    force_N_per_V=matrix,force_sign=1)
    n=14901
    for name in ("loaded", "empty", "empty-repeat"):
        loaded = name == "loaded"
        d=out/name
        d.mkdir()
        (d/"rig.json").write_text(json.dumps(cfg))
        with (d/"bridge.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(FIELDS)
            for i in range(n):
                k=i-400
                ack=3.3 if 0<=k<350*40 and k%40<4 else 0
                bias=.12+.000001*k
                w.writerow([i,bias+(.4 if loaded else (.003 if name == "empty-repeat" else 0)),0,0,0,0,0,0,bias+(-.6 if loaded else 0),0,0,0,0,ack])
        receipt=dict(samples=n,rate_Hz=rate,source="synthetic_fixture",rig_sha256=file_id(d/"rig.json"),bridge_sha256=file_id(d/"bridge.csv"))
        (d/"capture.json").write_text(json.dumps(receipt))
        decode(d,out/(name+"-decoded"))
        with (d/"poses.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["t_s",*(f"{s}_{k}" for s in SIDES for k in ("x_m","y_m","z_m","qx","qy","qz","qw"))])
            for i in range(-10,1411):
                t=i*.005
                w.writerow([t,t/7,0,0,0,0,math.sqrt(.5),math.sqrt(.5),0,t/7,0,0,0,0,1])
    align(out/"loaded-decoded",out/"empty-decoded",out/"loaded/poses.csv",out/"empty/poses.csv",out/"scored",1e-6,.01)
    repeated = (out/"empty-repeat-decoded",out/"empty-decoded",out/"empty-repeat/poses.csv",out/"empty/poses.csv")
    contact = (out/"loaded-decoded",out/"empty-decoded",out/"loaded/poses.csv",out/"empty/poses.csv")
    blank = align(*repeated, out/"blank", 1e-6, .01, blank_limits=(.004,.005))["empty_repeat"]
    assert blank["passed"] and abs(blank["fingertips"]["left"]["rms_N"] - .003) < 1e-12
    assert blank["fingertips"]["right"]["peak_N"] == 0
    accepted = align(*contact, out/"checked", 1e-6,.01, blank_check=out/"blank")
    assert accepted["verified_empty_repeat"]["passed"]
    failed = align(*repeated, out/"tight", 1e-6, .01, blank_limits=(.002,.005))["empty_repeat"]
    assert not failed["passed"] and failed["fingertips"]["right"]["passed"]
    for pair, receipt, reason in ((contact,"tight","exceeds"),(repeated,"blank","independent")):
        with unittest.TestCase().assertRaisesRegex(ValueError,reason):
            align(*pair,out/"rejected",1e-6,.01,blank_check=out/receipt)
        assert not (out/"rejected").exists()
    with (out/"blank/bilateral.csv").open("a") as altered:
        altered.write("\n")
    with unittest.TestCase().assertRaisesRegex(ValueError, "trace changed"):
        align(*contact, out/"changed-blank", 1e-6,.01,blank_check=out/"blank")
    with (out/"scored/bilateral.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==14001
    for r in rows:
        expected=(0,.4,0,0,-.6,0)
        assert max(abs(float(r[f"{s}_{a}_N"])-v) for (s,a),v in zip(((s,a) for s in SIDES for a in "xyz"),expected))<1e-12
    epochs = (1_700_000_000., 517.)
    slopes = (1.00012, .99992)
    events, poses = [], []
    for name, epoch, slope in zip(("loaded", "empty"), epochs, slopes):
        events_path, poses_path = out/(name+"-acks.csv"), out/(name+"-clock-poses.csv")
        with events_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "t_s"])
            for i in range(350):
                jitter = .00006 if i == 173 else 0.
                w.writerow([i, epoch + (i*.02 + jitter)/slope])
        with (out/name/"poses.csv").open(newline="") as src, poses_path.open("w", newline="") as dst:
            reader, writer = csv.reader(src), csv.writer(dst)
            writer.writerow(next(reader))
            for t, *values in reader:
                writer.writerow([epoch + float(t)/slope, *values])
        events.append(events_path)
        poses.append(poses_path)
    mapped = out/"mapped"
    receipt = align(out/"loaded-decoded", out/"empty-decoded", *poses, mapped, 1e-6, .01,
                    loaded_pose_events=events[0], unloaded_pose_events=events[1],
                    max_clock_residual_s=.0002, max_clock_drift_ppm=200)
    for side, drift in (("loaded", 120), ("unloaded", -80)):
        clock = receipt["pose_clocks"][side]
        assert clock["controls"] == 350 and clock["worst_control_index"] == 173
        assert abs(clock["drift_ppm"]-drift) < .05
    with (mapped/"bilateral.csv").open(newline="") as f:
        mapped_rows = list(csv.DictReader(f))
    assert len(mapped_rows) == len(rows)
    for original, recovered in zip(rows, mapped_rows):
        for field in original:
            tolerance = 1e-7 if field.endswith("_m") else 1e-12
            assert abs(float(original[field])-float(recovered[field])) < tolerance, field
    def rejects(fn,text):
        try: fn()
        except ValueError as exc:
            assert text in str(exc),(text,str(exc))
        else: raise AssertionError("Accepted "+text)
    p=out/"loaded-decoded/sensor-forces.csv"
    with p.open("a") as f:f.write("\n")
    rejects(lambda:align(out/"loaded-decoded",out/"empty-decoded",out/"loaded/poses.csv",out/"empty/poses.csv",out/"bad",.001,.1),"changed")
    a=out/"empty"
    p=a/"bridge.csv";txt=p.read_text();p.write_text(txt.replace(",3.3\n",",0\n",4))
    rejects(lambda:decode(a,out/"bad-checksum"),"changed")
    r=json.loads((a/"capture.json").read_text());r["bridge_sha256"]=file_id(p);(a/"capture.json").write_text(json.dumps(r))
    rejects(lambda:decode(a,out/"bad-edge"),"350")
    cfg["right"]["serial"]=cfg["left"]["serial"];(a/"rig.json").write_text(json.dumps(cfg))
    rejects(lambda:read_config(a/"rig.json"),"independent")
    cfg["right"]["serial"]="fixture-right"
    cfg["left"]["force_N_per_V"]=[matrix[0],matrix[0],matrix[2]]
    (a/"rig.json").write_text(json.dumps(cfg))
    rejects(lambda:read_config(a/"rig.json"), "independent force axes")
    return len(rows)*6


class BilateralForceTest(unittest.TestCase):
    def test_clock_fit_uses_every_acknowledgement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            daq, controller = root / "daq.csv", root / "controller.csv"

            def write(path, rows):
                with path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["index", "t_s"])
                    writer.writerows(rows)

            seconds = [i*.02 for i in range(350)]
            write(daq, enumerate(seconds))
            epoch, slope = 1_700_000_000., 1.00012
            times = [epoch + t/slope for t in seconds]
            write(controller, enumerate(times))
            fit = fit_pose_clock(controller, daq, .0002, 200)
            self.assertEqual(fit["controls"], 350)
            self.assertAlmostEqual(fit["drift_ppm"], 120, delta=.02)
            self.assertLess(fit["max_residual_s"], 2e-7)
            self.assertEqual(fit["controller_events_sha256"], file_id(controller))
            with self.assertRaisesRegex(ValueError, "drift"):
                fit_pose_clock(controller, daq, .0002, 100)
            times[173] += .001
            write(controller, enumerate(times))
            with self.assertRaisesRegex(ValueError, "Control 173 clock residual"):
                fit_pose_clock(controller, daq, .0002, 200)
            write(controller, ((i, t) for i, t in enumerate(times) if i != 173))
            with self.assertRaisesRegex(ValueError, "acknowledgement 173"):
                fit_pose_clock(controller, daq, .0002, 200)
            write(controller, enumerate(times[:-1]))
            with self.assertRaisesRegex(ValueError, "350"):
                fit_pose_clock(controller, daq, .0002, 200)
            times[173] = times[172]
            write(controller, enumerate(times))
            with self.assertRaisesRegex(ValueError, "acknowledgement 173"):
                fit_pose_clock(controller, daq, .0002, 200)

    def test_force_gap_inside_fold_and_unused_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "force.csv"
            period = .0005
            def samples(skip=None):
                with path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["t_s", "f"])
                    writer.writerows((k/2000, 42) for k in range(14001) if k != skip)
                    writer.writerow((8, 42))
            samples()
            times, _ = table(path, ["f"], max_gap_s=1.01*period)
            self.assertEqual(times[-2], 7)
            samples(skip=327)
            with self.assertRaisesRegex(ValueError, "0.163000 to 0.164000"):
                table(path, ["f"], max_gap_s=1.01*period)

    def test_alignment_and_capture_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(exercise(Path(tmp)), 84006)


if __name__ == "__main__":
    unittest.main()
