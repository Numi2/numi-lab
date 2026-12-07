"""Exercise bilateral signed-force reconstruction and reject damaged acquisitions."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from capture_towel_daq import FIELDS, SIDES, decode, file_id, read_config
from align_towel_daq import align

def exercise(out):
    rate=2000
    matrix=[[int(r==c) for c in range(6)] for r in range(3)]
    cfg=dict(device="Fixture",rate_Hz=rate,ack_channel="Fixture/ai12", start_trigger="/Fixture/PFI0")
    for j,s in enumerate(SIDES):
        cfg[s]=dict(channels=[f"Fixture/ai{6*j+i}" for i in range(6)],serial=f"fixture-{s}",calibration_id=s,
                    force_N_per_V=matrix,force_sign=1)
    n=14901
    for loaded in (False,True):
        name="loaded" if loaded else "empty"
        d=out/name
        d.mkdir()
        (d/"rig.json").write_text(json.dumps(cfg))
        with (d/"bridge.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(FIELDS)
            for i in range(n):
                k=i-400
                ack=3.3 if 0<=k<350*40 and k%40<4 else 0
                bias=.12+.000001*k
                w.writerow([i,bias+(.4 if loaded else 0),0,0,0,0,0,0,bias+(-.6 if loaded else 0),0,0,0,0,ack])
        receipt=dict(samples=n,rate_Hz=rate,source="synthetic_fixture",rig_sha256=file_id(d/"rig.json"),bridge_sha256=file_id(d/"bridge.csv"))
        (d/"capture.json").write_text(json.dumps(receipt))
        decode(d,out/(name+"-decoded"))
        with (d/"poses.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["t_s",*(f"{s}_{k}" for s in SIDES for k in ("x_m","y_m","z_m","qx","qy","qz","qw"))])
            for i in range(-10,1411):
                t=i*.005
                w.writerow([t,t/7,0,0,0,0,math.sqrt(.5),math.sqrt(.5),0,t/7,0,0,0,0,1])
    align(out/"loaded-decoded",out/"empty-decoded",out/"loaded/poses.csv",out/"empty/poses.csv",out/"scored",1e-6,.01)
    with (out/"scored/bilateral.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==14001
    for r in rows:
        expected=(0,.4,0,0,-.6,0)
        assert max(abs(float(r[f"{s}_{a}_N"])-v) for (s,a),v in zip(((s,a) for s in SIDES for a in "xyz"),expected))<1e-12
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
    def test_alignment_and_capture_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(exercise(Path(tmp)), 84006)


if __name__ == "__main__":
    unittest.main()
