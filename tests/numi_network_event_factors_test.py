"""Event timing, linear balance, bounded matrix reuse, and ordinary-grid regression."""
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def exercise(exe, root):
    def run(model, stem):
        file = root / (stem + ".numinet")
        trace = root / (stem + ".csv")
        file.write_text(json.dumps(model))
        subprocess.run([exe,"--run-network",file,trace],check=True,capture_output=True)
        subprocess.run([exe,"--verify-network",file,trace],check=True,capture_output=True)
        diag = json.loads(subprocess.check_output([exe,"--network-diagnostics",file]))
        with trace.open(newline="") as f:
            rows = list(csv.reader(f))
        return diag, rows

    def project(steps, events, values):
        return dict(version=2,domain="thermal",duration=32,steps=steps,
                    nodes=[dict(id="body",name="Body",initial=19,source=.4,capacity=2),
                           dict(id="bath",name="Bath",initial=20,source=0,
                                input=dict(name="drive",mode="hold",gain=1,time=events,value=values))],
                    links=[{"from":"body","to":"bath","resistance":3}])
    def check_curve(rows, events, values, steps):
        t=0;state=19.;i=0;bound=values[0]
        def step(h,b,x):
            return (2*x+h*(.4+b/3))/(2+h/3)
        for k,row in enumerate(rows[1:]):
            end=32*(k/steps)
            while i+1<len(events) and events[i+1]<=end:
                i+=1;state=step(events[i]-t,bound,state);t=events[i];bound=values[i]
            state=step(end-t,bound,state);t=end
            assert math.isclose(float(row[1]),state,abs_tol=4e-12,rel_tol=0) and float(row[2])==bound

    steps=64
    events=[0]+[(i+.5)*.5 for i in range(steps)]
    drive=[20+4*(i%2) for i in range(len(events))]
    irregular, a=run(project(steps,events,drive),"splits")
    aligned, b=run(project(steps*2,events,drive),"output-on-events")
    assert a==[b[0]]+b[1::2]
    assert irregular["steps"]==aligned["steps"]==128
    assert irregular["inputEvents"]==aligned["inputEvents"]==64
    assert (irregular["stepMatrixBuilds"],irregular["cachedSplitStepSizes"])==(2,1)
    assert (aligned["stepMatrixBuilds"],aligned["cachedSplitStepSizes"])==(1,0)
    check_curve(a,events,drive,steps)
    study = root / "split.numistudy"
    subprocess.run([exe, "--make-study", root / "splits.numinet", study, "body"], check=True, capture_output=True)
    original = json.loads(study.read_bytes())
    subprocess.run([exe, "--verify-study", study], check=True, capture_output=True)
    for key in ("stepMatrixBuilds", "cachedSplitStepSizes"):
        edited = json.loads(study.read_bytes())
        edited["runs"][0]["diagnostics"][key] += 1
        altered = root / "changed.numistudy"
        altered.write_text(json.dumps(edited))
        result = subprocess.run([exe, "--verify-study", altered], capture_output=True)
        assert result.returncode and b"solver diagnostics" in result.stderr + result.stdout
    for record in original["runs"]:
        del record["diagnostics"]["stepMatrixBuilds"]
        del record["diagnostics"]["cachedSplitStepSizes"]
    legacy = root / "legacy.numistudy"
    legacy.write_text(json.dumps(original))
    subprocess.run([exe, "--verify-study", legacy], check=True, capture_output=True)
    jitter=[0]+[(i+(1+i%23)/32)*.5 for i in range(steps)]
    # Introduce a representable but very small interval. It must not be snapped onto a prior knot.
    jitter.insert(10,math.nextafter(jitter[9],math.inf))
    value=[20+4*(i%2) for i in range(len(jitter))]
    d,c=run(project(steps,jitter,value),"irregular")
    assert d["cachedSplitStepSizes"]==8 and d["stepMatrixBuilds"]>8
    assert d["steps"]==129 and d["minimumStep"]==jitter[10]-jitter[9]
    check_curve(c,jitter,value,steps)
    # A changed resistance or capacity cannot reuse a factor from a previous model.
    changed=project(steps,events,drive);changed["nodes"][0]["capacity"]=4
    _,changed_rows=run(changed,"new-model")
    assert changed_rows!=a
    print(json.dumps(dict(regularSplitBuilds=irregular["stepMatrixBuilds"],alignedBuilds=aligned["stepMatrixBuilds"],
                          agreedRows=len(a)-1,nonuniformSteps=d["steps"],nonuniformBuilds=d["stepMatrixBuilds"],
                          retainedSplitSizes=d["cachedSplitStepSizes"],smallestInterval=d["minimumStep"])))

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as directory:
        exercise(Path(sys.argv[1]).resolve(),Path(directory))
