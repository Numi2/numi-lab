"""Exercise aligned design-study errors through the packaged Mac application."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path


def exercise(executable, folder, network_only=False):
    folder.mkdir(parents=True, exist_ok=True)

    def run(*args, success=True):
        result = subprocess.run([executable, *map(str, args)], capture_output=True, text=True)
        assert (result.returncode == 0) == success, (args, result.stderr)

    def write(name, contents):
        path = folder / name
        path.write_text(json.dumps(contents))
        return path

    def export(study, output):
        run("--export-study-errors", study, output)
        with output.open(newline="") as stream:
            return list(csv.DictReader(stream))

    model = write("RC.numinet", dict(version=1, domain="electrical", steps=2, duration=1,
        nodes=[dict(id="out",name="Output",initial=0,source=0,capacity=1),
               dict(id="in",name="Supply",initial=0,source=0)],
        links=[{"from":"out","to":"in","resistance":1}]))
    # Oscilloscopes often export annotations beside the data and negative pre-trigger times.
    raw = folder/"scope.csv"
    raw.write_text("Components,,t,Input (V),Cap (V),,Column 2\nR,,-0.5,0,0,,\n"
                   "1000,,-0.25,1,3,,\nC,,0,1,0,,\n1e-6,,0.25,0,0,,\n"
                   ",,0.5,0,0,,\n,,1,0,200,,\n")
    mapping = dict(csv="scope.csv",time="t",timeZero="firstReading")
    recipe = write("rc-recipe.json",dict(parameter=dict(kind="capacity",target="out"),alternatives=[2],
        primary="out",outputs=["in","out"],
        inputs=[dict(mapping,target="in",signal="Input (V)",mode="hold")],
        observations=[dict(mapping,target=s,signal="Cap (V)") for s in ["out","in"]]))
    study = folder/"RC.numistudy"
    run("--configure-study",model,recipe,study)
    run("--verify-study",study)
    rows = export(study,folder/"rc.csv")
    obs = [r for r in rows if r["comparison"] == "Recorded channel"]
    assert all(r["run"] == "Baseline" and r["unit"] == "V" for r in obs)
    output = [r for r in obs if r["signal"] == "out"]
    assert [float(r["time_s"]) for r in output] == [0,.25,.5,.75,1]
    source = json.loads(study.read_text())
    expected_digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    for metadata in [source["observationSources"]["out"], source["network"]["nodes"][1]["input"]["source"]]:
        assert metadata["sha256"] == expected_digest and metadata["timeOffset"] == -.5
    for i, row in enumerate(output):
        assert float(row["logger_time_s"]) == float(row["time_s"]) - .5 and int(row["logger_reading"]) == i + 1
    assert "scope.csv" in output[0]["source_name"]
    y = source["runs"][0]["curve"]["value"]
    worst = max(output,key=lambda r:abs(float(r["prediction_minus_comparison"])))
    assert float(worst["time_s"]) == .25 and (worst["lower_frame"],worst["upper_frame"]) == ("0","1")
    assert math.isclose(float(worst["prediction_minus_comparison"]), (y[0]+y[1])/2-3)
    boundary = [r for r in obs if r["signal"] == "in"]
    assert [float(r["time_s"]) for r in boundary] == [0,.5,1]
    assert all(r["lower_frame"] == r["upper_frame"] and r["sampling"] == "Matching output times only" for r in boundary)
    assert any(r["run"] == "Alternative 1" and r["comparison"] == "Half-step solution" for r in rows)

    # A failed bulk export must preserve the complete previous output.
    destination = folder/"preserved.csv"
    destination.write_text("previous result\n")
    source["observations"]["in"] = dict(time=[.2,.3,.4], value=[0,0,0])
    invalid = write("unaligned.numistudy",source)
    run("--export-study-errors",invalid,destination,success=False)
    assert destination.read_text() == "previous result\n"

    if network_only:
        print("Passed RC trace alignment, switched voltages and atomic CSV replacement.")
        return
    panda = executable.parents[1]/"Resources"/"Examples"/"Panda Tabletop.numiproject"
    joint = "panda_joint1"
    (folder/"command.csv").write_text("t,u\n0,0\n0.10,0.1\n0.20,-0.1\n")
    (folder/"robot-observations.csv").write_text("t,u\n0.03,0\n0.11,0\n0.15,0\n0.21,0\n")
    controls = write("panda-recipe.json",dict(parameter=dict(kind="commandScale",target=""),alternatives=[.9],
        primary=joint,outputs=["u:"+joint,"q:"+joint],
        inputs=[dict(target=joint,csv="command.csv",time="t",signal="u",mode="hold")],
        observations=[dict(target="u:"+joint,csv="robot-observations.csv",time="t",signal="u")]))
    robot = folder/"Panda controls.numistudy"
    run("--configure-study",panda,controls,robot)
    run("--verify-study",robot)
    data = export(robot,folder/"robot.csv")
    commands = [r for r in data if r["comparison"] == "Recorded channel"]
    assert len(commands) == 4
    for r, expected in zip(commands,[0,.1,.1,-.1]):
        assert r["sampling"] == "Command held through control interval" and r["signal"] == "u:"+joint
        assert math.isclose(float(r["prediction"]),expected,abs_tol=1e-6), r
    print("Passed off-grid RC observations, exact-only switched voltages, complete CSV replacement and held Panda controls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--network-only", action="store_true", help="Run the circuit checks with an unbundled CLI")
    args = parser.parse_args()
    if args.directory:
        exercise(args.executable.resolve(), args.directory, args.network_only)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            exercise(args.executable.resolve(), Path(tmp), args.network_only)
