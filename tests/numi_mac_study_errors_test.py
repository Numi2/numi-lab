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
        return result.stdout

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

    limited = folder/"Scope limits.numistudy"
    run("--set-error-limit", study, "out", "0.1", limited)
    run("--set-error-limit", limited, "in", "1", limited)
    def assess(*flags, success=True):
        return json.loads(run("--check-error-limits", limited, *flags, success=success))
    reports = assess("--recordings-only", "--require-within", success=False)
    assert len(reports) == 4 and all(r["status"] == "insufficient" for r in reports if r["run"] == 1)
    for signal, originals, limit in [("out", output, 0.1), ("in", boundary, 1.0)]:
        checked = next(r for r in reports if r["signal"]["id"] == signal and r["run"] == 0)
        assert checked["compared"] == len(originals) and checked["limit"] == limit
        assert checked["sourceSHA256"] == expected_digest
        flagged = [r for r in originals if abs(float(r["prediction_minus_comparison"])) > limit]
        assert checked["outside"] == len(flagged)
        if flagged:
            for key, expected_row in [("firstOutside", flagged[0]), ("worstOutside", max(flagged, key=lambda r:abs(float(r["prediction_minus_comparison"]))))]:
                point = checked[key]
                assert point["loggerReading"] == int(expected_row["logger_reading"])
                assert point["lowerFrame"] == int(expected_row["lower_frame"]) and point["upperFrame"] == int(expected_row["upper_frame"])
                assert math.isclose(point["signedError"], float(expected_row["prediction_minus_comparison"]), abs_tol=1e-14)
        else:
            assert checked["status"] == "within" and "firstOutside" not in checked
    assert len(assess()) > len(reports)
    run("--verify-study", limited)
    valid_bytes = limited.read_bytes()
    for signal, value in [("out", "-0.1"), ("in", "nan"), ("out", "inf"), ("unknown", "0")]:
        run("--set-error-limit", limited, signal, value, limited, success=False)
        assert limited.read_bytes() == valid_bytes
    wrong = json.loads(valid_bytes)
    wrong["errorTolerances"]["out"]["unit"] = "mV"
    run("--check-error-limits", write("Wrong units.numistudy", wrong), success=False)
    relaxed = folder/"Wide limits.numistudy"
    run("--set-error-limit", limited, "out", "100000", relaxed)
    run("--set-error-limit", relaxed, "in", "clear", relaxed)
    assert all(row["status"] == "within" for row in json.loads(run("--check-error-limits", relaxed, "--require-within")))
    run("--set-error-limit", relaxed, "out", "clear", relaxed)
    run("--check-error-limits", relaxed, success=False)

    # A failed bulk export must preserve the complete previous output.
    destination = folder/"preserved.csv"
    destination.write_text("previous result\n")
    source["observations"]["in"] = dict(time=[.2,.3,.4], value=[0,0,0])
    invalid = write("unaligned.numistudy",source)
    run("--export-study-errors",invalid,destination,success=False)
    assert destination.read_text() == "previous result\n"

    no_matches = folder/"Insufficient readings.numistudy"
    run("--set-error-limit", invalid, "in", "0", no_matches)
    no_data = json.loads(run("--check-error-limits", no_matches, "--recordings-only", "--require-within", success=False))
    assert all(r["status"] == "insufficient" and r["compared"] == 0 for r in no_data)

    if network_only:
        print("Passed RC trace alignment, switched voltages and atomic CSV replacement.")
        return
    panda = executable.parents[1]/"Resources"/"Examples"/"Panda Tabletop.numiproject"
    joint = "panda_joint1"
    (folder/"command.csv").write_text("t,u\n0,0\n0.10,0.1\n0.20,-0.1\n")
    (folder/"robot-observations.csv").write_text("t,u\n0.03,0\n0.11,0\n0.15,0\n0.21,0\n")
    (folder/"force-observations.csv").write_text("t,f\n0,0\n0.01,700\n0.02,10\n0.03,900\n0.04,20\n")
    controls = write("panda-recipe.json",dict(parameter=dict(kind="commandScale",target=""),alternatives=[.9],
        primary=joint,outputs=["u:"+joint,"q:"+joint,"contact:peak"],
        inputs=[dict(target=joint,csv="command.csv",time="t",signal="u",mode="hold")],
        observations=[dict(target="u:"+joint,csv="robot-observations.csv",time="t",signal="u"),
                      dict(target="contact:peak",csv="force-observations.csv",time="t",signal="f")]))
    robot = folder/"Panda controls.numistudy"
    run("--configure-study",panda,controls,robot)
    run("--verify-study",robot)
    data = export(robot,folder/"robot.csv")
    commands = [r for r in data if r["comparison"] == "Recorded channel" and r["signal"] == "u:"+joint]
    assert len(commands) == 4
    for r, expected in zip(commands,[0,.1,.1,-.1]):
        assert r["sampling"] == "Command held through control interval" and r["signal"] == "u:"+joint
        assert math.isclose(float(r["prediction"]),expected,abs_tol=1e-6), r
    bounded = folder/"Panda command limits.numistudy"
    run("--set-error-limit", robot, "u:"+joint, "0.05", bounded)
    checks = json.loads(run("--check-error-limits", bounded, "--recordings-only", "--require-within", success=False))
    matched = next(r for r in checks if r["run"] == 0)
    assert matched["compared"] == 4 and matched["outside"] == 3 and matched["signal"]["unit"] == "normalized"
    assert matched["firstOutside"]["loggerReading"] == 2 and math.isclose(matched["firstOutside"]["time"], 0.11)
    run("--set-error-limit", bounded, "contact:peak", "1", bounded)
    checks = json.loads(run("--check-error-limits", bounded, "--recordings-only"))
    force = next(r for r in checks if r["run"] == 0 and r["signal"]["id"] == "contact:peak")
    matched_force = [r for r in data if r["comparison"] == "Recorded channel" and r["signal"] == "contact:peak"]
    assert [float(r["time_s"]) for r in matched_force] == [.02, .04]
    flagged = [r for r in matched_force if abs(float(r["prediction_minus_comparison"])) > 1]
    assert flagged and force["signal"]["unit"] == "N" and force["compared"] == 2 and force["outside"] == len(flagged)
    assert force["firstOutside"]["loggerReading"] == int(flagged[0]["logger_reading"])
    assert force["worstOutside"]["loggerReading"] not in (2,4)
    run("--verify-study", bounded)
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
