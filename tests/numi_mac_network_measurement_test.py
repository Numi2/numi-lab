"""Check network sensor matching, signed errors, off-grid readings and exact replay independently."""
import argparse
import bisect
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile


def run(exe, work, windows):
    def command(*args, success=True):
        result = subprocess.run([exe, *args], capture_output=True, text=True)
        if (result.returncode == 0) != success:
            raise AssertionError((args, result.returncode, result.stdout, result.stderr))
        return result.stdout

    project = work / "Heater.numinet"
    simulation = work / "Simulation.csv"
    source = work / "Sensor readings.csv"
    command("--new-network", "electrothermal", project)
    model = json.loads(project.read_text())
    model["nodes"][2]["name"] = 'Coil, "A"'
    project.write_text(json.dumps(model))
    command("--run-network", project, simulation)
    command("--verify-network", project, simulation)
    with simulation.open(newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    grid = [row[0] for row in rows]

    def at(t, column):
        i = min(len(grid)-2, max(0, bisect.bisect_right(grid, t)-1))
        alpha = (t-grid[i]) / (grid[i+1]-grid[i])
        return (1-alpha)*rows[i][column] + alpha*rows[i+1][column]

    clock = [-0.5, 0, 50.05, 100.11, 180, 205]
    cols = ['Coil, "A" [K]', "t (ms)", "supply (mV)", "operator note"]
    data = [[at(t,3) + 273.15 + (-2.5 if i==3 else 0), t*1000,
             1000*(at(t,1) + (0.25 if i==2 else 0)), "logged"] for i,t in enumerate(clock)]

    def write(header, body):
        with source.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(body)

    write(cols,data)
    report = json.loads(command("--compare-network",project,source))
    assert report["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["model"]==model and len(report["modelSHA256"])==64
    assert report["ignoredColumns"] == ["operator note"] and report["timeColumn"]=="t (ms)"
    assert [c["nodeID"] for c in report["channels"]] == ["heater","supply"]
    for result,expected,t,rms in zip(report["channels"],[2.5,-0.25],[100.11,50.05],[1.25,0.125]):
        assert math.isclose(result["signedError"],expected,abs_tol=1e-10) and math.isclose(result["rms"],rms,abs_tol=1e-10)
        assert result["readings"]==4 and result["excluded"]==2 and result["time"]==t
        assert result["lowerFrame"]==bisect.bisect_right(grid,t)-1 and result["upperFrame"]==bisect.bisect_left(grid,t)
        assert result["nearestFrame"]==min(range(len(grid)),key=lambda i: abs(t-grid[i]))
    command("--verify-network",project,source,success=False)
    if windows:
        native=json.loads(command("--check-network-measurements",project,source,work/"Network measurements.png"))
        assert native["source"]==report["sha256"]
        assert [(x["nodeID"],x["frame"]) for x in native["jumps"]]==[(c["nodeID"],c["nearestFrame"]) for c in report["channels"]]
    (work/"Known offsets.json").write_text(json.dumps(report,indent=2)+"\n")
    good=source.read_bytes()
    invalid = [
        ([cols[0],"time (minutes)",*cols[2:]],data),
        (["heater (V)",*cols[1:]],data),
        ([cols[0],cols[1],"heater (°C)",cols[3]],data),
        ([cols[0],cols[1],cols[2],"time (s)"],data),
        (cols,[data[0],data[2],data[2],data[4]]),
        (cols,[[v,500000+i,w,n] for i,(v,t,w,n) in enumerate(data)]),
        (["unrelated (K)",cols[1],"unrelated (mV)",cols[3]],data),
        (cols,[*data[:2],["invalid",*data[2][1:]],*data[3:]]),
        (cols,[[None,*row[1:]] for row in data]),
    ]
    for headers,body in invalid:
        write(headers,body)
        command("--compare-network",project,source,success=False)
    source.write_bytes(good)
    # Compare the untouched two-instrument log against an independently labelled elapsed-time file.
    raw = work/"Device channels.csv"
    labelled = work/"Elapsed reference.csv"
    mapping = dict(timeColumn="ticks", timeUnit="ms", zero="firstReading", signals={
        "heater":{"column":"Skip","unit":"K"}, "supply":{"column":"ADC","unit":"mV"}})
    setup = work/"Column setup.json"
    setup.write_text(json.dumps(mapping))
    epoch = 1700000000000
    with raw.open("w",newline="") as rf, labelled.open("w",newline="") as lf:
        raw_writer, reference_writer = csv.writer(rf), csv.writer(lf)
        raw_writer.writerow(["Skip","ticks","ADC","batch"])
        reference_writer.writerow(cols)
        for values in data:
            heat,t,power,note = values
            elapsed = round(t - data[0][1])
            raw_writer.writerow([heat,epoch+elapsed,power,note])
            reference_writer.writerow([heat,elapsed,power,note])
    native = json.loads(command("--compare-network",project,raw,"--mapping",setup))
    control = json.loads(command("--compare-network",project,labelled))
    assert native["mapping"] == mapping and native["timeOffsetSeconds"] == epoch/1000
    assert native["ignoredColumns"] == ["batch"] and native["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    for a,b in zip(native["channels"],control["channels"],strict=True):
        for key in ("nodeID","time","rms","signedError","loggerReading","prediction","measurement","readings","excluded"):
            assert a[key] == b[key], (key,a,b)
        original = list(csv.DictReader(raw.open()))[a["loggerReading"]-1]
        assert float(original["ticks"]) == a["loggerTime"] and float(original[a["sourceColumn"]]) == a["loggerValue"]
    saved_report = work/"Saved column setup and results.json"
    saved_report.write_text(json.dumps(native))
    assert json.loads(command("--compare-network",project,raw,"--mapping",saved_report)) == native
    if windows:
        ui = json.loads(command("--check-network-measurements",project,raw,work/"Mapped columns.png","--mapping",saved_report))
        assert ui["source"] == native["sha256"] and len(ui["jumps"]) == 2
        assert ui["reopenedWithoutCSV"] and ui["attachmentUndoRedo"]
    portable = work / "Portable comparison.numinet"
    original = raw.read_bytes()
    command("--attach-network-recording", project, raw, portable, "--mapping", saved_report)
    raw.unlink()
    try:
        assert json.loads(command("--compare-network", portable)) == native
        restored = work / "Original logger rows.csv"
        limited = work / "Limited network.numinet"
        channel = native["channels"][0]
        exact_limit = abs(channel["signedError"])
        command("--set-error-limit", portable, channel["nodeID"], str(exact_limit), limited)
        verdict = json.loads(command("--check-error-limits", limited, "--require-within"))
        assert len(verdict) == 1 and verdict[0]["status"] == "within" and verdict[0]["outside"] == 0
        assert verdict[0]["sourceSHA256"] == native["sha256"] and verdict[0]["compared"] == channel["readings"]
        command("--set-error-limit", limited, channel["nodeID"], "0", limited)
        empty = json.loads(limited.read_text())
        empty["model"]["duration"] = 1e-9
        short = work / "Insufficient overlap.numinet"
        short.write_text(json.dumps(empty))
        short_rows = json.loads(command("--check-error-limits", short))
        assert short_rows[0]["compared"] <= 1 and short_rows[0]["status"] != "within"
        command("--check-error-limits", short, "--require-within", success=False)
        strict = json.loads(command("--check-error-limits", limited))[0]
        assert strict["status"] == "outside" and strict["worstOutside"]["loggerReading"] == channel["loggerReading"]
        assert strict["worstOutside"]["signedError"] == channel["signedError"]
        command("--check-error-limits", limited, "--require-within", success=False)
        command("--export-network-recording", portable, restored)
        assert restored.read_bytes() == original
        command("--verify-network", portable, simulation)
        corrupt = json.loads(portable.read_bytes())
        corrupt["recording"]["sha256"] = "0" * 64
        damaged = work / "Damaged recording.numinet"
        damaged.write_text(json.dumps(corrupt))
        command("--compare-network", damaged, success=False)
        command("--export-network-recording", damaged, restored, success=False)
        assert restored.read_bytes() == original
        command("--compare-network", project, success=False)
        command("--attach-network-recording", project, restored, project, "--mapping", saved_report, success=False)
        assert json.loads(project.read_bytes()) == model
    finally:
        raw.write_bytes(original)
    for key, bad in (("missing", {"column":"absent","unit":"K"}),("reused",{"column":"ADC","unit":"K"}),
                     ("bad unit",{"column":"Skip","unit":"mV"}),("clock",{"column":"ticks","unit":"K"})):
        changed = {**mapping,"signals":{**mapping["signals"],"heater":bad}}
        setup.write_text(json.dumps(changed))
        command("--compare-network",project,raw,"--mapping",setup,success=False)
    setup.write_text(json.dumps({**mapping, "signals":{"deleted":{"column":"Skip","unit":"K"}}}))
    command("--compare-network",project,raw,"--mapping",setup,success=False)
    setup.write_text(json.dumps(mapping))
    command("--compare-network",project,raw,success=False)
    # Fixed, scheduled boundaries are discontinuous, so only exact output times qualify.
    opted=work/"Scheduled.numinet"
    model["version"]=2
    model["nodes"][0]["input"]={"time":[0,100],"value":[12,5],"mode":"hold","gain":1,"name":"Scheduled supply"}
    opted.write_text(json.dumps(model))
    signal=work/"Scheduled.csv"
    signal.write_text("time (s),Supply (V)\n0,12\n0.03,90\n100,5\n199.81,90\n")
    scheduled=json.loads(command("--compare-network",opted,signal))["channels"][0]
    assert scheduled["readings"]==2 and scheduled["excluded"]==2 and scheduled["rms"]==0,scheduled
    print(json.dumps({"knownOffsets":report["channels"],"rejected":len(invalid),"strictReplayPreserved":True,
                      "scheduledExclusions":scheduled["excluded"],"verifiedWindow":windows},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("exe",type=Path)
    parser.add_argument("--work",type=Path)
    parser.add_argument("--window",action="store_true")
    args=parser.parse_args()
    if args.work:
        args.work.mkdir(exist_ok=True, parents=True)
        run(args.exe.resolve(),args.work,args.window)
    else:
        with tempfile.TemporaryDirectory() as temp:
            run(args.exe.resolve(),Path(temp),args.window)
