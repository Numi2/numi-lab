"""Check independent mixed-unit predictions, selection on early readings, and portable replay."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile


def check(exe, work, window):
    def run(*args, succeeds=True):
        process = subprocess.run([exe, *args], text=True, capture_output=True)
        if (process.returncode == 0) != succeeds:
            raise AssertionError((args, process.stdout, process.stderr))
        return process.stdout

    def write(path, value):
        path.write_text(json.dumps(value, allow_nan=False) + "\n")

    project = work / "Heater design.numinet"
    csvfile = work / "Bench challenge.csv"
    study = work / "Measured settings.numistudy"
    run("--new-network", "electrothermal", project)
    model = json.loads(project.read_text())
    model.update(duration=10, steps=20, version=2)
    model["links"][-1]["resistance"] = 4
    model["nodes"][2]["capacity"] = 2
    model["nodes"][0]["input"] = {"time": [0, 8], "value": [12, 12], "mode": "hold", "gain": 1, "name": "supply"}
    write(project, model)

    def expected(t, resistance):
        # The 12 V source dissipates 12 W. The thermal branch uses backward Euler at 0.5 s.
        def step(k):
            return 20 + 12 * resistance * (1 - (1 + .5 / (2 * resistance)) ** -k)
        left = math.floor(t * 2)
        return step(left) + (2 * t - left) * (step(left + 1) - step(left))

    times = [-1, 0, 1, 1.25, 3, 4, 5, 6.625, 8, 9, 10, 11]
    def observed(t):
        return expected(t, 3 if t <= 4 else 2)
    with csvfile.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Supply (mV)", "time (ms)", "heater [K]"])
        for t in times:
            writer.writerow([12000, 1000 * t, 273.15 + observed(t)])

    run("--make-recording-study", project, csvfile, "heater", study, "4")
    run("--verify-study", study)
    saved = json.loads(study.read_text())
    original = csvfile.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    for source in saved["observationSources"].values():
        assert source["sha256"] == digest and source["skippedReadings"] == 1
        assert source["sweepRecordingReadings"] == len(times)
    # Scoring and replay on a different Mac cannot depend on finding this CSV again.
    csvfile.unlink()
    scores = json.loads(run("--score-recording-study", study))
    run("--verify-study", study)
    csvfile.write_bytes(original)
    valid = [t for t in times if 0 <= t <= 10]
    heat = [row for row in scores if row["signalID"] == "heater"]
    volt = [row for row in scores if row["signalID"] == "supply"]
    assert len(heat) == len(volt) == 4
    assert heat[0]["setting"] == 3 and min(heat, key=lambda row: row["holdout"]["rms"])["setting"] == 2
    def rms(values):
        return math.sqrt(sum(x*x for x in values) / len(values))
    for row in heat:
        errors = [expected(t, row["setting"]) - observed(t) for t in valid]
        ix = max(range(len(valid)), key=lambda j: abs(errors[j]))
        assert row["count"] == len(valid) and row["excluded"] == 2
        for actual, value in [(row["rms"], rms(errors)), (row["maximum"], abs(errors[ix])),
                              (row["fit"]["rms"], rms(errors[:5])), (row["holdout"]["rms"], rms(errors[5:]))]:
            assert math.isclose(actual, value, abs_tol=1e-11), (row, actual, value)
        assert (row["fit"]["count"], row["holdout"]["count"]) == (5,5)
        assert row["worstTime"] == valid[ix] and row["loggerReading"] == times.index(valid[ix])+1
    assert [r["run"] for r in volt] == [0,1,2,3]
    assert all(r["unit"]=="V" and r["rms"]==0 and r["count"]==8 and r["excluded"]==4 for r in volt)
    assert all(r["fit"]["count"]==r["holdout"]["count"]==4 for r in volt)
    detail = work / "Sample errors.csv"
    run("--export-study-errors", study, detail)
    with detail.open(newline="") as f:
        exported = list(csv.DictReader(f))
    recorded = [r for r in exported if "Recorded channel" in r.values()]
    assert len(recorded) == (10+8)*4, len(recorded)
    # Each logger row may carry voltage, temperature, both, or neither.
    staggered = work / "Staggered.csv"
    heat_times = {0, 1.25, 4, 6.625, 9, 10}
    volt_times = {0, 1, 1.25, 3, 5, 8, 10}
    with staggered.open("w", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(["Supply (mV)", "time (ms)", "heater [K]"])
        for t in times:
            temp = 273.15 + observed(t) + (100 if t == 9 else 0)
            writer.writerow([12000 if t in volt_times else "", t*1000, temp if t in heat_times else ""])
    multirate = work / "Staggered.numistudy"
    report = json.loads(run("--compare-network", project, staggered))
    by_id = {c["nodeID"]: c for c in report["channels"]}
    assert by_id["heater"]["loggerReading"] == times.index(9)+1
    assert by_id["heater"]["missingInInterval"] == len(valid)-len(heat_times)
    assert by_id["supply"]["readings"] == len(volt_times)-1
    run("--make-recording-study", project, staggered, "heater", multirate, "4")
    run("--verify-study", multirate)
    multi_scores = json.loads(run("--score-recording-study", multirate))
    for item in multi_scores:
        if item["signalID"] == "heater":
            assert item["loggerReading"] == times.index(9)+1 and item["count"] == len(heat_times)
    multi_csv = work / "Staggered errors.csv"
    run("--export-study-errors", multirate, multi_csv)
    with multi_csv.open(newline="") as f:
        points = [r for r in csv.DictReader(f) if r["comparison"] == "Recorded channel"]
    for row in points:
        t = float(row["logger_time_s"])
        assert t == times[int(row["logger_reading"])-1]
        assert t in (heat_times if row["signal"] == "heater" else volt_times)
    damaged = json.loads(multirate.read_text())
    damaged["observationSources"]["heater"]["loggerReadings"][1] = 1
    corrupt = work / "Invalid row index.numistudy"
    write(corrupt, damaged)
    run("--verify-study", corrupt, succeeds=False)
    # Historical observation mappings are baseline-only. Preserve their export scope.
    historic = json.loads(study.read_text())
    historic.pop("recordingFitEnd")
    for source in historic["observationSources"].values():
        source.pop("sweepRecordingReadings")
    modified = work / "Historical.numistudy"
    write(modified, historic)
    legacy = work / "Historical errors.csv"
    run("--export-study-errors", modified, legacy)
    with legacy.open(newline="") as f:
        assert len([r for r in csv.DictReader(f) if "Recorded channel" in r.values()]) == 18
    run("--score-recording-study", modified, succeeds=False)
    # A single fit sample cannot identify a setting; every candidate reports missing fit RMS.
    sparse = dict(saved, recordingFitEnd=0)
    write(modified, sparse)
    assert all(r["fit"]["count"] == 1 and r["fit"].get("rms") is None for r in json.loads(run("--score-recording-study", modified)))
    for end in ("inf", "no", "10", "-1"):
        run("--make-recording-study", project, csvfile, "heater", modified, end, succeeds=False)
    saved["observationSources"]["heater"]["sweepRecordingReadings"] = 2
    write(modified, saved)
    run("--verify-study", modified, succeeds=False)
    modified.unlink()
    legacy.unlink()
    write(work / "Scores.json", scores)
    result = {"fitWinner": heat[0], "lowerLaterRMS": min(heat,key=lambda row:row["holdout"]["rms"]),
              "measuredComparisons": len(scores), "matchedErrorRows": len(recorded), "rawSHA256": digest}
    if window:
        result["window"] = json.loads(run("--check-recording-study-window", project, csvfile, work / "Recording errors.png", "4"))
        assert result["window"]["source"] == digest and result["window"]["restoredComparison"]
        assert result["window"]["reopenedWithoutCSV"] and result["window"]["attachmentUndoRedo"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--window", action="store_true")
    args = parser.parse_args()
    if args.work:
        args.work.mkdir(exist_ok=True, parents=True)
        check(args.exe.resolve(), args.work, args.window)
    else:
        with tempfile.TemporaryDirectory() as temp:
            check(args.exe.resolve(), Path(temp), args.window)
