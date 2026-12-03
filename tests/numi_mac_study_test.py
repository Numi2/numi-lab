"""Portable study contracts through the shipping CLI. No GUI or GPU needed."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()

def run(*args, ok=True):
    result = subprocess.run([exe, *args], capture_output=True, text=True)
    assert (result.returncode == 0) == ok, (args, result.stdout, result.stderr)

with tempfile.TemporaryDirectory() as temp:
    base = Path(temp)
    model, study = base / "heater.numinet", base / "heater.numistudy"
    csv, imported = base / "instrument.csv", base / "shared.numistudy"
    run("--new-network", "electrothermal", model)
    run("--make-study", model, study)
    original = json.loads(study.read_text())
    assert original["baseline"] == 2 and original["unit"] == "°C"
    runs = original["runs"]
    assert [r["setting"] for r in runs] == [2, 1.75, 1.5, 1]
    for r in runs:
        k = r["setting"]
        expected = 20 + 12*k*(1-math.exp(-200/(20*k)))
        assert abs(r["reference"]["value"][-1]-expected) < 1e-10
        coarse, fine = r["curve"]["value"][-1], r["refined"]["value"][-1]
        assert abs(fine-expected) < abs(coarse-expected) < 0.01
    assert [r["curve"]["value"][-1] <= original["ceiling"] for r in runs] == [False, False, False, True]
    model.unlink()
    run("--verify-study", study)
    csv.write_text("time (s),value (°C)\n0.1,20.05\n2.3,21.1\n201,44\n")
    for op,key in [("--study-reference","externalReference"),("--study-measurement","measurement")]:
        run(op, study, csv, imported)
        assert json.loads(imported.read_text())[key]["time"] == [0.1,2.3,201]
        run("--verify-study", imported)
    for data in ["time (s),value (K)\n0,20\n1,21\n","time (s),value (°C)\n0,20\n0,21\n",
                 "time (s),value (°C)\n0,nan\n1,21\n","time (s),value (°C)\n201,20\n202,21\n"]:
        csv.write_text(data)
        run("--study-measurement", study, csv, imported, ok=False)
    original["runs"][1]["curve"]["value"][1] += 0.001
    study.write_text(json.dumps(original))
    run("--verify-study", study, ok=False)
    print("Portable studies passed analytical, refinement, limit, unit, overlap and reproduction checks.")

# Logger timestamps need not start at zero or fall on integration ticks.
# Changing later readings must never change either calibrated network.
with tempfile.TemporaryDirectory() as temp:
    import csv
    base = Path(temp)
    data, study = base/"logger.csv", base/"fit.numistudy"
    time_col, signal_col = "Elapsed, seconds", 'Sensor "A"'
    def record(perturb=0.0):
        with data.open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f); w.writerow(["operator",signal_col,time_col])
            for i in range(241):
                t=i + (0.08 if i % 2 else 0)
                y=20+24*(1-(55*math.exp(-t/55)-5*math.exp(-t/5))/50)
                w.writerow(["lab, north",y + (perturb if t > 100 else 0),t+32])
    def calibrate(power=2, end=100, ok=True):
        run("--fit-thermal-step",data,time_col,signal_col,str(power),str(end),study,ok=ok)
    record(); calibrate()
    a=json.loads(study.read_text()); fit=a["thermalFit"]
    assert a["version"]==2 and a["evaluateLimit"] is False and fit["timeOrigin"]==32 and len(fit["training"]["time"])==101
    assert fit["holdout"]["time"][0] > 100 and abs(a["runs"][0]["curve"]["value"][-1]-fit["holdout"]["value"][-1])<0.03
    run("--verify-study",study)
    altered=json.loads(study.read_text()); altered["thermalFit"]["training"]["value"][12]+=4
    study.write_text(json.dumps(altered));run("--verify-study",study,ok=False)
    record(8);calibrate()
    b=json.loads(study.read_text())
    assert a["network"]==b["network"] and fit["control"]==b["thermalFit"]["control"]
    assert a["runs"]==b["runs"] and b["thermalFit"]["holdout"]["value"]!=fit["holdout"]["value"]
    run("--study-measurement",study,data,base/"mapped.numistudy",time_col,signal_col)
    calibrate(power=0,ok=False);calibrate(end=239.5,ok=False);calibrate(end=1,ok=False)
    data.write_text("time,temp\n0,20\n1,23\n1,24\n")
    run("--fit-thermal-step",data,"time","temp","2","1",study,ok=False)
    print("Thermal source mapping, fit reproduction and exclusion of every later reading passed.")
