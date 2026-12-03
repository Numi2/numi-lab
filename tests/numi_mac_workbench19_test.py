"""Run configured experiments through the shipping public entry points."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()


def run(*args, ok=True):
    proc = subprocess.run([exe, *args], capture_output=True, text=True)
    assert (proc.returncode == 0) == ok, (args, proc.stdout, proc.stderr)


def write(path, value):
    path.write_text(json.dumps(value))


with tempfile.TemporaryDirectory() as directory:
    d = Path(directory)
    # A held 4 W load begins at 0.25 s, between two 0.5 s output frames.
    # At the discontinuity the integrated temperature stays continuous.
    p = d / "net.numinet"
    j = d / "recipe.json"
    out = d / "result.numistudy"
    raw = d / "commands.csv"
    model = dict(
        version=1,
        domain="thermal",
        steps=2,
        duration=1,
        nodes=[
            dict(id="a", name="mass", initial=0, source=0, capacity=1),
            dict(id="b", name="air", initial=0, source=0),
        ],
        links=[dict(**{"from": "a", "to": "b"}, resistance=1)],
    )
    write(p, model)
    raw.write_text("Time,Q\n0,0\n0.25,4\n0.5,0\n")
    mapping = dict(
        target="a", csv="commands.csv", time="Time", signal="Q", mode="hold", gain=1
    )
    rec = dict(
        parameter=dict(kind="capacity", target="a"),
        alternatives=[0.5, 2],
        outputs=["a", "b"],
        inputs=[mapping],
    )
    write(j, rec)
    run("--configure-study", p, j, out)
    run("--verify-study", out)
    s = json.loads(out.read_text())
    base = s["runs"][0]
    assert (
        abs(base["curve"]["value"][1] - 0.8) < 1e-12
        and abs(base["curve"]["value"][2] - 0.8 / 1.5) < 1e-12
    )
    assert base.get("reference") is None
    assert [r["signal"]["unit"] for r in base["signals"]] == ["°C", "°C"]
    diag = base["diagnostics"]
    assert (
        diag["steps"] == 3
        and diag["inputEvents"] == 2
        and diag["minimumStep"] == 0.25
        and diag["maximumRelativeResidual"] < 1e-12
    )
    assert s["runs"][1]["curve"]["value"] != base["curve"]["value"]
    s["runs"][1]["signals"][1]["values"][0] += 1
    write(out, s)
    run("--verify-study", out, ok=False)
    # A 0.25 s pulse whose two edges both fall inside a single output interval
    # must deposit heat. A PWL boundary at a sampling instant is right-continuous.
    deck = d / "fixture.cir"
    trace = d / "result.csv"
    for source in ["PULSE(0 2 0.1 0 0 .25 5)", "PWL(0 0 .1 0 .1 2 .35 2 .35 0 1 0)"]:
        deck.write_text(
            "Off-grid RC pulse\nV1 in 0 "
            + source
            + "\nR1 in out 1\nC1 out 0 1\n.tran .5 1 UIC\n.end\n"
        )
        run("--run-network", deck, trace)
        import csv

        with trace.open() as f:
            rows = list(csv.DictReader(f))
        expected = (2 * 0.25 / 1.25) / 1.15
        assert abs(float(rows[1]["out (V)"]) - expected) < 1e-10
        run("--verify-network", deck, trace)
    rec["parameter"] = {"kind": "inputGain", "target": "a"}
    rec["alternatives"] = [0, 2]
    write(j, rec)
    run("--configure-study", p, j, out)
    s = json.loads(out.read_text())
    assert s["runs"][1]["curve"]["value"] == [0, 0, 0]
    assert abs(s["runs"][2]["curve"]["value"][1] - 1.6) < 1e-12
    run("--verify-study", out)
    rec["outputs"] = ["missing"]
    write(j, rec)
    run("--configure-study", p, j, out, ok=False)
    # A single unconnected mass can still be driven, inspected and swept.
    model["links"] = []
    model["nodes"] = model["nodes"][:1]
    write(p, model)
    rec.update(
        outputs=["a"],
        observations=[dict(target="a", csv="commands.csv", time="Time", signal="Q")],
    )
    write(j, rec)
    run("--configure-study", p, j, out)
    run("--verify-study", out)
    saved = json.loads(out.read_text())
    assert abs(saved["runs"][0]["curve"]["value"][-1] - 1) < 1e-12
    assert saved["observations"]["a"]["time"] == [0, 0.25, 0.5]
    saved["runs"][0]["diagnostics"]["steps"] += 1
    write(out, saved)
    run("--verify-study", out, ok=False)
    # Time-varying current sources add to DC injection. Their common voltage
    # boundary stays at zero, and .tran without UIC starts at DC equilibrium.
    deck.write_text(
        "Summed currents\nI1 0 out PWL(0 1 .5 1)\nI2 0 out 2\nR1 out 0 1\nC1 out 0 1\n.tran .25 1\n.end\n"
    )
    run("--run-network", deck, trace)
    with trace.open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(abs(float(row["out (V)"]) - 3) < 1e-12 for row in rows)
print(
    "Event timing, SPICE waveforms, synchronized outputs, physical and input sweeps, residuals and replay passed."
)
