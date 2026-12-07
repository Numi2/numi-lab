"""Check the shipping network CLI against exact transients and conservation."""
import csv
import json
import math
import pathlib
import subprocess
import sys
import tempfile

exe = pathlib.Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as temp:
    root = pathlib.Path(temp)
    project, trace = root / "test.numinet", root / "trace.csv"

    def cmd(*args, ok=True):
        result = subprocess.run([exe, *args], capture_output=True, text=True)
        assert (result.returncode == 0) == ok, (args, result.stdout, result.stderr)
        return result

    def solve(model):
        project.write_text(json.dumps(model))
        cmd("--run-network", project, trace)
        cmd("--verify-network", project, trace)
        with trace.open(newline="") as stream:
            reader = csv.reader(stream)
            names = next(reader)
            assert len(names) == 1 + len(model["nodes"])
            return [list(map(float, row)) for row in reader]

    for domain in ("thermal", "electrical"):
        cmd("--new-network", domain, project)
        m = json.loads(project.read_text())
        src, boundary = m["nodes"]
        tau = src["capacity"] * m["links"][0]["resistance"]
        errors = []
        for steps in (500, 1000):
            m["steps"] = steps
            rows = solve(m)
            assert len(rows) == steps + 1 and rows[-1][0] == m["duration"]
            expected = lambda t: boundary["initial"] + (src["initial"]-boundary["initial"])*math.exp(-t/tau)
            assert all(row[2] == boundary["initial"] for row in rows)
            peak = max(abs(row[1]-expected(row[0])) for row in rows)
            errors.append(peak)
        assert errors[0] / errors[1] > 1.98, errors
        assert errors[0] / abs(src["initial"]-boundary["initial"]) < .002
        print(domain, "maximum analytic errors (500 and 1000 steps)", errors)

    # Two insulated bodies with unequal capacities. A duplicate parallel edge
    # halves resistance, changing the equilibration time without losing energy.
    m.update(domain="thermal", duration=8, steps=1600, nodes=[
        dict(id="a", name='Block, "A"', initial=80, capacity=2, source=0),
        dict(id="b", name="Block B", initial=20, capacity=4, source=0)],
        links=[{"from":"a", "to":"b", "resistance":3} for _ in range(2)])
    rows = solve(m)
    residual = max(abs(2*a+4*b-240) for t,a,b in rows)
    assert residual < 1e-9
    assert max(abs(a-(40+40*math.exp(-t/2))) for t,a,b in rows) < .02
    print("closed two-body heat balance residual (J)", residual)

    # Inject 3 W into a disconnected 2 J/K node and hold the other at equilibrium.
    m.update(links=[])
    m["nodes"][0]["source"] = 3
    assert max(abs(a-80-1.5*t)+abs(b-20) for t,a,b in solve(m)) < 1e-9
    content = trace.read_text().splitlines()
    content[5] = content[5].replace(",", ",1", 1)
    trace.write_text("\n".join(content)+"\n")
    assert "sample 4" in cmd("--verify-network", project, trace, ok=False).stderr
    cmd("--run-network", project, project, ok=False)
    assert json.loads(project.read_text()) == m
    for changes in (dict(steps=0), dict(duration=-1), dict(version=2), dict(links=[{"from":"a","to":"unbound","resistance":3}]),
                    dict(nodes=[m["nodes"][0],m["nodes"][0]])):
        project.write_text(json.dumps({**m,**changes}))
        cmd("--run-network", project, trace, ok=False)

    cmd("--new-network", "electrothermal", project)
    m = json.loads(project.read_text())
    rows = solve(m)
    # 12 V across 12 ohms deposits 12 W. 20 J/K to ambient through 2 K/W.
    err = max(abs(h - (20 + 24*(1-math.exp(-t/40)))) for t,v,g,h,a in rows)
    assert err < .023 and rows[-1][3] > 43
    print("heater maximum analytic error (C)", err)

    # An algebraic divider must already satisfy KCL at sample zero. Its
    # lower resistor delivers half the heater power of the original circuit
    # when each of the two resistors is six ohms.
    mid = dict(id="mid",name="Junction",initial=777,capacity=0,source=0,domain="electrical")
    m["nodes"].append(mid)
    m["links"][0] = {"from":"mid","to":"return","resistance":6,"heatNode":"heater"}
    m["links"].append({"from":"supply","to":"mid","resistance":6})
    rows = solve(m)
    assert all(abs(row[-1]-6)<1e-12 for row in rows)
    assert max(abs(row[3]-(20+12*(1-math.exp(-row[0]/40)))) for row in rows)<.012

    # Stored electrical energy heats an insulated body as a capacitor discharges.
    m["nodes"] = [dict(id="c",name="Storage",capacity=.02,initial=10,source=0,domain="electrical"),
                  dict(id="g",name="Ground",initial=0,source=0,domain="electrical"),
                  dict(id="h",name="Load",initial=20,source=0,capacity=.25,domain="thermal")]
    m.update(links=[{"from":"c","to":"g","resistance":50,"heatNode":"h"}], duration=3)
    energy_errors = []
    for steps in (500,1000):
        m["steps"] = steps
        rows = solve(m)
        energy_errors.append(max(abs(.5*.02*v*v+.25*(h-20)-1) for t,v,g,h in rows))
    assert energy_errors[1] < .0015 and energy_errors[0]/energy_errors[1] > 1.99
    print("discharge energy residual (J) for 500 and 1000 steps", energy_errors)
    m["nodes"][-1]["capacity"] = 0
    project.write_text(json.dumps(m))
    assert "junction" in cmd("--run-network",project,trace,ok=False).stderr

    netlist = root / "capacitor.cir"
    deck = """RC experiment
V1 supply 0 DC 5
R1 supply out 1K
C1 out 0 100u IC=0.25
I1 0 out 1m
.tran 1m 500m UIC
.end
"""
    netlist.write_text(deck)
    cmd("--run-network",netlist,trace)
    with trace.open() as stream:
        reader = csv.DictReader(stream)
        err = max(abs(float(row["out (V)"])-(6-5.75*math.exp(-float(row["time (s)"])/.1))) for row in reader)
    assert err < .011
    netlist.write_text(deck.replace(" UIC",""))
    cmd("--run-network",netlist,trace)
    with trace.open() as stream:
        assert all(abs(float(row["out (V)"])-6)<1e-12 for row in csv.DictReader(stream))
    netlist.write_text(deck.replace("100u IC=0.25","100u IC=0.25\nL1 out 0 1m"))
    assert "line 5" in cmd("--run-network",netlist,trace,ok=False).stderr

    # Check every local energy balance on a sparse cyclic graph with Cholesky fill-in.
    count = 20
    nodes = [dict(id=f"n{i}", name=f"Storage {i}", initial=20+i, capacity=1+i%3, source=i%2) for i in range(count)]
    edges = [(i, (i+1)%count, float(1+i%5)) for i in range(count)] + [(2,12,3.), (5,15,2.)]
    model = dict(version=1, domain="thermal", duration=2, steps=40, nodes=nodes,
                 links=[{"from":f"n{i}", "to":f"n{j}", "resistance":r} for i,j,r in edges])
    rows = solve(model)
    greatest = 0
    for before, after in zip(rows, rows[1:]):
        flux = [float(node["source"]) for node in nodes]
        for i,j,r in edges:
            transferred = (after[1+j] - after[1+i]) / r
            flux[i] += transferred
            flux[j] -= transferred
        for i,node in enumerate(nodes):
            supplied = flux[i] * (after[0]-before[0])
            stored = node["capacity"] * (after[1+i]-before[1+i])
            greatest = max(greatest, abs(stored-supplied))
    assert greatest < 1e-10, greatest
    print("cyclic network maximum per-node energy discrepancy (J)", greatest)
