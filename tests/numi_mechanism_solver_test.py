"""Exercise complementarity, saved final state, and dense and sparse Jacobians."""

import csv
import re
from pathlib import Path
import subprocess
import sys
import tempfile

helper = Path(sys.argv[1]).resolve()


def run(*args):
    return subprocess.run([helper, *map(str, args)], check=True, capture_output=True, text=True).stdout


def read(path):
    with path.open() as f:
        return [[float(value) for value in row] for row in list(csv.reader(f))[1:]]


def compare(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert abs(x - y) <= 1e-6 * max(1, abs(y)), (x, y)


with tempfile.TemporaryDirectory() as dirname:
    root = Path(dirname)
    for jacobian in ("dense", "sparse"):
        src = root / "mechanism.xml"
        src.write_text(f"""<mujoco>
          <option jacobian="{jacobian}" timestep=".002"/>
          <worldbody>
            <geom type="plane" size="2 2 .1"/>
            <body pos="0 0 .25"><joint name="a" type="slide" axis="0 0 1" frictionloss=".45"/>
              <geom type="sphere" size=".07" mass="1"/></body>
            <body pos=".3 0 .25"><joint name="b" type="slide" axis="0 0 1" frictionloss=".1"/>
              <geom type="sphere" size=".07" mass="1"/></body>
          </worldbody>
          <equality><joint joint1="a" joint2="b"/></equality>
          <actuator><motor joint="a" gear="30" ctrlrange="-1 1"/></actuator>
        </mujoco>""")
        packed = root / "model.mjb"
        index = root / "elements.tsv"
        run("--compile-mechanism", src, packed, "--inventory-out", index)
        assert "joint\t0\ta" in index.read_text()
        a, b = root / "numi.csv", root / "reference.csv"
        for k, dest in (("projected", a), ("mujoco", b)):
            run("--run-mechanism", packed, dest, k, 300, 0.9, 0, 1)
        native = read(a)
        reference = read(b)
        assert {row[-1] for row in native} >= {0, 2}
        compare(native, reference)
        run("--time-mechanism", packed, a, "projected", 300, 0.9, 0, 1)
        compare(read(a), native[-1:])
    # A preloaded friction row alternates between its two force bounds.
    src.write_text("""<mujoco><option timestep=".002" gravity="0 0 0"/>
        <default><joint type="slide" frictionloss="2" solimpfriction=".99 .99 .001"/>
        <geom type="sphere" size=".03" mass="1" contype="0" conaffinity="0"/></default>
        <worldbody><body><joint name="slide"/><geom/></body>
          <body pos="1 0 0"><joint/><geom/></body></worldbody>
        <actuator><motor joint="slide"/></actuator><keyframe><key ctrl=".9"/></keyframe>
        </mujoco>""")
    run("--compile-mechanism", src, packed)
    run("--run-mechanism", packed, b, "mujoco", 32, .9, 0, 1)
    for backend in ("active-set", "projected", "projected-v2"):
        log = run("--run-mechanism", packed, a, backend, 32, .9, 0, 1)
        work = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)\b", log)}
        if backend == "projected-v2":
            assert work["legacy_fallbacks"] > 0
        else:
            assert work["legacy_fallbacks"] == work["compatible_stages"] == 0
            assert work["damped_steps"] > 0 and work["max_iterations"] <= 5
            compare(read(a), read(b))
print(
    "Dense/sparse constraints, contact transitions, cycling friction and final-state checks passed."
)
