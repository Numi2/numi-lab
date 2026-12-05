"""Replay a measured aperture through a reduced foam compression fixture."""

import hashlib
import io
import json
import subprocess
from pathlib import Path

import foam_recordings as compression
import mujoco as mj
import numpy as np
from foam_material import features
from mujoco import rollout


def first_cycle_gain(q, expected):
    t, w, f = q["t"], q["w"], q["f"]
    prefix = np.flatnonzero(t < 18)
    opened = w[prefix].max()
    close = prefix[w[prefix] < opened - 2.0]
    if not len(close):
        raise ValueError("No calibration closure in the registration prefix")
    start = close[0]
    release = prefix[(prefix > start) & (w[prefix] > opened - 0.75)]
    if not len(release):
        raise ValueError("No completed calibration squeeze in the registration prefix")
    stop = release[0]
    ref = f[start : stop + 1]
    pred = expected[start : stop + 1]
    gain = (np.mean(ref * pred) + ref.max() * pred.max()) / (
        np.mean(pred**2) + pred.max() ** 2
    )
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Positive calibration response required")
    return float(gain), float(t[start]), float(t[stop])


def simulate(cli, model, q, out, commission=False):
    work = out / q["id"]
    work.mkdir(parents=True, exist_ok=True)
    X, names = features(q["w"], model["family"])
    terms = model["terms"]
    # Each position actuator is a parallel material spring with a measured or
    # history-dependent extension. Release the accumulated tensile trial stress.
    inputs = np.array([X[:, names.index(tuple(n))] for n, k in terms]).T * 0.001
    stiffness = np.array([1000 * k for n, k in terms])
    inputs[(inputs @ stiffness) < 0] = 0
    calibration = None
    if commission:
        gain, t0, t1 = first_cycle_gain(q, inputs @ stiffness)
        gain = float(format(gain, ".12g"))
        stiffness = stiffness * gain
        calibration = {"stiffnessScale": gain, "startSecond": t0, "endSecond": t1}
    actors = "".join(
        f'<position name="branch{i}" joint="compression" kp="{k:.15g}"/>'
        for i, k in enumerate(stiffness)
    )
    xml = f"""<mujoco model="2F-85 foam compression"><option gravity="0 0 0" timestep=".01"/>
      <default><geom condim="1" solimp=".9999 .9999 .001" solref=".02 1"/></default>
      <worldbody><geom name="cell" type="plane" size=".2 .2 .01"/>
      <body name="pad" pos="0 0 .00999999"><joint name="compression" type="slide" axis="0 0 -1"/>
      <geom name="tip" type="sphere" size=".01" mass=".25"/></body></worldbody>
      <actuator>{actors}</actuator></mujoco>"""
    scene = work / "fixture.xml"
    scene.write_text(xml)
    folded = work / "aperture.csv"
    fields = [f"ctrl.branch{i} [m]" for i in range(len(terms))]
    np.savetxt(
        folded,
        np.c_[q["t"] - q["t"][0], inputs, q["f"]],
        delimiter=",",
        comments="",
        fmt="%.12g",
        header=",".join(["time [s]", *fields, "normal.cell.tip [N]"]),
    )

    def run(*args):
        subprocess.run([cli, *args], check=True, stdout=subprocess.DEVNULL)

    base = work / "base.numibench"
    doc = work / "Closure.numibench"
    mapping = work / "map.json"
    run("--make-mechanism", scene, base)
    run("--suggest-controls", base, folded, mapping)
    spec = json.loads(mapping.read_text())
    for ch in spec["channels"]:
        if ch["column"] in fields:
            ch["modelUnit"] = "m"
    mapping.write_text(json.dumps(spec))
    run("--record-controls", base, folded, doc, mapping)
    run("--verify-bench", doc)
    rec = json.loads(doc.read_bytes())["mechanism"]
    if rec["backend"] == "mujoco" or "compatible_stages=0 " not in rec["diagnostics"]:
        raise ValueError("Native backend required")
    pred = np.genfromtxt(io.StringIO(rec["trace"]), delimiter=",", names=True)[
        "contact_normal_N"
    ]
    sensor = '<sensor><contact geom1="tip" geom2="cell" data="force" reduce="netforce"/></sensor>'
    m = mj.MjModel.from_xml_string(xml.replace("</mujoco>", sensor + "</mujoco>"))
    _, force = rollout.rollout(m, mj.MjData(m), np.zeros(3), control=inputs[None, :, :])
    oracle = -force[0, :, 2]
    if len(pred) != len(oracle):
        raise ValueError((len(pred), len(oracle)))
    delta = float(np.max(abs(pred - oracle)))
    if not np.isfinite(delta) or delta > 1e-5:
        raise ValueError(f"{doc}: {delta} N oracle difference")
    np.savetxt(
        work / "comparison.csv",
        np.c_[q["t"], q["w"], q["f"], pred, oracle],
        fmt="%.11g",
        delimiter=",",
        header="robot_time_s,aperture_mm,load_cell_N,native_normal_N,mujoco_normal_N",
        comments="",
    )
    metrics = compression.metrics(q, pred)
    metrics.update(
        calibration=calibration,
        assumedEncoderClock=q.get("assumedEncoderClock", q["speed"] == "manualspeed"),
        id=q["id"],
        material=q["mat"],
        speed=q["speed"],
        clockOffsetSeconds=q["clockOffset"],
        prefixCorrelation=q["clockCorr"],
        oracleMaxN=delta,
        firstScoredSecond=q.get("scoreStart", 34),
        traceSHA256=hashlib.sha256(rec["trace"].encode()).hexdigest(),
    )
    metrics["rmsPass"] = metrics["rmsN"] <= max(
        2, 0.15 * (metrics["maxN"] - metrics["minN"])
    )
    metrics["peakPass"] = abs(metrics["peakErrorN"]) <= max(3, 0.15 * metrics["maxN"])
    return metrics


def evaluate(data, profile, manifest, cli, out, commission=False):
    entries = json.loads(manifest.read_text())
    expected = {data / Path(row[0]).relative_to("osf-raw") for row in entries}
    actual = {
        p for pattern in ("*/Robot/*.txt", "*/Sensor/*.csv") for p in data.glob(pattern)
    }
    if expected != actual:
        raise ValueError("Hardware corpus differs from the pinned list")
    for name, _, sha in entries:
        path = data / Path(name).relative_to("osf-raw")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected hardware recording {path}")
    model = json.loads(profile.read_text())
    results = []
    for q in compression.load(data, "test"):
        results.append(simulate(cli, model[q["mat"]], q, out, commission))
        print(results[-1], flush=True)
    (out / "foam-results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "profile", "manifest", "cli", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--commission", action="store_true")
    evaluate(**vars(parser.parse_args()))
