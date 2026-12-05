"""Validate native normal forces with BDS hardware traces and the Smith–Ditroilo drop trials.

Prepare inputs per docs/MACOS.md. Run 'fit' once, then 'verify' with the frozen
coefficients. Requires numpy, scipy and the same MuJoCo version as the app.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import mujoco as mj
import numpy as np

WORKBOOK_SHA = "8783250a9cdb296c0526a7c4b79c976e02d5ed6830c3ffce5bf6d78675b66e98"
# Calibrated-scale masses in BDSinfo.txt. Keep both selection and original bytes fixed.
STATIC_CASES = (
    (
        "BDS00001",
        54.2,
        "479a8ae24f0804c27a3b46166ec079f2f48db7fc85047ee4e46ed6bb93bd750b",
    ),
    (
        "BDS00013",
        44.0,
        "3d77b152b355c6bf8790d8dd777aec40e5b936da39281a0ee514d160f7928c2a",
    ),
    (
        "BDS00028",
        63.4,
        "b490d56e23c6dccee1881ee20b582314b1a7bf57cca68b6bfddcb877b2dc1781",
    ),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def drop_trials(workbook, high, surface=0):
    # The authors sorted the columns. Only compare independent group summaries.
    with zipfile.ZipFile(workbook) as z:
        rows = ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
    first = ord("B" if high else "K") + 2 * surface
    columns = (chr(first), chr(first + 1))
    peaks, rates = [], []
    for row in rows:
        i = int(row.get("r"))
        if 4 <= i <= 63:
            cells = {c.get("r"): c for c in row}
            for out, col in zip((peaks, rates), columns):
                out.append(float(cells[col + str(i)].findtext("{*}v")))
    assert len(peaks) == len(rates) == 60
    return np.array(peaks), np.array(rates)


def trimmed(y):
    return float(np.mean(np.sort(y)[2:-2]))


def drop_xml(height, stiffness, damping):
    geom = (
        f'solref="{-stiffness:.17g} {-damping:.17g}" solimp=".95 .95 .001" condim="1"'
    )
    return f"""<mujoco model="2 kg medicine ball"><option timestep=".0002" integrator="Euler"/>
    <default><geom {geom}/></default><worldbody><geom type="plane" size="1 1 .01" name="plate"/>
    <body pos="0 0 {height + 0.1:.17g}"><joint type="slide" axis="0 0 1" name="height"/>
    <geom type="sphere" size=".1" mass="2" name="ball"/></body></worldbody></mujoco>"""


def reference(xml, steps, skip=0):
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    if skip:
        mj.mj_step(m, d, nstep=skip)
    force = np.zeros(steps + 1 - skip)
    wrench = np.zeros(6)
    for i in range(len(force)):
        mj.mj_forward(m, d)
        for c in range(d.ncon):
            mj.mj_contactForce(m, d, c, wrench)
            force[i] += wrench[0]
        if i + 1 < len(force):
            mj.mj_step(m, d)
    return force


def peak_and_rate(f, *, nominal=False):
    i = int(np.argmax(f))
    indices = np.flatnonzero(f[: i + 1] > 10)
    if not len(indices) or indices[0] >= i:
        raise ValueError("No resolved rise from onset to the peak at 5 kHz")
    j = int(indices[0])
    onset = 10.0 if nominal else f[j]
    return float(f[i]), float((f[i] - onset) / ((i - j) * 0.0002))


def fit_legacy(source, out):
    from scipy.optimize import brentq

    assert digest(source / "force.xlsx") == WORKBOOK_SHA
    measured, rates = drop_trials(source / "force.xlsx", high=False)
    peak, rate = trimmed(measured), trimmed(rates)
    trials = []

    def rollout(k, b):
        xml = drop_xml(0.61, k, b)
        # Retain the historical low-only, nominal-threshold fit for old workbenches.
        pulse = reference(xml, 1900, skip=1700)
        try:
            return peak_and_rate(pulse, nominal=True)
        except ValueError:
            return float(np.max(pulse)), float("inf")

    for b in np.linspace(5, 190, 38):

        def residual(logk, b=b):
            return rollout(np.exp(logk), b)[0] - peak

        if residual(7) * residual(13) >= 0:
            continue
        k = float(np.exp(brentq(residual, 7, 13)))
        pk, rfd = rollout(k, b)
        trials.append((abs(rfd / rate - 1), k, b, pk, rfd))
    _, k, b, pk, rfd = min(trials)
    dump(
        out,
        {
            "stiffness": k,
            "damping": b,
            "lowHeight": 0.61,
            "lowMeasuredPeakN": peak,
            "lowMeasuredRFD": rate,
            "lowPredictedPeakN": pk,
            "lowPredictedRFD": rfd,
            "sourceSHA256": digest(source / "force.xlsx"),
            "dt": 0.0002,
        },
    )


def native(cli, xml, name, out, steps=None, log=None):
    f = out / (name + ".xml")
    f.write_text(xml)
    base = out / (name + "-base.numibench")
    doc = out / (name + ".numibench")

    def run(*args):
        subprocess.run([cli, *args], check=True, stdout=subprocess.DEVNULL)

    run("--make-mechanism", f, base)
    if log:
        run("--record-controls", base, log, doc)
    else:
        contents = json.loads(base.read_text())
        contents["mechanism"].update(steps=steps, drive=0)
        base.write_text(json.dumps(contents))
        run("--run-bench", base, doc)
    run("--verify-bench", doc)
    m = json.loads(doc.read_text())["mechanism"]
    assert m["backend"] != "mujoco" and "compatible_stages=0 " in m["diagnostics"]
    trace = np.genfromtxt(io.StringIO(m["trace"]), delimiter=",", names=True)
    return trace["contact_normal_N"]


def static_xml(mass):
    template = f"""<mujoco><option timestep=".01"/><worldbody>
    <geom name="plate" type="plane" size="1 1 .01" condim="1" solref=".06 1"/>
    <body pos="0 0 .1"><joint name="height" type="slide" axis="0 0 1"/>
    <geom name="support" type="sphere" size=".1" mass="{mass}" condim="1" solref=".06 1"/>
    </body></worldbody>"""
    m = mj.MjModel.from_xml_string(template + "</mujoco>")
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=400)
    return template + f'<keyframe><key qpos="{d.qpos[0]:.17g}"/></keyframe></mujoco>'


def fit(source, out):
    from fit_impact_contact import fit as fit_materials
    import tempfile

    profile = Path(__file__).with_name("force_profiles") / "low-height-transfer.json"
    with tempfile.TemporaryDirectory() as scratch:
        material = Path(scratch) / "materials.json"
        fit_materials(source / "force.xlsx", profile, material)
        dump(
            out,
            {
                "model": "velocity-dependent-normal-impact-v1",
                "sourceSHA256": WORKBOOK_SHA,
                "surfaces": json.loads(material.read_text()),
            },
        )


def legacy_drops(cli, source, out, coeff):
    results = {}
    for high, h in [(False, 0.61), (True, 1.39)]:
        name = "drop-high" if high else "drop-low"
        xml = drop_xml(h, coeff["stiffness"], coeff["damping"])
        steps = int((np.sqrt(2 * h / 9.81) + 0.034) / 0.0002)
        y = native(cli, xml, name, out, steps=steps)
        oracle = reference(xml, steps)
        peaks, rates = drop_trials(source / "force.xlsx", high)
        peak, rate = peak_and_rate(y)
        results[name] = {
            "trials": len(peaks),
            "referenceMeanN": trimmed(peaks),
            "referenceRangeN": [min(peaks), max(peaks)],
            "predictedPeakN": peak,
            "allTrialPeakRMS_N": float(np.sqrt(np.mean((peak - peaks) ** 2))),
            "trialsWithin10Pct": int(np.sum(np.abs(peak / peaks - 1) <= 0.10)),
            "peakErrorPct": 100 * (peak / trimmed(peaks) - 1),
            "predictedRFD": rate,
            "nominalThresholdRFD": peak_and_rate(y, nominal=True)[1],
            "referenceRFD": trimmed(rates),
            "RFDErrorPct": 100 * (rate / trimmed(rates) - 1),
            "oracleMaxDiffN": float(np.max(np.abs(y - oracle))),
        }
        np.savetxt(
            out / (name + "-forces.csv"),
            np.c_[np.arange(len(y)) * 0.0002, y, oracle],
            delimiter=",",
            header="time_s,numi_N,mujoco_N",
            comments="",
        )
    return results


def calibrated_drops(cli, source, out):
    import shutil
    from impact_contact import verify as verify_impacts, STEP, oracle

    records = verify_impacts(
        source / "force.xlsx", source / "contact-fit.json", cli, out
    )
    results = {}
    for r in records:
        peak_error, rate_error, historical_rate_error = map(abs, r["errorPct"])
        if peak_error >= 1 or max(rate_error, historical_rate_error) >= 5:
            raise ValueError(
                f"Measured material missed its peak or rise-rate limit: {r['case']} {r['errorPct']}"
            )
        key = r["case"]
        if not key.startswith("bare-"):
            continue
        high = key.endswith("-high")
        height = 1.39 if high else 0.61
        name = "drop-high" if high else "drop-low"
        peak, rate, nominal = r["prediction"]
        trials, _ = drop_trials(source / "force.xlsx", high)
        for suffix in (".numibench", ".xml"):
            shutil.copyfile(out / (key + suffix), out / (name + suffix))
        doc = json.loads((out / (key + ".numibench")).read_text())["mechanism"]
        trace = np.genfromtxt(io.StringIO(doc["trace"]), delimiter=",", names=True)
        forces = trace["contact_normal_N"]
        other = oracle((out / (key + ".xml")).read_text(), len(forces))
        np.savetxt(
            out / (name + "-forces.csv"),
            np.c_[np.arange(len(forces)) * STEP, forces, other],
            delimiter=",",
            header="time_s,numi_N,mujoco_N",
            comments="",
        )
        results[name] = dict(
            trials=r["trials"],
            referenceMeanN=r["reference"][0],
            referenceRangeN=[min(trials), max(trials)],
            predictedPeakN=peak,
            allTrialPeakRMS_N=r["peakTrialRMSE_N"],
            trialsWithin10Pct=int(np.sum(abs(peak / trials - 1) <= 0.1)),
            peakErrorPct=r["errorPct"][0],
            predictedRFD=rate,
            referenceRFD=r["reference"][1],
            RFDErrorPct=r["errorPct"][1],
            nominalThresholdRFD=nominal,
            oracleMaxDiffN=r["oracleMaxN"],
            calibration="two measured heights per surface",
            simulationStartAfterRelease_s=float(np.sqrt(2 * (height - 0.001) / 9.81)),
        )
    return results


def verify(cli, source, out):
    coeff = json.loads((source / "contact-fit.json").read_text())
    assert coeff["sourceSHA256"] == digest(source / "force.xlsx") == WORKBOOK_SHA
    if "model" not in coeff:
        results = legacy_drops(cli, source, out, coeff)
    elif coeff["model"] == "velocity-dependent-normal-impact-v1":
        results = calibrated_drops(cli, source, out)
    else:
        raise ValueError("Unknown impact calibration schema")
    for name, mass, expected_hash in STATIC_CASES:
        raw = source / (name + ".txt")
        assert digest(raw) == expected_hash
        with raw.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        t = np.array([float(r["Time[s]"]) for r in rows])
        measured = np.array([float(r["Fz[N]"]) for r in rows])
        assert len(t) == 6000 and np.allclose(np.diff(t), 0.01)
        log = out / (name + ".csv")
        np.savetxt(
            log,
            np.c_[t, measured],
            delimiter=",",
            header="time [s],normal.plate.support [N]",
            comments="",
        )
        xml = static_xml(mass)
        y = native(cli, xml, name, out, log=log)[: len(t)]
        # The reference must use the same equilibrium keyframe.
        m = mj.MjModel.from_xml_string(xml)
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, 0)
        of = []
        f6 = np.zeros(6)
        for _ in t:
            mj.mj_forward(m, d)
            mj.mj_contactForce(m, d, 0, f6)
            of.append(f6[0])
            mj.mj_step(m, d)

        def rms(a, measured=measured):
            return float(np.sqrt(np.mean((a - measured) ** 2)))

        results[name] = {
            "rows": len(t),
            "massKg": mass,
            "measurementSHA256": digest(raw),
            "measuredMeanN": float(measured.mean()),
            "predictedMeanN": float(y.mean()),
            "meanErrorN": float(y.mean() - measured.mean()),
            "rmsN": rms(y),
            "meanPctBW": 100 * (y.mean() - measured.mean()) / (mass * 9.81),
            "rmsPctBW": 100 * rms(y) / (mass * 9.81),
            "oracleMaxDiffN": float(np.max(np.abs(np.array(of) - y))),
            "zeroRmsN": rms(0),
            "massPlus10PctRmsN": rms(1.1 * mass * 9.81),
        }
    results["drop-high"]["linearSpeedScaledPeakN"] = trimmed(
        drop_trials(source / "force.xlsx", False)[0]
    ) * np.sqrt(1.39 / 0.61)
    dump(out / "force-results.json", results)
    for case, metrics in results.items():
        assert metrics["oracleMaxDiffN"] < 1e-5, (case, metrics)
        if "rmsPctBW" in metrics:
            assert abs(metrics["meanPctBW"]) <= 5 and metrics["rmsPctBW"] <= 5
            assert (
                min(metrics["zeroRmsN"], metrics["massPlus10PctRmsN"]) > metrics["rmsN"]
            )
    assert abs(results["drop-high"]["peakErrorPct"]) <= 10
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fit", "fit-legacy", "verify"])
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cli", type=Path)
    a = p.parse_args()
    assert mj.__version__ == "4.1.0"
    if a.action == "fit":
        fit(a.source, a.out)
    elif a.action == "fit-legacy":
        fit_legacy(a.source, a.out)
    else:
        a.out.mkdir(exist_ok=True, parents=True)
        verify(a.cli, a.source, a.out)
