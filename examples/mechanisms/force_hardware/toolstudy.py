"""UR5e normal-axis force-mode response, conditioned on the controller contact flag."""

from pathlib import Path
import re
import sys
import json
import io
import subprocess
import hashlib
import zipfile
import numpy as np
import mujoco as mj
from mujoco import rollout
from scipy.optimize import least_squares
from readtool import arrays

DT = 0.02


def unpack(path):
    m = arrays(path)
    # Validate MATLAB graph series using their actual values, axis, lengths and clock.
    series = [
        x
        for x in m
        if isinstance(x, np.ndarray)
        and x.dtype == np.float64
        and x.ndim == 1
        and len(x) > 1000
    ]
    t, gate, clock, y = series
    assert np.array_equal(t, clock, equal_nan=True)
    valid = np.isfinite(t) & np.isfinite(y) & np.isfinite(gate)
    t, gate, y = t[valid], gate[valid], y[valid]
    assert (
        np.all(np.diff(t) >= 0)
        and set(np.unique(gate)) == {0, 1}
        and any(isinstance(x, str) and x == "Fz [N]" for x in m)
    )
    return t, gate, y


def scene(par, sensor=False):
    k, c, return_k, jd, gain, offset = par
    return f'''<mujoco model="UR5e force-mode tool - contact-normal reduced model"><option timestep="{DT}" gravity="0 0 0"/>
    <default><geom condim="1" solref="{-k} {-c}" solimp=".95 .95 .001"/></default>
    <worldbody><geom name="plate" type="plane" size=".2 .2 .01"/>
    <body name="tool" pos="0 0 .016"><joint name="normal_axis" type="slide" axis="0 0 1" stiffness="{return_k}" damping="{jd}"/><geom name="tip" size=".016" mass=".58"/></body></worldbody>
    <actuator><motor name="drive" joint="normal_axis" gear="-1"/></actuator>
    {('<sensor><contact geom1="tip" geom2="plate" data="force" reduce="netforce"/></sensor>' if sensor else "")}</mujoco>'''


def command(par, gate, f):
    return (par[-2] * f + par[-1]) * gate


def simulate(par, force, gate):
    m = mj.MjModel.from_xml_string(scene(par, True))
    d = mj.MjData(m)
    u = command(par, gate, force).reshape(1, -1, 1)
    _, s = rollout.rollout(m, d, np.zeros(3), control=u, persistent_pool=True)
    return -s[0, :, 2]


def fit(src):
    firings = []
    for force in range(1, 11):
        t, g, f = unpack(src / f"przebieg_F{force}_d75.fig")
        onset = np.flatnonzero(np.diff(g) == 1) + 1
        ts = np.arange(0, 1.6, DT)
        med = np.median([np.interp(t[i] + ts, t, f) for i in onset], axis=0)
        settled = np.median(
            [np.mean(f[(t > t[i] + 1.5) & (t < t[i] + 5.5)]) for i in onset]
        )
        firings.append((force, med, settled))

    def residual(logpars):
        p = np.exp(logpars)
        result = []
        for force, med, settled in firings:
            predicted = simulate(p, force, np.ones(90))
            result.extend((predicted[: len(med)] - med).tolist())
            result.extend([3 * (predicted[-1] - settled)] * 8)
        return result

    sol = least_squares(
        residual,
        np.log([200.0, 2.0, 25.0, 2.0, 1.2, 0.4]),
        bounds=np.log(
            [
                [20.0, 0.01, 1.0, 0.05, 0.5, 0.005],
                [6000.0, 100.0, 2000.0, 90.0, 10.0, 6.0],
            ]
        ),
        max_nfev=150,
    )
    return np.exp(sol.x).tolist()


def signed_run(cli, xml, log, work, doc):
    xmlpath = work / "tool.xml"
    base = work / "tool-base.numibench"
    xmlpath.write_text(xml)
    mapping = work / "tool-mapping.json"

    def run(*args):
        subprocess.run([cli, *args], check=True, stdout=subprocess.DEVNULL)

    run("--make-mechanism", xmlpath, base)
    run("--suggest-controls", base, log, mapping)
    fields = json.loads(mapping.read_text())
    c = next(x for x in fields["channels"] if x["column"] == "ctrl.drive [N]")
    c["modelUnit"] = (
        "N"  # Unit transmission on the slide maps newtons to generalized force.
    )
    mapping.write_text(json.dumps(fields))
    run("--record-controls", base, log, doc, mapping)
    m = json.loads(doc.read_bytes())["mechanism"]
    assert m["backend"] != "mujoco" and "compatible_stages=0 " in m["diagnostics"]
    return np.genfromtxt(io.StringIO(m["trace"]), names=True, delimiter=",")[
        "contact_normal_N"
    ]


def evaluate(cli, src, out, par, archive):
    out.mkdir(exist_ok=True, parents=True)
    reports = []
    inputs = sorted(src.glob("*.fig"))
    if len(inputs) != 90:
        raise ValueError("The published corpus contains 90 force and reach conditions")
    hashes = json.loads(
        (
            Path(__file__).resolve().parents[1] / "force_profiles/tool-sources.json"
        ).read_text()
    )
    for fig in inputs:
        if hashlib.sha256(fig.read_bytes()).hexdigest() != hashes[fig.name]:
            raise ValueError(f"Unexpected hardware recording {fig.name}")
        force, reach = map(int, re.findall(r"F(\d+)_d(\d+)", fig.name)[0])
        t, g, y = unpack(fig)
        # A NaN separator in the authors' figure denotes a pause in acquisition.
        # No controls or force measurements are imputed between segments.
        events = []
        square = ideal = 0.0
        rows = 0
        oracle = 0.0
        partial = 0
        short = 0
        for seg, inds in enumerate(
            np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.05) + 1)
        ):
            times = t[inds] - t[inds[0]]
            gate = g[inds]
            measured = y[inds]
            if len(inds) < 2 or times[-1] < DT:
                short += len(inds)
                continue
            count = int(np.ceil(times[-1] / DT)) + 1
            grid = np.arange(count) * DT
            assert count <= 10001, (fig.name, seg, count)
            grid_gate = gate[
                np.maximum(0, np.searchsorted(times, grid, side="right") - 1)
            ]
            log = out / "input.csv"
            np.savetxt(
                log,
                np.c_[
                    grid,
                    command(par, grid_gate, force),
                    np.interp(grid, times, measured),
                ],
                delimiter=",",
                fmt="%.12g",
                header="time [s],ctrl.drive [N],normal.plate.tip [N]",
                comments="",
            )
            doc = out / (fig.stem + "-part" + str(seg + 1) + ".numibench")
            native = signed_run(cli, scene(par), log, out, doc)
            ref = simulate(par, force, grid_gate)
            diff = float(np.max(abs(native - ref)))
            assert diff < 1e-7, (fig.name, diff)
            oracle = max(oracle, diff)
            predicted = np.interp(times, grid, native)
            err = predicted - measured
            on = np.flatnonzero(np.diff(gate) == 1) + 1
            off = np.flatnonzero(np.diff(gate) == -1) + 1
            partial += int(gate[0]) + int(gate[-1])
            for a in on:
                following = off[off > a]
                if len(following) == 0:
                    continue
                b = following[0]
                stable = (times >= times[a] + 1.5) & (times < times[b] - 0.25)
                if not any(stable):
                    short += b - a
                    continue
                events.append(
                    dict(
                        plateauBiasN=float(np.mean(err[stable])),
                        rmsN=float(np.sqrt(np.mean(err[a:b] ** 2))),
                        peakErrorN=float(
                            np.max(predicted[a:b]) - np.max(measured[a:b])
                        ),
                    )
                )
            square += float(err @ err)
            baseline = force * gate - measured
            ideal += float(baseline @ baseline)
            rows += len(err)
            archive.write(doc, doc.name)
            if (force, reach) not in [(1, 55), (5, 75), (10, 95), (1, 95)]:
                doc.unlink()
        assert events
        reports.append(
            dict(
                file=fig.name,
                sourceSHA256=hashlib.sha256(fig.read_bytes()).hexdigest(),
                force=force,
                reach=reach,
                rows=rows,
                repetitions=len(events),
                segments=seg + 1,
                partialEnds=partial,
                shortWindowSamples=int(short),
                rmseN=(square / rows) ** 0.5,
                idealRmsN=(ideal / rows) ** 0.5,
                plateauBiasN=float(np.mean([q["plateauBiasN"] for q in events])),
                contactRmsN=float(np.sqrt(np.mean([q["rmsN"] ** 2 for q in events]))),
                oracleMaxN=oracle,
                events=events,
            )
        )
        (out / "tool-results.json").write_text(json.dumps(reports, indent=2))
        print(fig.name, len(events), flush=True)
    for k in ["calibration", "test"]:
        rs = [r for r in reports if (r["reach"] == 75) == (k == "calibration")]
        print(
            k,
            len(rs),
            sum(r["repetitions"] for r in rs),
            sum(r["rows"] for r in rs),
            "max plateau",
            max(abs(r["plateauBiasN"]) for r in rs),
            "max waveform RMS",
            max(r["rmseN"] for r in rs),
            "pass",
            sum(
                abs(r["plateauBiasN"]) <= 1
                and r["contactRmsN"] <= max(1, 0.2 * r["force"])
                for r in rs
            ),
            flush=True,
        )


if __name__ == "__main__":
    action, source, coefs = sys.argv[1:4]
    src = Path(source)
    p = Path(coefs)
    if action == "fit":
        v = fit(src)
        p.write_text(json.dumps(v))
        print(v)
    else:
        out = Path(sys.argv[5])
        out.mkdir(exist_ok=True, parents=True)
        pending = out / "tool-workbenches.partial.zip"
        with zipfile.ZipFile(
            pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
        ) as archive:
            evaluate(Path(sys.argv[4]), src, out, json.loads(p.read_text()), archive)
        pending.replace(out / "tool-workbenches.zip")
