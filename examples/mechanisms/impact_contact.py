"""Generate replayable 2 kg impact studies from a source-locked calibration.

Usage: python impact_contact.py WORKBOOK PROFILE CLI OUTPUT
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from mujoco import rollout

import hardware_force as hw

SURFACES = ("bare", "vinyl", "sportflex", "astroturf")
STEP = 0.0000125
HEIGHTS = (0.61, 1.39)


def scene(height, law, step=STEP):
    if not HEIGHTS[0] <= height <= HEIGHTS[1]:
        raise ValueError("Height outside the measured 2 kg drop range")
    k, damping, width, minimum, midpoint, power = law["low"]
    stiffness_exp, damping_exp = law["velocityExponents"]
    speed_ratio = np.sqrt(height / HEIGHTS[0])
    k *= speed_ratio**stiffness_exp
    damping *= speed_ratio**damping_exp
    # Solve free fall exactly until the ball is 1 mm above the fixture.
    gap = 0.001
    velocity = -np.sqrt(2 * 9.81 * (height - gap))
    return f'''<mujoco model="2 kg normal impact">
      <option timestep="{step}" integrator="Euler"/>
      <default><geom solref="{-k:.17g} {-damping:.17g}" condim="1"
        solimp="{minimum} .95 {width} {midpoint} {power}"/></default>
      <worldbody><geom name="plate" type="plane" size="1 1 .01"/>
      <body pos="0 0 {gap + 0.1:.17g}"><joint name="height" type="slide" axis="0 0 1"/>
      <geom name="ball" type="sphere" size=".1" mass="2"/></body></worldbody>
      <keyframe><key qvel="{velocity:.16g}"/></keyframe></mujoco>'''


def oracle(xml, count):
    sensor = '<sensor><contact geom1="ball" geom2="plate" data="force" reduce="netforce"/></sensor>'
    model = mj.MjModel.from_xml_string(xml.replace("</mujoco>", sensor + "</mujoco>"))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    state = np.r_[0.0, data.qpos, data.qvel]
    _, readings = rollout.rollout(model, data, state, nstep=count)
    return -readings[0, :, 2]


def sampled_force(force, step):
    stride = round(0.0002 / step)
    if stride < 1 or not np.isclose(stride * step, 0.0002, atol=1e-12, rtol=0):
        raise ValueError("Internal step must divide the 5 kHz measurement interval")
    samples = []
    for phase in range(stride):
        pulse = force[phase::stride]
        peak, published = hw.peak_and_rate(pulse)
        _, nominal = hw.peak_and_rate(pulse, nominal=True)
        samples.append((peak, published, nominal))
    return np.array(samples)


def verify(workbook, profile, cli, out):
    if hw.digest(workbook) != hw.WORKBOOK_SHA:
        raise ValueError("Unexpected source workbook")
    laws = json.loads(profile.read_text())
    if "surfaces" in laws:
        if (
            laws.get("sourceSHA256") != hw.WORKBOOK_SHA
            or laws.get("model") != "velocity-dependent-normal-impact-v1"
        ):
            raise ValueError("Unrecognized impact profile")
        laws = laws["surfaces"]
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for column, surface in enumerate(SURFACES):
        for height in HEIGHTS:
            high = height == HEIGHTS[1]
            name = surface + ("-high" if high else "-low")
            peak, rate = hw.drop_trials(workbook, high, surface=column)
            target = np.array([hw.trimmed(peak), hw.trimmed(rate), hw.trimmed(rate)])
            step = laws[surface].get("integrationStepSeconds", STEP)
            if step not in (STEP, STEP / 4):
                raise ValueError(f"Unsupported impact integration step {step}")
            xml = scene(height, laws[surface], step)
            count = round(0.018 / step)
            y = hw.native(cli, xml, name, out, steps=count)[:count]
            predicted = sampled_force(y, step)
            delta = float(np.max(abs(y - oracle(xml, count))))
            if not np.isfinite(delta) or delta >= 1e-5:
                raise ValueError(f"{name} diverges from MuJoCo by {delta} N")
            sens = {}
            for dt in (2 * step, step, step / 2):
                ref = oracle(scene(height, laws[surface], dt), round(0.018 / dt))
                sens[str(dt)] = sampled_force(ref, dt).mean(axis=0).tolist()
            mean = predicted.mean(axis=0)
            records.append(
                {
                    "case": name,
                    "integrationStepSeconds": step,
                    "reference": target.tolist(),
                    "prediction": mean.tolist(),
                    "errorPct": (100 * (mean / target - 1)).tolist(),
                    "oracleMaxN": delta,
                    "stepSensitivity": sens,
                    "phaseMin": predicted.min(axis=0).tolist(),
                    "phaseMax": predicted.max(axis=0).tolist(),
                    "trials": len(peak),
                    "peakTrialRMSE_N": float(np.mean((mean[0] - peak) ** 2) ** 0.5),
                }
            )
    hw.dump(out / "impact-results.json", records)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workbook", "profile", "cli", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    verify(a.workbook, a.profile, a.cli, a.out)
