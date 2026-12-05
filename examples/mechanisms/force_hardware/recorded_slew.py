"""Limit recorded grip effort using the rise of an independent optical force estimate."""

import hashlib
from xml.etree import ElementTree

import numpy as np


def optical_crossings(time, force):
    finite = np.isfinite(force)
    if finite.sum() < 10 or np.count_nonzero(finite & (time <= 0.25)) < 10:
        return None
    t = time[finite]
    observed = force[finite]
    pad = np.pad(observed, 1, mode="edge")
    filtered = np.median(np.lib.stride_tricks.sliding_window_view(pad, 3), axis=1)
    filtered -= np.median(filtered[t <= 0.25])
    peak_index = np.argmax(filtered)
    peak = filtered[peak_index]
    if peak <= 0:
        return None
    crossings = []
    for level in (0.1, 0.7, 0.8, 0.9):
        threshold = level * peak
        ix = np.flatnonzero(
            (filtered[:peak_index] < threshold)
            & (filtered[1 : peak_index + 1] >= threshold)
        )
        if not len(ix):
            return None
        j = ix[0]
        delta = t[j + 1] - t[j]
        crossings.append(
            t[j] + delta * (threshold - filtered[j]) / (filtered[j + 1] - filtered[j])
        )
    # Missing sensory support through the loading limb invalidates its estimate.
    left = max(0, np.searchsorted(t, crossings[0]) - 1)
    right = min(len(t) - 1, np.searchsorted(t, crossings[-1]))
    if right <= left or np.max(np.diff(t[left : right + 1])) > 0.055:
        return None
    durations = np.array(crossings[1:]) - crossings[0]
    if np.any(durations <= 0):
        return None
    return float(peak), float(np.median(np.array([0.6, 0.7, 0.8]) / durations))


def limited_effort(effort, increment):
    out = np.empty_like(effort)
    previous = 0.0
    for i, desired in enumerate(effort):
        previous = min(desired, previous + increment)
        out[i] = previous
    return out


def fixture_response(fixture):
    """Scalar normal reaction for the fixed one-axis squeeze fixture."""
    xml = ElementTree.fromstring(fixture)
    step = float(xml.find("option").get("timestep"))
    pad = xml.find(".//geom[@name='pad']")
    joint = xml.find(".//joint[@name='slide']")
    mass = float(pad.get("mass"))
    damping = float(joint.get("damping"))
    contact = xml.find("default/geom")
    time_constant, damping_ratio = map(float, contact.get("solref").split())
    impedance, upper = map(float, contact.get("solimp").split()[:2])
    if impedance != upper or step != 0.01:
        raise ValueError(
            "Recorded tactile slew requires the constant-impedance 100 Hz jaw fixture"
        )
    stiffness = 1 / (impedance * time_constant**2 * damping_ratio**2)
    velocity_gain = 2 / (impedance * time_constant)

    def reaction(effort):
        position = velocity = 0.0
        force = np.empty_like(effort)
        for i, command in enumerate(effort):
            free = command - damping * velocity
            correction = mass * (velocity_gain * velocity + stiffness * position)
            force[i] = (
                max(0.0, impedance * (free + correction)) if position > 0.0 else 0.0
            )
            velocity += step * (free - force[i]) / (mass + step * damping)
            position += step * velocity
        return force

    return reaction


def condition_recording(time, effort, sensor, uncertainty_n, integrate, measure):
    if not np.isfinite(uncertainty_n) or uncertainty_n <= 0:
        raise ValueError(
            "Supply a positive independent force calibration RMS in newtons"
        )
    table = np.atleast_1d(np.genfromtxt(sensor, delimiter=",", names=True))
    if set(table.dtype.names or ()) != {"time_s", "digit_estimated_normal_N"}:
        raise ValueError(
            "Expected only time_s and digit_estimated_normal_N in the independent tactile recording"
        )
    t, f = table["time_s"], table["digit_estimated_normal_N"]
    dt = np.diff(time)
    if (
        len(t) < 2
        or not np.isfinite(t).all()
        or np.isinf(f).any()
        or np.any(np.diff(t) <= 0)
        or t[0] > time[0] + 1.0e-8
        or t[-1] < time[-1] - 1.0e-8
        or not len(dt)
        or not np.allclose(dt, 0.01)
    ):
        raise ValueError(
            "The independent tactile clock must increase and cover the entire 100 Hz grasp"
        )
    details = {
        "inputSHA256": hashlib.sha256(sensor.read_bytes()).hexdigest(),
        "calibrationRMSN": uncertainty_n,
    }
    nominal = integrate(effort)
    rise = measure(time, nominal)
    within = (t >= time[0] - 1e-8) & (t <= time[-1] + 1e-8)
    tactile = optical_crossings(t[within] - time[0], f[within])
    if not rise or tactile is None:
        return effort, {**details, "status": "missing loading interval"}
    peak = float(np.max(nominal))
    optical_peak, normalized_rate = tactile
    target = peak * normalized_rate
    details.update(
        opticalPeakN=optical_peak,
        targetNPerS=target,
        nominalNPerS=rise["meanLoadingRateNPerS"],
    )
    if abs(peak - optical_peak) > 2 * uncertainty_n:
        return effort, {**details, "status": "inconsistent peak estimates"}
    if (rise["meanLoadingRateNPerS"] - target) * rise["riseS"] <= uncertainty_n:
        return effort, {**details, "status": "within motor or calibration bounds"}
    # Compensate once for contact settling in the fixed single-axis fixture.
    # Both passes are linear in the number of samples and launch no solver.
    candidate = limited_effort(effort, target * 0.01)
    achieved = measure(time, integrate(candidate))
    if not achieved or achieved["meanLoadingRateNPerS"] <= 0:
        return effort, {**details, "status": "incompatible effort envelope"}
    slew = target**2 / achieved["meanLoadingRateNPerS"]
    result = limited_effort(effort, slew * 0.01)
    fitted = integrate(result)
    event = measure(time, fitted)
    if (
        not event
        or abs(max(fitted) - peak) > uncertainty_n
        or abs(event["meanLoadingRateNPerS"] - target) * rise["riseS"] > uncertainty_n
    ):
        return effort, {**details, "status": "incompatible effort envelope"}
    return result, {**details, "status": "limited", "effortSlewNPerS": slew}
