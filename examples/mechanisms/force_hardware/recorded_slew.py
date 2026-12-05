"""Limit recorded grip effort using the rise of an independent optical force estimate."""

import hashlib
from xml.etree import ElementTree

import numpy as np
from jaw_linkage import supported_gain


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


def read_optical(sensor, time):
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
    within = (t >= time[0] - 1e-8) & (t <= time[-1] + 1e-8)
    return t[within] - time[0], f[within]


def condition_recording(time, effort, sensor, uncertainty_n, integrate, measure):
    if not np.isfinite(uncertainty_n) or uncertainty_n <= 0:
        raise ValueError(
            "Supply a positive independent force calibration RMS in newtons"
        )
    t, f = read_optical(sensor, time)
    details = {
        "inputSHA256": hashlib.sha256(sensor.read_bytes()).hexdigest(),
        "calibrationRMSN": uncertainty_n,
    }
    nominal = integrate(effort)
    rise = measure(time, nominal)
    tactile = optical_crossings(t, f)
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


def recorded_rate(time, force, measure):
    # Crossing samples must be present throughout the recorded loading interval.
    valid = (time >= 0.25) & np.isfinite(force)
    if np.count_nonzero(valid) < 10:
        return None
    event = measure(time, np.where(valid, force, np.nan))
    if not event:
        return None
    observed = time[valid]
    first = max(0, np.searchsorted(observed, event["t10"]) - 1)
    last = min(len(observed) - 1, np.searchsorted(observed, event["t90"]))
    if last <= first or np.max(np.diff(observed[first : last + 1])) > 0.055:
        return None
    peak = float(max(force[valid]))
    open_samples = force[np.isfinite(force) & (time <= 0.25)]
    tared_peak = (
        peak - float(np.median(open_samples)) if len(open_samples) >= 10 else None
    )
    return event["meanLoadingRateNPerS"], peak, event, tared_peak


def retime_loading(time, effort, event, target, integrate, measure):
    idx = np.arange(len(time))
    open_samples = np.flatnonzero((time < event["t10"]) & (effort < 1e-6))
    start = open_samples[-1] if len(open_samples) else 0
    peak = np.argmax(effort)
    near_peak = np.flatnonzero((idx > start) & (effort >= 0.96 * effort[peak]))
    if not len(near_peak):
        return effort
    last = near_peak[0]

    def warp(ratio):
        arrival = start + (last - start) / ratio
        end = min(len(time) - 1, max(last, int(np.ceil(arrival))) + 30)
        if not start < arrival < end:
            return effort
        original = np.interp(idx, [start, arrival, end], [start, last, end])
        use = (idx > start) & (idx < end)
        result = effort.copy()
        result[use] = np.interp(original[use], idx, effort)
        if start < peak < end:
            closest = np.argmin(np.where(use, np.abs(original - peak), np.inf))
            result[closest] = effort[peak]
        return result

    prior = event["meanLoadingRateNPerS"]
    best = effort
    error = abs(prior - target)
    ratio = target / prior
    for _ in range(2):
        trial = warp(ratio)
        measured = measure(time, integrate(trial))
        if not measured or measured["meanLoadingRateNPerS"] <= 0:
            break
        rate = measured["meanLoadingRateNPerS"]
        if abs(rate - target) < error:
            best, error = trial, abs(rate - target)
        ratio *= target / rate
    return best


def reconcile_recordings(
    time,
    effort,
    clocked,
    portable,
    rms,
    cadence,
    prior_status,
    integrate,
    measure,
    linkage=None,
):
    if not np.isfinite(cadence) or cadence <= 0:
        raise ValueError("The original jaw acquisition interval must be positive")
    data = [read_optical(path, time) for path in (clocked, portable)]
    if np.array_equal(data[0][0], data[1][0]) and np.array_equal(
        data[0][1], data[1][1], equal_nan=True
    ):
        raise ValueError("Two distinct optical force estimates are required")
    details = {
        "portableSHA256": hashlib.sha256(portable.read_bytes()).hexdigest(),
        "jawSampleIntervalS": cadence,
        "status": "retained",
    }
    if prior_status in ("limited", "missing loading interval"):
        return effort, details
    observed = [recorded_rate(t, f, measure) for t, f in data]
    trace = integrate(effort)
    event = measure(time, trace)
    if not event or any(item is None for item in observed):
        return effort, {**details, "status": "missing loading interval"}
    first, second = [item[0] for item in observed]
    low, high = sorted((first, second))
    rate = event["meanLoadingRateNPerS"]
    details.update(
        clockedRateNPerS=first, portableRateNPerS=second, priorRateNPerS=rate
    )

    if rate <= 0:
        return effort, details
    peak = float(max(trace))
    # Two uniformly sampled crossings contribute dt^2/6 duration variance.
    variance = (rate * cadence) ** 2 / 6
    weight = variance / (variance + rms**2)

    def resolve_remaining():
        # Torque limiting can miss both the amplitude and the time scale.
        # Require agreement of both open-jaw tares before moving the peak.
        tared = [item[3] for item in observed]
        if all(value is not None and value > 0 for value in tared):
            common_bias = min(tared) > peak + 2 * rms or max(tared) < peak - 2 * rms
            if (
                common_bias
                and abs(tared[0] - tared[1]) <= 2 * rms
                and not low <= rate <= high
            ):
                target = rate + weight * (np.clip(rate, low, high) - rate)
                scale = float(np.mean(tared)) / peak
                scaled = effort * scale
                scaled_event = measure(time, integrate(scaled))
                if scaled_event:
                    trial = retime_loading(
                        time, scaled, scaled_event, target, integrate, measure
                    )
                    achieved = measure(time, integrate(trial))
                    if achieved and abs(
                        achieved["meanLoadingRateNPerS"] - target
                    ) < abs(rate - target):
                        return trial, {
                            **details,
                            "status": "rescaled and retimed loading",
                            "taredPeaksN": tared,
                            "peakScale": scale,
                            "opticalWeight": weight,
                            "targetRateNPerS": target,
                        }
        if linkage is None:
            return effort, details
        profile, width = linkage
        gain = supported_gain(
            time, event, width, profile, [item[2] for item in observed]
        )
        if gain is None:
            return effort, details
        result = retime_loading(time, effort, event, rate * gain, integrate, measure)
        if result is effort:
            return effort, details
        return result, {
            **details,
            "status": "aperture-adjusted loading",
            "linkageGain": gain,
            "targetRateNPerS": rate * gain,
        }

    if low <= rate <= high:
        return resolve_remaining()
    optical_peak = observed[1][1]
    scale = optical_peak / peak
    if (
        prior_status != "inconsistent peak estimates"
        and abs(optical_peak - peak) > rms
        and low <= rate * scale <= high
    ):
        return effort * scale, {
            **details,
            "status": "rescaled peak",
            "peakScale": scale,
        }
    nearest = float(np.clip(rate, low, high))
    if abs(rate - nearest) * event["riseS"] <= rms:
        return resolve_remaining()
    optical_rate = (
        (first + second) / 2 if (high - low) * event["riseS"] <= rms else nearest
    )
    target = rate + weight * (optical_rate - rate)
    result = retime_loading(time, effort, event, target, integrate, measure)
    return result, {
        **details,
        "status": "retimed loading" if result is not effort else "retained",
        "opticalWeight": weight,
        "targetRateNPerS": target,
    }
