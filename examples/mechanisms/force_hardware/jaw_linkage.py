"""Aperture-dependent loading response of the parallel 2F-140 pads."""

import hashlib
import json

import numpy as np


def contact_gain(aperture_mm, profile):
    # The mirrored outer-finger links give width = c + a*cos(q) + b*sin(q).
    # Squaring its derivative eliminates q. Factory URDF dimensions are in mm.
    if not np.isfinite(aperture_mm) or not 0 <= aperture_mm <= 140:
        return None

    def jacobian_squared(width):
        return 133.71**2 + 148.732**2 - (width - 6.865) ** 2

    arm_ratio = np.sqrt(jacobian_squared(aperture_mm) / jacobian_squared(70.0))
    return float(np.exp(profile["intercept"]) * arm_ratio ** profile["slope"])


def load_response(path, manifest, records=None):
    data = json.loads(path.read_text())
    if data.get("format") != "numi.2f140.linkage-response.v1":
        raise ValueError("Expected a calibrated 2F-140 linkage response")
    if records is not None:
        keys = set(records)
        if (
            data["baseManifestSHA256"]
            != hashlib.sha256(manifest.read_bytes()).hexdigest()
            or set(data["objectHeldOut"]) != keys
            or set(data["contactApertureMm"]) != keys
        ):
            raise ValueError("Linkage response must match every benchmark recording")
    groups = [(None, data["allObjects"])]
    if records is not None:
        groups.extend(data["objectHeldOut"].items())
    for key, group in groups:
        training = group["training"]
        if (
            not training
            or len(set(training)) != len(training)
            or key in training
            or (records is not None and not set(training) <= keys)
            or not np.isfinite([group["intercept"], group["slope"]]).all()
            or abs(group["slope"]) > 1
            or abs(group["intercept"]) > 1
        ):
            raise ValueError("Invalid linkage calibration or held-out split")
    return data


def supported_gain(time, event, width, profile, optical_events):
    # Both recorded duration estimates must support the *entire* requested
    # shift. A rate correction for unchanged peak force alters duration by 1/g.
    if np.ndim(width):
        width = np.interp(event["t10"], time, width)
    gain = contact_gain(float(width), profile)
    if gain is None or gain == 1:
        return None
    duration = event["riseS"]
    desired = duration / gain
    if all(
        (desired - estimate["riseS"]) * (duration - desired) >= 0
        for estimate in optical_events
    ):
        return gain
    return None
