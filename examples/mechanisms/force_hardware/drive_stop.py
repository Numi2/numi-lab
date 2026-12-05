"""Optional 2F-140 stop detection from exterior jaw motion on the 100 Hz grid."""

import hashlib
import json

import numpy as np


def load_profiles(path, manifest, records):
    data = json.loads(path.read_text())
    if (
        data["format"] != "numi.2f140.drive-stop.v1"
        or data["baseManifestSHA256"]
        != hashlib.sha256(manifest.read_bytes()).hexdigest()
        or set(data["objectHeldOut"]) != set(records)
    ):
        raise ValueError(
            "Drive-stop profiles must match the base calibration and cover every object"
        )
    groups = [(data["allObjects"], set(records))]
    groups.extend(
        (entry, set(records) - {key}) for key, entry in data["objectHeldOut"].items()
    )
    for entry, expected in groups:
        values = [
            entry[k]
            for k in ("stopDelayS", "ceilingScale", "slewScale", "speedExponent")
        ]
        if (
            not np.isfinite(values).all()
            or min(values[:3]) <= 0
            or set(entry["trainingIds"]) != expected
            or len(entry["trainingIds"]) != len(expected)
        ):
            raise ValueError("Invalid drive-stop calibration or object split")
    return data


class DriveStop:
    def __init__(self, closure, config):
        self.closure = closure
        self.config = config
        self.last = 0
        self.anchor = float(closure[0])
        self.approach = 0.1
        self.loaded = False
        self.stopped = False
        self.deadband = None

    def update(self, i, loaded):
        x = self.closure
        # The calibration comes exclusively from the completed 250 ms open reference.
        if i == 25:
            baseline = np.median(x[:26])
            self.deadband = max(0.0015, 3 * float(np.median(np.abs(x[:26] - baseline))))
        if not loaded:
            velocity = (x[i] - x[i - 8]) / 0.08 if i >= 8 else 0.0
            self.approach = max(self.approach, velocity)
        if (
            not loaded
            or not self.loaded
            or self.deadband is None
            or x[i] > self.anchor + self.deadband
        ):
            self.last = i
            self.anchor = x[i]
        if loaded:
            self.stopped |= 0.01 * (i - self.last) > self.config["stopDelayS"]
        else:
            self.stopped = False
            if self.loaded:
                self.approach = 0.1
        self.loaded = loaded
        rate = (
            self.config["slewScale"]
            * min(1.8, max(0.55, self.approach / 0.65)) ** self.config["speedExponent"]
        )
        return (0.0 if self.stopped else rate), self.config["ceilingScale"]
