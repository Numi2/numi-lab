"""Exercise two-parameter grip calibration on separately generated input trajectories."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from aurova_closure import FIXTURE, infer_effort
from encoder_grasp import encoder_motion, sample_signature
from jaw_fixture import oracle
from replay_aperture import read_samples

from calibrate_grip_effort import calibrate, scaled_profile

BASE = {
    "stallSpeedFraction": 0.4,
    "releaseHousingWidths": 0.01,
    "effortNPerHousingWidth": 90.0,
    "effortLimitN": 10.0,
    "motorLoadingRateNPerS": 29.0,
    "travelStiffnessNPerHousingWidth": 15.0,
}


def fixture_capture(path, speed, travel):
    time = np.arange(3001) * 0.001
    width = 100 - 25 * np.clip((time - 0.35) * speed, 0.0, travel)
    grid, closure = encoder_motion(time, width, 25.0)
    truth = oracle(FIXTURE, infer_effort(closure, scaled_profile(BASE, 0.77, 1.14)))
    force = np.interp(time, grid, truth)
    np.savetxt(
        path,
        np.column_stack((time, width, force)),
        comments="",
        delimiter=",",
        header="time_s,aperture_mm,normal_force_N",
        fmt="%.12g",
    )


class GripEffortCalibrationTests(unittest.TestCase):
    def test_recover_and_transfer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "base.json"
            base.write_text(json.dumps({"profile": BASE}))
            train = root / "slow.csv"
            hold = root / "fast.csv"
            fixture_capture(train, 0.35, 0.31)
            fixture_capture(hold, 0.55, 0.09)
            model = calibrate(base, [train], 25.0)
            cal = model["effortCalibration"]
            np.testing.assert_allclose(
                [cal["ceilingRatioToBase"], cal["slewRatioToBase"]],
                [0.77, 1.14],
                rtol=1e-5,
            )
            t, width, f = read_samples(hold)
            grid, closure = encoder_motion(t, width, 25.0)
            np.testing.assert_allclose(
                oracle(FIXTURE, infer_effort(closure, model["profile"])),
                np.interp(grid, t, f),
                atol=1e-5,
            )
            self.assertNotIn(
                sample_signature(t, width, f), cal["calibrationSampleSHA256s"]
            )
            with self.assertRaisesRegex(ValueError, "more than once"):
                calibrate(base, [train, train], 25.0)
            with self.assertRaisesRegex(ValueError, "positive"):
                calibrate(base, [train], 0.0)

    def test_signature_is_independent_of_file_format(self):
        t = np.arange(100) * 0.01
        w = 95 - t
        f = t * 3
        self.assertEqual(
            sample_signature(t, w, f), sample_signature((19 + t) - 19, w, f)
        )
        self.assertNotEqual(sample_signature(t, w, f), sample_signature(t, w, f + 1))


if __name__ == "__main__":
    unittest.main()
