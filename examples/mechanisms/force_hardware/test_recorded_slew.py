import tempfile
import unittest
from pathlib import Path

import numpy as np
from aurova_closure import FIXTURE, recorded_effort
from jaw_fixture import oracle
from recorded_slew import fixture_response, optical_crossings


class RecordedSlewTests(unittest.TestCase):
    def test_scalar_reaction_matches_contact_through_release_and_recontact(self):
        t = np.arange(300) * 0.01
        hold = np.clip((t - 0.4) * 40, 0, 8)
        effort = hold * ((t < 1.25) | (t > 1.8))
        actual = fixture_response(FIXTURE)(effort)
        np.testing.assert_allclose(actual, oracle(FIXTURE, effort), atol=1e-8, rtol=0)

    def test_uncertain_slew_returns_original_and_slow_optical_loading_limits_grip(self):
        t = np.arange(301) * 0.01
        motor = np.clip((t - 0.45) * 40, 0, 8)
        sensor = np.clip((t - 0.45) * 20, 0, 8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "recorded.csv"
            np.savetxt(
                path,
                np.c_[t, sensor],
                delimiter=",",
                header="time_s,digit_estimated_normal_N",
                comments="",
            )
            kept, status = recorded_effort(t, motor, path, 5.0)
            self.assertIs(kept, motor)
            self.assertEqual(
                status["recordedTactileSlew"]["status"],
                "within motor or calibration bounds",
            )
            limited, status = recorded_effort(t, motor, path, 0.5)
            self.assertEqual(status["recordedTactileSlew"]["status"], "limited")
            self.assertTrue(np.all(limited <= motor))
            self.assertEqual(max(limited), max(motor))
            self.assertLess(limited[55], motor[55])
            with self.assertRaises(ValueError):
                recorded_effort(t, motor, path, None)
            with self.assertRaises(ValueError):
                recorded_effort(t, motor, None, 1.0)

    def test_missing_loading_samples_are_unresolved(self):
        t = np.arange(200) * 0.01
        sensor = np.clip((t - 0.45) * 20, 0, 8)
        sensor[(t > 0.54) & (t < 0.67)] = np.nan
        self.assertIsNone(optical_crossings(t, sensor))


if __name__ == "__main__":
    unittest.main()
