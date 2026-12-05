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

    def test_paired_estimates_distinguish_amplitude_and_duration(self):
        t = np.arange(301) * 0.01
        motor = np.clip((t - 0.45) * 40, 0, 8)
        motor[t >= 2] = 0
        with tempfile.TemporaryDirectory() as folder:

            def write(name, signal):
                path = Path(folder) / name
                np.savetxt(
                    path,
                    np.c_[t, signal],
                    delimiter=",",
                    header="time_s,digit_estimated_normal_N",
                    comments="",
                )
                return path

            def ramp(rate, peak):
                signal = np.clip((t - 0.45) * rate, 0, peak)
                signal[t >= 2] = 0
                return signal

            clocked = write("clocked.csv", ramp(45, 8.2))
            portable = write("portable.csv", ramp(55, 10))
            options = dict(reconcile=True, portable=portable, cadence=0.08)
            scaled, info = recorded_effort(t, motor, clocked, 0.5, **options)
            self.assertEqual(
                info["recordedTactileAgreement"]["status"], "rescaled peak"
            )
            self.assertGreater(max(scaled), max(motor))
            np.testing.assert_array_equal(scaled[t >= 2], motor[t >= 2])

            clocked = write("clocked.csv", ramp(59, 8.1))
            portable = write("portable.csv", ramp(62, 8))
            changed, info = recorded_effort(t, motor, clocked, 0.5, **options)
            self.assertEqual(
                info["recordedTactileAgreement"]["status"], "retimed loading"
            )
            self.assertEqual(max(changed), max(motor))
            self.assertGreater(changed[55], motor[55])
            np.testing.assert_array_equal(changed[t >= 2], motor[t >= 2])

            # Static tare offsets differ between reconstructions. Both report a
            # larger actual force but a loading slope near the nominal slope.
            write("clocked.csv", 1 + ramp(42, 12))
            write("portable.csv", 2 + ramp(43, 12.25))
            joint, info = recorded_effort(t, motor, clocked, 0.5, **options)
            paired = info["recordedTactileAgreement"]
            self.assertEqual(paired["status"], "rescaled and retimed loading")
            np.testing.assert_allclose(paired["taredPeaksN"], [12, 12.25])
            self.assertGreater(max(joint), max(motor))
            np.testing.assert_array_equal(joint[t >= 2], motor[t >= 2])

            gap = ramp(59, 8.1)
            gap[49:58] = np.nan
            write("clocked.csv", gap)
            kept, info = recorded_effort(t, motor, clocked, 0.5, **options)
            self.assertIs(kept, motor)
            with self.assertRaisesRegex(ValueError, "distinct"):
                write("portable.csv", gap)
                recorded_effort(t, motor, clocked, 0.5, **options)

    def test_retiming_a_slower_rise_preserves_release(self):
        from aurova_closure import rise
        from recorded_slew import retime_loading

        time = np.arange(301) * 0.01
        effort = np.clip((time - 0.45) * 40, 0, 8)
        effort[time >= 2] = 0
        reaction = fixture_response(FIXTURE)
        event = rise(time, reaction(effort))
        slower = retime_loading(time, effort, event, 31, reaction, rise)
        self.assertLess(
            abs(rise(time, reaction(slower))["meanLoadingRateNPerS"] - 31), 1
        )
        self.assertEqual(max(slower), max(effort))
        np.testing.assert_array_equal(slower[time >= 2], effort[time >= 2])

    def test_linkage_requires_both_optical_durations_to_support_the_full_shift(self):
        from jaw_linkage import contact_gain, supported_gain

        config = {"intercept": 0.02, "slope": 0.4}
        event = {"t10": 0.4, "riseS": 0.2}
        time = np.arange(50) * 0.01
        width = np.linspace(50, 15, len(time))
        eyes = [{"riseS": 0.17}, {"riseS": 0.18}]
        gain = supported_gain(time, event, width, config, eyes)
        self.assertAlmostEqual(gain, contact_gain(width[40], config))
        self.assertGreater(gain, 1)
        self.assertIsNone(
            supported_gain(time, event, width, config, [eyes[0], {"riseS": 0.1999}])
        )
        self.assertIsNone(supported_gain(time, event, 250, config, eyes))

    def test_linkage_profile_cannot_train_on_held_object(self):
        from jaw_linkage import load_response
        import hashlib
        import json

        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "base"
            manifest.write_text("fixture")
            profile = {"intercept": 0.01, "slope": 0.4, "training": ["a"]}
            config = {
                "format": "numi.2f140.linkage-response.v1",
                "baseManifestSHA256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "contactApertureMm": {"a": 30},
                "allObjects": profile,
                "objectHeldOut": {"a": profile},
            }
            path = Path(folder) / "linkage.json"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "split"):
                load_response(path, manifest, {"a"})


if __name__ == "__main__":
    unittest.main()
