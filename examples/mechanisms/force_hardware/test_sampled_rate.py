"""Tests for timing-resolution qualification of a measured loading event."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from aurova_closure import chart_agreement, check_sampled_rate, digit_ceiling, rise
from drive_stop import DriveStop


class SampledRateTests(unittest.TestCase):
    def result(self, step, rate):
        t = np.arange(0, 1.6, step)
        y = np.clip(t - 0.30343, 0, 1) * 10
        reference = rise(t, y, sample_intervals=True)
        return check_sampled_rate(reference, {"meanLoadingRateNPerS": rate}, 1)

    def test_resolved_match(self):
        self.assertEqual(self.result(0.001, 10)["status"], "pass")

    def test_interpolated_match_with_sparse_samples(self):
        r = self.result(0.02, 10)
        self.assertEqual(r["status"], "unresolved")
        self.assertEqual(r["bestErrorPct"], 0.0)
        self.assertGreater(r["worstErrorPct"], 1.0)

    def test_resolved_mismatch(self):
        self.assertEqual(self.result(0.02, 15)["status"], "fail")

    def test_missing_rise(self):
        t = np.arange(20.0)
        self.assertEqual(
            check_sampled_rate(rise(t, t * 0), None, 1)["status"], "unresolved"
        )

    def test_repeated_chart_agreement(self):
        rates = {"first": 30.0, "second": 32.0}
        best_possible = 2 / (1 / 30.0 + 1 / 32.0)
        r = chart_agreement(rates, {"meanLoadingRateNPerS": best_possible})
        self.assertAlmostEqual(r["worstErrorPct"], r["minPossibleWorstErrorPct"])
        self.assertGreater(r["worstErrorPct"], 1.0)
        self.assertIsNone(chart_agreement(rates, None)["worstErrorPct"])
        self.assertEqual(
            chart_agreement({"a": 30.0, "b": 30.0}, {"meanLoadingRateNPerS": 30.0})[
                "worstErrorPct"
            ],
            0.0,
        )

    def test_digit_measurements_hold_until_the_next_frame(self):
        grid = np.arange(50) * 0.01
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "digit.csv"
            p.write_text(
                "time_s,digit_estimated_normal_N,normal_force_N\n0,0,100\n.316,8,200\n.50,9,600\n"
            )
            force = digit_ceiling(p, grid)
            np.testing.assert_array_equal(force[:32], 0)
            self.assertTrue(np.all(force[32:] > 7.99))
            np.testing.assert_array_equal(force[:40], digit_ceiling(p, grid[:40]))
            with self.assertRaises(ValueError):
                digit_ceiling(p, np.arange(52) * 0.01)

    def test_stop_retains_load_until_release_and_resets(self):
        config = {
            "ceilingScale": 1.0,
            "slewScale": 1.0,
            "speedExponent": 0.0,
            "stopDelayS": 0.05,
        }
        track = np.zeros(60)
        track[30:] = 0.04
        state = DriveStop(track, config)
        for i in range(30):
            state.update(i, False)
        for i in range(30, 36):
            self.assertEqual(state.update(i, True), (1.0, 1.0))
        self.assertEqual(state.update(36, True), (0.0, 1.0))
        self.assertEqual(state.update(37, False), (1.0, 1.0))
        self.assertEqual(state.update(38, True), (1.0, 1.0))

    def test_invalid_limit(self):
        for limit in [0.0, -1.0, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                check_sampled_rate(None, None, limit)


if __name__ == "__main__":
    unittest.main()
