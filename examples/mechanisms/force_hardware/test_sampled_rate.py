"""Tests for timing-resolution qualification of a measured loading event."""

import unittest

import numpy as np
from aurova_closure import check_sampled_rate, rise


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

    def test_invalid_limit(self):
        for limit in [0.0, -1.0, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                check_sampled_rate(None, None, limit)


if __name__ == "__main__":
    unittest.main()
