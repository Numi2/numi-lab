"""Catch onset subtraction, unresolved-pulse and acquisition-phase regressions."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/mechanisms"))
from hardware_force import peak_and_rate
from impact_contact import sampled_force


class TestPlateMetric(unittest.TestCase):
    def test_onset_is_first_sample_strictly_above_threshold(self):
        self.assertEqual(peak_and_rate(np.array([0, 10, 30, 50, 90, 0])), (90, 150000))
        self.assertEqual(
            peak_and_rate(np.array([0, 10, 30, 50, 90, 0]), nominal=True), (90, 200000)
        )

    def test_sampling_phase(self):
        force = np.array([0, 0, 20, 40, 60, 100, 0, 0])
        values = sampled_force(force, 0.0001)
        np.testing.assert_allclose(
            values, [[60, 200000, 250000], [100, 300000, 450000]]
        )

    def test_unresolved(self):
        for force in ([0, 5], [0, 15, 0]):
            with self.assertRaises(ValueError):
                peak_and_rate(np.array(force))
        with self.assertRaises(ValueError):
            sampled_force(np.array([0, 12, 24, 0]), 0.00013)


if __name__ == "__main__":
    unittest.main()
