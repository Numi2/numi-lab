"""Exercise the public DIGIT capture and calibration boundary."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from digit_force import estimate, features
from PIL import Image


class DigitForceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        Image.new("RGB", (240, 320), color=(255, 0, 0)).save(self.root / "a.png")
        self.csv = self.root / "capture.csv"
        self.weights = np.zeros(384)
        self.weights[0] = 2

    def test_capture_uses_image_and_preserves_timing(self):
        self.csv.write_text(
            "time_s,image,normal_force_N\n0.04,a.png,999\n0.2,a.png,0\n"
        )
        self.assertEqual(
            estimate((self.weights, 1.0, None), self.csv), [(0.04, 3.0), (0.2, 3.0)]
        )

    def test_rejects_invalid_timestamps(self):
        for second in ("0.02", "0.01", "nan", "inf"):
            self.csv.write_text(f"time_s,image\n0.02,a.png\n{second},a.png\n")
            with self.assertRaises(ValueError):
                estimate((self.weights, 0.0, None), self.csv)

    def test_rejects_uncalibrated_orientation(self):
        with self.assertRaises(ValueError):
            features(Image.new("RGB", (320, 240)))


if __name__ == "__main__":
    unittest.main()
