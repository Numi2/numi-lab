import json
import plistlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from verify_towel_idle import verify


class IdleFoldCheck(unittest.TestCase):
    def test_each_run_must_meet_both_timing_and_recording_requirements(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            app = root / "Numi Lab.app"
            contents = app / "Contents"
            for item in ("Helpers/numi-panda-cloth", "Resources/NeuralCloth/NumiNeuralCloth.metallib"):
                path = contents / item
                path.parent.mkdir(parents=True)
                path.write_bytes(b"test")
            (contents / "Info.plist").write_bytes(plistlib.dumps({"CFBundleVersion": "test"}))
            expected = json.dumps({"frames": [0] * 1401}).encode()
            reference = root / "reference.numicloth"
            reference.write_bytes(expected)
            trials = iter([(19, expected), (20, expected), (10, expected.replace(b"0", b"1", 1))])

            def run_once(_app, ticks, output):
                self.assertEqual(ticks, 350)
                elapsed, recording = next(trials)
                output.write_bytes(recording)
                return {"coldRecordedTickMs": elapsed, "precompiledWorldPipelines": 111 if recording == expected else 0}

            with patch("verify_towel_idle.run", side_effect=run_once):
                result = verify(app, root / "results.json", 3, 0, 20, reference, require_world_archive=True)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["missedRounds"], [2])
            self.assertEqual(result["recordingMismatchRounds"], [3])
            self.assertEqual(result["missingWorldArchiveRounds"], [3])
            self.assertEqual([r["frames"] for r in result["runs"]], [1401] * 3)
            self.assertEqual(reference.read_bytes(), expected)
