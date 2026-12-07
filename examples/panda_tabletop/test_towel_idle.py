import json
import plistlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from verify_towel_idle import verify


from stress_towel_startup import check as stress_startup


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
            expected = json.dumps({"scene": "panda-fold", "frames": [0] * 1401}).encode()
            reference = root / "reference.numicloth"
            reference.write_bytes(expected)
            trials = iter([(19, expected), (20, expected), (10, expected.replace(b"0", b"1", 1))])

            def run_once(_app, ticks, output):
                self.assertEqual(ticks, 350)
                elapsed, recording = next(trials)
                output.write_bytes(recording)
                return {"coldRecordedTickMs": elapsed, "precompiledWorldPipelines": 111 if recording == expected else 0,
                        "clothSolverTotal": 69, "clothSolverHits": 68 if elapsed == 20 else 69,
                        "clothAdapterTotal": 5, "clothAdapterHits": 5}

            with patch("verify_towel_idle.run", side_effect=run_once):
                result = verify(app, root / "results.json", 3, 0, 20, reference, require_world_archive=True, require_cloth_archive=True)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["missedRounds"], [2])
            self.assertEqual(result["recordingMismatchRounds"], [3])
            self.assertEqual(result["missingWorldArchiveRounds"], [3])
            self.assertEqual(result["missingClothArchiveRounds"], [2])
            self.assertEqual([r["frames"] for r in result["runs"]], [1401] * 3)
            self.assertEqual(reference.read_bytes(), expected)
            crashed = subprocess.CalledProcessError(-11, ["numi-panda-cloth"], stderr="pipeline setup")
            with patch("verify_towel_idle.run", side_effect=crashed), self.assertRaises(subprocess.CalledProcessError):
                verify(app, root / "interrupted.json", 8, 0, 20, reference)
            interrupted = json.loads((root / "interrupted.json").read_text())
            self.assertEqual(interrupted["status"], "failed")
            self.assertEqual(interrupted["interruptedRound"]["round"], 1)
            self.assertEqual(interrupted["interruptedRound"]["returnCode"], -11)
            self.assertEqual(interrupted["interruptedRound"]["stderr"], "pipeline setup")
            self.assertEqual(interrupted["runs"], [])

    def test_incompatible_reference_never_starts_a_timed_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference = root / "reference.numicloth"
            default = {"scene": "panda-fold", "controlSubsteps": 4, "frames": [0] * 1401}
            for change, explanation in [
                ({"frictionLaw": "fixed-speed"}, "fixed-distance friction"),
                ({"scene": "panda-open"}, "Panda fold recording"),
                ({"controlSubsteps": 8}, "four steps"),
                ({"frames": [0] * 5}, "complete 350-control fold"),
            ]:
                with self.subTest(change=list(change)), patch("verify_towel_idle.run") as launch:
                    reference.write_text(json.dumps(dict(default, **change)))
                    with self.assertRaisesRegex(ValueError, explanation):
                        verify(root / "App", root / "result.json", 8, 0, 20, reference)
                    launch.assert_not_called()
                    self.assertFalse((root / "result.json").exists())

    def test_startup_stress_keeps_crashes_and_replay_mismatches(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            def simulated_run(_app, ticks, output):
                self.assertEqual(ticks, 1)
                outcome = next(cases)
                if outcome == "crash":
                    raise subprocess.CalledProcessError(-11, ["test"], stderr="startup")
                output.write_text(json.dumps({"frames": [{"steps": i, "status": 0} for i in range(5)], "value": outcome}))
                return {"startupThroughFirstTickMs": 10.0}
            cases = iter(["original", "crash", "changed", "original"])
            with patch("stress_towel_startup.run", side_effect=simulated_run):
                report = stress_startup(root / "App", root / "report.json", 4)
            self.assertEqual(report["failedLaunches"], [2, 3])
            self.assertEqual(report["runs"][1]["returnCode"], -11)
            self.assertEqual(report["runs"][3]["status"], "passed")
