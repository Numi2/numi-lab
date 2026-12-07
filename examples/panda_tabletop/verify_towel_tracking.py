"""Verify the installed helper reports altered joints and pad poses at the correct frame."""
import json
import math
import subprocess
import tempfile
from pathlib import Path


def verify_tracking(app, recording):
    contents = Path(app).resolve() / "Contents"
    saved = json.loads(Path(recording).read_bytes())
    frames = saved["frames"][:1 + 2 * saved["controlSubsteps"]]
    cases = (
        ("Joint 3", 4, "q", 2, None, .04, "peakArmJointErrorRad"),
        ("Right finger travel", 0, "q", 8, None, .003, "peakFingerTravelErrorM"),
        ("Left pad", 5, "pads", 0, 1, .003, "peakPadCenterErrorM"),
        ("Right pad", 2, "padStart", 1, 0, .003, "peakPadCenterErrorM"),
        ("Left pad", 1, "pads", 0, 3, .001, "peakPadRadiusErrorM"),
    )
    summary = []
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        source, output = folder / "edited.numicloth", folder / "replayed.numicloth"
        for channel, frame, field, index, axis, error, metric in cases:
            array = frames[frame][field] if axis is None else frames[frame][field][index]
            component = index if axis is None else axis
            original = array[component]
            array[component] = original + error
            source.write_text(json.dumps(dict(saved, frames=frames), separators=(",", ":")))
            array[component] = original
            output.write_bytes(b"existing recording")
            run = subprocess.run(
                [contents / "Helpers/numi-panda-cloth", contents / "Resources",
                 contents / "Resources/Examples/Panda Tabletop.numiproject", "--replay", source, output],
                capture_output=True, text=True)
            report = json.loads(run.stdout.splitlines()[-1])
            if (run.returncode == 0 or report["replay"] or report["trackingWithinLimits"]
                    or report["worstTrackingFrame"] != frame or report["worstTrackingChannel"] != channel
                    or not math.isclose(report[metric], error, rel_tol=1e-5)
                    or output.read_bytes() != b"existing recording"):
                raise RuntimeError(f"Replay accepted or misidentified {field} at frame {frame}: {report}")
            summary.append(dict(channel=channel, frame=frame, metric=metric, error=report[metric]))
    return summary
