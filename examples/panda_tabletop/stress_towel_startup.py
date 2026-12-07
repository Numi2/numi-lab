"""Launch the installed Panda helper repeatedly and verify its first four physics substeps."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from benchmark_towel_cold import run


def check(app, output, launches):
    report = {"status": "running", "plannedLaunches": launches, "controlsPerLaunch": 1, "runs": []}
    def save():
        pending = output.with_suffix(output.suffix + ".tmp")
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pending.replace(output)
    if output.exists():
        raise FileExistsError(output)
    expected = None
    save()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        recording = Path(tmp) / "first-control.numicloth"
        for index in range(1, launches + 1):
            row = {"launch": index}
            try:
                metrics = run(app, 1, recording)
                raw = recording.read_bytes()
                frames = json.loads(raw)["frames"]
                if len(frames) != 5 or any(f["steps"] != i or f["status"] for i,f in enumerate(frames)):
                    raise ValueError("Incomplete first control")
                digest = hashlib.sha256(raw).hexdigest()
                if expected is None:
                    expected = digest
                row.update(status="passed", recordingSHA256=digest, **metrics)
                if digest != expected:
                    raise ValueError("First-control replay changed")
            except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
                row.update(status="failed", error=str(error))
                if isinstance(error, subprocess.CalledProcessError):
                    row.update(returnCode=error.returncode, stderr=(error.stderr or "")[-4000:])
            finally:
                recording.unlink(missing_ok=True)
            report["runs"].append(row)
            save()
    failed = [r["launch"] for r in report["runs"] if r["status"] != "passed"]
    report.update(status="failed" if failed else "passed", failedLaunches=failed)
    save()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("new_report", type=Path)
    parser.add_argument("--launches", type=int, default=240)
    args = parser.parse_args()
    if args.launches < 1:
        parser.error("Choose a positive launch count")
    result = check(args.app, args.new_report, args.launches)
    print(f"{args.launches-len(result['failedLaunches'])}/{args.launches} launches completed with identical first controls.")
    raise SystemExit(0 if result["status"] == "passed" else 1)
