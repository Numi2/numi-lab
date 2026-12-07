"""Measure eight fresh full Panda folds, each after 30 idle seconds."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import plistlib
import statistics
import subprocess
import tempfile
import time

from benchmark_towel_cold import run


def reference_digest(path):
    data = path.read_bytes()
    recording = json.loads(data)
    if not isinstance(recording, dict) or recording.get("scene") != "panda-fold":
        raise ValueError("Choose a Panda fold recording for the idle benchmark")
    # The benchmark always runs the default fold and clears towel-setting overrides.
    # Older fixed-distance recordings omit the friction law and sometimes the step count.
    if recording.get("frictionLaw", "fixed-distance") != "fixed-distance":
        raise ValueError("The idle benchmark uses fixed-distance friction. Choose the original fold reference.")
    frames = recording.get("frames")
    if (recording.get("controlSubsteps", 4) != 4 or not isinstance(frames, list)
            or len(frames) != 1401):
        raise ValueError("The idle benchmark needs the complete 350-control fold with four steps per control")
    return hashlib.sha256(data).hexdigest()


def verify(app, output, rounds, idle_seconds, target_ms, reference=None, require_world_archive=False,
           require_cloth_archive=False):
    if reference and output.resolve() == reference.resolve():
        raise ValueError("Use a separate path for the timing report")
    expected = reference_digest(reference) if reference else None
    report = dict(status="running", workload="Panda towel fold", controls=350, substeps=4,
                  idleSeconds=idle_seconds, plannedRounds=rounds, thresholdMs=target_ms, runs=[])
    def save():
        pending = output.with_suffix(output.suffix + ".tmp")
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        pending.replace(output)

    save()
    # Use the report volume so a recording can be measured on the same storage as the user's project.
    with tempfile.TemporaryDirectory(prefix="numi-idle-", dir=output.parent) as work:
        recording = Path(work) / "fold.numicloth"
        for number in range(1, rounds + 1):
            time.sleep(idle_seconds)
            try:
                row = run(app, 350, recording)
                data = recording.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                frames = len(json.loads(data)["frames"])
            except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError, KeyError) as error:
                failure = {"round": number, "reason": str(error)}
                if isinstance(error, subprocess.CalledProcessError):
                    failure.update(returnCode=error.returncode, stderr=(error.stderr or "")[-4000:])
                report.update(status="failed", interruptedRound=failure)
                save()
                raise
            if expected is None:
                expected = digest
            report["runs"].append(dict(round=number, **row, frames=frames, recordingSHA256=digest,
                                       recordingMatches=(frames == 1401 and digest == expected)))
            save()
            recording.unlink()

    mismatches = [row["round"] for row in report["runs"] if not row["recordingMatches"]]
    missing_archives = [r["round"] for r in report["runs"] if require_world_archive and not r["precompiledWorldPipelines"]]
    missing_cloth = [r["round"] for r in report["runs"] if require_cloth_archive and
                     any(not r.get(prefix+"Total") or r.get(prefix+"Hits") != r[prefix+"Total"]
                         for prefix in ("clothSolver", "clothAdapter"))]
    report.update(requiredClothArchive=require_cloth_archive, missingClothArchiveRounds=missing_cloth,
                  requiredWorldArchive=require_world_archive, missingWorldArchiveRounds=missing_archives,
                  referenceSHA256=expected, referenceSource="provided" if reference else "first launch",
                  recordingMismatchRounds=mismatches)
    values = [row["coldRecordedTickMs"] for row in report["runs"]]
    misses = [i for i, value in enumerate(values, start=1) if value >= target_ms]
    # Read the binary identities after timing, keeping a first installation cold.
    root = app / "Contents"
    plist = plistlib.loads((root / "Info.plist").read_bytes())
    report.update(status="failed" if misses or mismatches or missing_archives or missing_cloth else "passed", missedRounds=misses,
                  recordedTicksUnderTarget=rounds-len(misses), medianRecordedTickMs=statistics.median(values),
                  maxRecordedTickMs=max(values), build=plist["CFBundleVersion"])
    for key, path in (("helperSHA256", "Helpers/numi-panda-cloth"),
                      ("clothShaderSHA256", "Resources/NeuralCloth/NumiNeuralCloth.metallib")):
        report[key] = hashlib.sha256((root / path).read_bytes()).hexdigest()
    save()
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("app", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--rounds", type=int, default=8)
    cli.add_argument("--idle-seconds", type=float, default=30)
    cli.add_argument("--target-ms", type=float, default=20)
    cli.add_argument("--reference", type=Path, help="A trusted full recording from the same build and inputs")
    cli.add_argument("--require-cloth-archive", action="store_true", help="Require every cloth and pad pipeline to load from the archive.")
    cli.add_argument("--require-world-archive", action="store_true",
                     help="Require the packaged GPU archive to supply a world pipeline on every launch")
    args = cli.parse_args()
    if args.rounds < 1 or not math.isfinite(args.idle_seconds) or args.idle_seconds < 0:
        cli.error("Choose at least one round and a finite, nonnegative idle interval.")
    if not math.isfinite(args.target_ms) or args.target_ms <= 0:
        cli.error("Choose a finite, positive time limit.")
    result = verify(args.app, args.output, args.rounds, args.idle_seconds, args.target_ms, args.reference, args.require_world_archive, args.require_cloth_archive)
    print(f"{result['recordedTicksUnderTarget']}/{args.rounds} recorded first ticks below "
          f"{args.target_ms:g} ms. Slowest {result['maxRecordedTickMs']:.3f} ms.")
    if result["recordingMismatchRounds"]:
        print("Recording mismatches in rounds", result["recordingMismatchRounds"])
    if result["missingWorldArchiveRounds"]:
        print("No precompiled world pipelines in rounds", result["missingWorldArchiveRounds"])
    if result["missingClothArchiveRounds"]:
        print("Incomplete cloth pipeline archives in rounds", result["missingClothArchiveRounds"])
    raise SystemExit(0 if result["status"] == "passed" else 1)
