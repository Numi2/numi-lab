"""Check a full mechanical study on two mounted volumes through the Mac app.

Pass the app executable and two existing identical .numistudy files. The first
volume must have room to compile the model. The second must have room for the
document and unpacked source, but insufficient room for the compiled meshes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def available(path):
    stats = os.statvfs(path)
    return stats.f_frsize * stats.f_bavail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("roomy_study", type=Path)
    parser.add_argument("limited_study", type=Path)
    args = parser.parse_args()
    assert args.roomy_study.stat().st_dev != args.limited_study.stat().st_dev
    original = digest(args.roomy_study)
    assert digest(args.limited_study) == original
    report = []
    for study, expect_full in [(args.limited_study, True), (args.roomy_study, False)]:
        before = available(study)
        result = subprocess.run([args.executable, "--verify-study", study],
                                capture_output=True, text=True, timeout=180)
        after = available(study)
        if expect_full:
            assert result.returncode != 0 and "Code=640" in result.stderr, result.stderr
            assert "enough space on" in result.stderr, result.stderr
            # Allow small directory metadata changes on these dedicated test volumes.
            assert before - after < 1024 * 1024, (before, after)
        else:
            assert result.returncode == 0 and "Study check passed." in result.stdout, result.stderr
        assert digest(study) == original
        report.append(dict(expectedOutOfSpace=expect_full, availableBefore=before,
                           availableAfter=after, exitCode=result.returncode,
                           message=(result.stderr.strip() if expect_full else result.stdout.strip())))
    print(json.dumps(dict(documentSHA256=original, runs=report), indent=2))


if __name__ == "__main__":
    main()
