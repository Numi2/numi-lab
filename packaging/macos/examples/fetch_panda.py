"""Prepare the pinned, offline Mac Panda example. Reuse verified build-cache files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

UPSTREAM = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/"
    "eea4c7431b63da8278b0ff31638e0b0e941cec0e/franka_emika_panda/"
)


def prepare(entry, root, source):
    digest, name = entry.split("  ")
    dest = root / name
    if dest.is_file() and sha256(dest.read_bytes()).hexdigest() == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        if source:
            shutil.copyfile(source / name, temp)
        else:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "3",
                    "--max-time",
                    "120",
                    "--output",
                    str(temp),
                    UPSTREAM + name,
                ],
                check=True,
            )
        if sha256(temp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Panda content hash differs for {name}")
        os.chmod(temp, 0o644)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    entries = Path(__file__).with_name("panda.sha256").read_text().splitlines()
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda entry: prepare(entry, args.output, args.source), entries))
