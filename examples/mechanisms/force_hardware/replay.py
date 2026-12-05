"""Replay every packaged tool segment and compare independently authored numerical fields."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


def verify(cli, local_path, peer_path, report):
    rows = []
    fields = (
        "packed",
        "trace",
        "poses",
        "inspection",
        "recording",
        "backend",
        "solverRevision",
    )
    with (
        ZipFile(local_path) as local,
        ZipFile(peer_path) as peer,
        tempfile.TemporaryDirectory() as tmp,
    ):
        names = sorted(local.namelist())
        if (
            sorted(peer.namelist()) != names
            or len({p.split("-part")[0] for p in names}) != 90
        ):
            raise ValueError("Incomplete or mismatched corpus")
        path = Path(tmp) / "fixture.numibench"
        for name in names:
            own = local.read(name)
            other = peer.read(name)
            a, b = [json.loads(blob)["mechanism"] for blob in (own, other)]
            if any(a.get(k) != b.get(k) for k in fields):
                raise ValueError("Cross-Mac numerical mismatch in " + name)
            for blob in (own, other):
                path.write_bytes(blob)
                subprocess.run(
                    [cli, "--verify-bench", path], check=True, stdout=subprocess.DEVNULL
                )
            rows.append(
                dict(
                    document=name,
                    localSHA256=hashlib.sha256(own).hexdigest(),
                    peerSHA256=hashlib.sha256(other).hexdigest(),
                )
            )
    report.write_text(json.dumps(rows, indent=2))
    print(f"{len(rows)} local and {len(rows)} peer tool segments passed.")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
