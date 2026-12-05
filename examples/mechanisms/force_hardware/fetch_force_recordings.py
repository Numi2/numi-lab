"""Fetch the hash-pinned compression records or individual PoseIt ZIP members."""

import argparse
import hashlib
import json
import os
import struct
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

PROFILES = Path(__file__).resolve().parents[1] / "force_profiles"


def poseit_member(archive, name, meta):
    start = meta["offset"]
    # The extra allowance accommodates the local ZIP header and its extra fields.
    stop = start + 30 + len(name.encode()) + 1024 + meta["compressed"] - 1
    url = f"https://drive.usercontent.google.com/download?export=download&confirm=t&id={archive}&range_token={start}-{stop}"
    req = Request(
        url, headers={"Range": f"bytes={start}-{stop}", "User-Agent": "Numi-Lab"}
    )
    with urlopen(req, timeout=60) as res:
        if res.status != 206 or not res.headers.get("Content-Range", "").startswith(
            f"bytes {start}-{stop}/"
        ):
            raise ValueError("PoseIt server did not return the requested bounded range")
        block = res.read(stop - start + 1)
    if block[:4] != b"PK\x03\x04" or len(block) != stop - start + 1:
        raise ValueError(f"Invalid local ZIP header for {name}")
    method = struct.unpack_from("<H", block, 8)[0]
    length, extra = struct.unpack_from("<2H", block, 26)
    if block[30 : 30 + length].decode() != name:
        raise ValueError(f"Unexpected PoseIt member at {start}")
    begin = 30 + length + extra
    compressed = block[begin : begin + meta["compressed"]]
    if method == 8:
        return zlib.decompress(compressed, -15)
    if method == 0:
        return compressed
    raise ValueError(f"Unrecognized ZIP compression mode {method}")


def fetch(which, out):
    if which == "poseit":
        manifest = json.loads((PROFILES / "poseit-members.json").read_text())
        jobs = [(key, val["sha256"], val) for key, val in manifest["members"].items()]
    else:
        jobs = [
            (str(Path(name).relative_to("osf-raw")), sha, url)
            for name, url, sha in json.loads(
                (PROFILES / "foam-sources.json").read_text()
            )
        ]

    def copy(job):
        name, sha, metadata = job
        target = out / name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == sha:
            return
        if which == "poseit":
            data = poseit_member(manifest["archiveID"], name, metadata)
        else:
            with urlopen(metadata, timeout=60) as resp:
                data = resp.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Source checksum mismatch for {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            temp_path.write_bytes(data)
            os.replace(temp_path, target)
        finally:
            temp_path.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(copy, jobs))
    print(f"{len(jobs)} verified {which} source files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("which", choices=["poseit", "foam"])
    parser.add_argument("out", type=Path)
    fetch(**vars(parser.parse_args()))
