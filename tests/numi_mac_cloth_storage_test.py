"""Exercise incomplete cloth saves without filling the Mac's disk."""
import argparse
import json
from pathlib import Path
import resource
import signal
import subprocess
import tempfile


def restrict_output(size):
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))


def verify(app):
    contents = app / "Contents"
    resources = contents / "Resources"
    shaders = resources / "NeuralCloth"
    commands = {
        "panda": [contents / "Helpers/numi-panda-cloth", resources,
                  resources / "Examples/Panda Tabletop.numiproject", "fold", "4"],
        "sheet": [contents / "Helpers/numi-cloth", shaders / "NumiNeuralCloth.metallib",
                  shaders / "nedo-fp32.bin", "drop", "neural", "9", "4", "12"],
    }
    results = []
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "fold.numicloth"
        for scene, command in commands.items():
            subprocess.run([*command, path], check=True, capture_output=True)
            original = path.read_bytes()
            if not json.loads(original).get("frames"):
                raise ValueError(f"{scene} produced no reference frames")
            for limit in (8192, len(original) - 1):
                proc = subprocess.run([*command, path], capture_output=True, text=True,
                                      preexec_fn=lambda: restrict_output(limit))
                truncated = path.read_bytes()
                if proc.returncode == 0 or "cloth recording" not in proc.stderr.lower() or proc.stdout.strip():
                    raise RuntimeError(f"{scene} accepted an incomplete save at {limit} bytes: "
                                       f"exit {proc.returncode}, {proc.stderr.strip()}")
                if len(truncated) > limit or not original.startswith(truncated):
                    raise ValueError(f"Unexpected partial recording in {scene}")
                results.append(dict(scene=scene, limit=limit, saved=len(truncated),
                                    error=proc.stderr.strip(), exit=proc.returncode))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    print(json.dumps(verify(parser.parse_args().app), indent=2))
