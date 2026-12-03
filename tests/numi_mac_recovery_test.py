"""Exercise both document editors across termination of an isolated GUI process."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

exe, study = (Path(arg).resolve() for arg in sys.argv[1:3])
with tempfile.TemporaryDirectory(prefix="numi-app-recovery-") as directory:
    root = Path(directory)
    env = dict(
        os.environ,
        NUMI_WINDOW_CHECK_PROJECT=str(study),
        NUMI_RECOVERY_DIRECTORY=str(root),
        NUMI_MAC_RENDER_720P="1",
    )
    with (root / "checkpoint.log").open("w+") as log:
        child = subprocess.Popen(
            [exe, "--check"],
            env=dict(env, NUMI_CHECK_EDITOR_STAGE="checkpoint"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            until = time.monotonic() + 100
            while not (root / "checkpoint-ready").is_file():
                if child.poll() is not None or time.monotonic() > until:
                    log.seek(0)
                    raise RuntimeError(
                        "Failed to checkpoint both windows\n" + log.read()[-3000:]
                    )
                time.sleep(0.1)
            child.kill()
            assert child.wait(10) == -signal.SIGKILL
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    output = subprocess.run(
        [exe, "--check"],
        env=dict(env, NUMI_CHECK_EDITOR_STAGE="restore"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    assert (
        output.returncode == 0
        and "interrupted-session restore, save and replay passed" in output.stdout
    ), output.stdout[-3500:]
    assert (root / "recovered.numistudy").is_file()
    assert not [x for x in root.iterdir() if x.is_dir()], list(root.iterdir())
    print(
        "PASS: Edit menu undo/redo in both editors, SIGKILL, recovery of two incomplete documents, save, replay and journal cleanup"
    )
