"""Exercise the public document commands and count actual mechanism helper launches."""
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

cli, helper = (Path(arg).resolve() for arg in sys.argv[1:])
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    contents = root / "Numi Test.app/Contents"
    macos, helpers = contents / "MacOS", contents / "Helpers"
    macos.mkdir(parents=True)
    helpers.mkdir()
    (contents / "Info.plist").write_bytes(plistlib.dumps(dict(
        CFBundleExecutable=cli.name, CFBundleIdentifier="com.numi.document-budget-test",
        CFBundlePackageType="APPL", CFBundleVersion="1")))
    app = macos / cli.name
    shutil.copy2(cli, app)
    for directory in ("lib", "Frameworks"):
        (contents / directory).symlink_to(cli.parent.parent / directory)
    recorder = helpers / "metalrobo_mechanism"
    recorder.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$NUMI_TEST_LOG"\nexec "$NUMI_TEST_HELPER" "$@"\n')
    recorder.chmod(0o755)
    log = root / "calls"
    env = dict(os.environ, NUMI_TEST_LOG=str(log), NUMI_TEST_HELPER=str(helper))
    xml = root / "mechanism.xml"
    xml.write_text('<mujoco><worldbody><body><joint type="slide"/><geom type="sphere" '
                   'size=".05" mass="1"/></body></worldbody></mujoco>')
    doc = root / "model.numibench"
    run = "--run-mechanism"
    for arguments, expected in [
        (["--make-mechanism", xml, doc], ["--compile-mechanism", run]),
        (["--run-bench", doc, doc], [run]),
        (["--compare-bench", doc, doc], [run, run]),
        (["--compare-bench", doc, doc], [run, run]),
        (["--verify-bench", doc], [run, run]),
        (["--export-bench", doc, root / "result.csv"], [run, run]),
    ]:
        log.write_text("")
        subprocess.run([app, *arguments], env=env, check=True, capture_output=True)
        calls = log.read_text().splitlines()
        assert calls == expected, (arguments[0], calls, expected)
        print(arguments[0], len(calls))
    saved = json.loads(doc.read_text())
    rows = saved["mechanism"]["referenceTrace"].splitlines()
    fields = rows[1].split(",")
    fields[1] = str(float(fields[1]) + 1)
    rows[1] = ",".join(fields)
    saved["mechanism"]["referenceTrace"] = "\\n".join(rows) + "\\n"
    doc.write_text(json.dumps(saved))
    result = subprocess.run([app, "--compare-bench", doc, doc], env=env, capture_output=True)
    assert result.returncode != 0, "comparison accepted a corrupted saved reference"

    # The original no-slip request must survive import, including the backend
    # selection. Geometry extraction is lazy and adds no physics helper calls.
    xml.write_text(xml.read_text().replace("<mujoco>", '<mujoco><option noslip_iterations="1"/>'))
    log.write_text("")
    subprocess.run([app, "--make-mechanism", xml, doc], env=env, check=True, capture_output=True)
    imported = json.loads(doc.read_text())["mechanism"]
    assert imported["backend"] == "mujoco" and imported["requiresNoSlip"] is True
    assert log.read_text().splitlines() == ["--compile-mechanism", run]
    subprocess.run([app, "--verify-bench", doc], env=env, check=True, capture_output=True)

    source = root / "recording.csv"
    source.write_text("time [ms],q.0 [m]\n0,0\n10,.001\n20,.002\n")
    recorded = root / "recorded.numibench"
    for arguments, expected in [
        (["--record-controls", doc, source, recorded], ["--channel-catalog", run]),
        (["--verify-bench", recorded], [run]),
        (["--inspect-errors", recorded, root / "errors.json"], []),
        (["--export-recording", recorded, root / "aligned.csv"], []),
    ]:
        log.write_text("")
        subprocess.run([app, *arguments], env=env, check=True, capture_output=True)
        assert log.read_text().splitlines() == expected, arguments[0]

    # A colleague importing the same relative mesh tree from another folder
    # gets the same embedded model, with asset names relative to the source.
    models = []
    for folder_name in ("engineer-one", "engineer-two"):
        directory = root / folder_name
        directory.mkdir()
        (directory / "tet.obj").write_text("v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\n"
                                         "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
        scene = directory / "model.xml"
        scene.write_text('<mujoco><asset><mesh name="shape" file="tet.obj"/></asset>'
                         '<worldbody><body><joint/><geom type="mesh" mesh="shape"/></body></worldbody></mujoco>')
        result = subprocess.run([app, "--make-mechanism", scene, doc], env=env, capture_output=True)
        assert result.returncode == 0, result.stderr
        models.append(json.loads(doc.read_text())["mechanism"]["packed"])
    assert models[0] == models[1], "relative mesh import captured the authoring directory"
