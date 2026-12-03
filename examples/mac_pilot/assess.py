"""Assess private, observed human sessions for the next Mac release."""
import argparse
import base64
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import plistlib
import statistics
import subprocess
import tempfile

def assess(app, records):
    exe = app / "Contents/MacOS/metalrobo_task_rollout"
    with (app / "Contents/Info.plist").open("rb") as f:
        info = plistlib.load(f)
    required = {"mechanical", "electrothermal"}
    passed = defaultdict(set)
    models = defaultdict(set)
    revisited = []
    elapsed, blockers, invalid = [], [], []
    attempts = sorted(records.glob("*.json"))
    for path in attempts:
        try:
            r = json.loads(path.read_text())
            participant, domain = r["participant"].strip(), r["domain"]
            if not participant or domain not in required or r["user_supplied"] is not True or r["owns_or_may_share"] is not True:
                raise ValueError("Needs a real participant, supported pilot domain and permission for their model")
            model = path.parent / r["model"]
            with model.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(source.read()).hexdigest()
            if digest != r["model_sha256"]:
                raise ValueError("Original model digest differs")
            models[participant].add(digest)
            if r["return_visit"] is True:
                revisited.append((participant, digest))
            if r["release_blocker"].strip():
                blockers.append([path.name, r["release_blocker"]])
            if r["finished_unaided"] is not True:
                continue
            seconds = r["seconds_to_first_comparison"]
            if type(seconds) not in (float,int) or not math.isfinite(seconds) or seconds <= 0 or not r["decision"].strip():
                raise ValueError("Completed attempts need elapsed time and a design decision")
            study = path.parent / r["study"]
            doc = json.loads(study.read_text())
            actual = "mechanical" if doc.get("robot") else doc["network"]["domain"]
            if actual != domain or len(doc["runs"]) < 4 or str(doc.get("applicationBuild")) != info["CFBundleVersion"] or doc.get("sourceRevision") != info.get("NumiSourceRevision"):
                raise ValueError("Study must contain the candidate's baseline and three alternatives in the stated domain")
            if domain == "mechanical":
                sources = doc["robot"]["files"]
                if not any(hashlib.sha256(base64.b64decode(data, validate=True)).hexdigest() == digest
                           for name,data in sources.items() if Path(name).suffix.lower() in (".xml",".urdf")):
                    raise ValueError("Original model hash is absent from the study source bundle")
            else:
                with tempfile.TemporaryDirectory() as scratch:
                    recooked = Path(scratch) / "source.numistudy"
                    subprocess.run([exe,"--make-study",model,recooked], check=True, capture_output=True)
                    if json.loads(recooked.read_text())["network"] != doc["network"]:
                        raise ValueError("Supplied network model differs from the pinned study source")
            subprocess.run([exe, "--verify-study", study], check=True, capture_output=True)
            elapsed.append(seconds)
            recipient = r["recipient"].strip()
            if recipient and recipient != participant and r["recipient_reproduced_unaided"] is True and r["recipient_decision"].strip():
                passed[domain].add(participant)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as e:
            invalid.append([path.name, str(e)])
    returned = sorted({p for p,d in revisited if models[p] - {d}})
    ready = (all(passed[d] for d in required) and len(set.union(*(passed[d] for d in required))) >= 2
             and bool(returned) and not blockers and not invalid)
    return {"build": info["CFBundleVersion"], "decision": "Ready for release-owner review" if ready else "HOLD",
            "attempts": len(attempts), "completed_unaided": len(elapsed), "median_seconds": statistics.median(elapsed) if elapsed else None,
            "independent_handoffs": {d:len(passed[d]) for d in sorted(required)}, "returned_with_second_model": len(returned),
            "unresolved_blockers": blockers, "invalid_records": invalid}, ready

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    if not args.records.is_dir():
        parser.error("Supply a folder of observed pilot attempts")
    result, ready = assess(args.app, args.records)
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if ready else 1)
