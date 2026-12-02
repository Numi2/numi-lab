"""Record, verify and branch portable native simulation replays."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

from .experiment import Experiment


_FORMAT = "numi.replay.v1"
_EVIDENCE = ("actions.f32", "state.tsv", "outcomes.f32", "observations.f32", "timeline.tsv")
_PACK_OPTIONS = ("--world-pack", "--task-pack", "--robot-actuator-pack",
                 "--sensor-program-pack", "--reality-program-pack")
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_PANDA_HOME = (0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2,
               math.pi / 4, .035, .035)
_PANDA_REWARD_CHANNELS = frozenset({
    "reward", "task_reward", "grasp_reward", "lift_reward",
    "object_position_reward", "placement_reward",
})


def _reward_rounding_count(recorded: bytes, actual: bytes, channels: list[str]) -> int | None:
    """Count rounding differences in derived Panda scores, or reject the trace."""
    if recorded == actual:
        return 0
    if not channels or len(recorded) != len(actual) or len(recorded) % (4 * len(channels)):
        return None
    count = 0
    for index, ((first,), (second,)) in enumerate(zip(
        struct.iter_unpack("<I", recorded), struct.iter_unpack("<I", actual), strict=True,
    )):
        if first == second:
            continue
        if channels[index % len(channels)] not in _PANDA_REWARD_CHANNELS:
            return None
        first_magnitude = first & 0x7fffffff
        second_magnitude = second & 0x7fffffff
        if max(first_magnitude, second_magnitude) >= 0x7f800000:  # NaN or infinity
            return None
        flushed = min(first_magnitude, second_magnitude) == 0 and max(first_magnitude, second_magnitude) < 0x00800000
        if not flushed and ((first ^ second) >> 31 or abs(first - second) > 2):
            return None
        count += 1
    return count


def _panda_tabletop(experiment: Experiment) -> bool:
    return json.loads((experiment.project / "project.json").read_text()).get("profile") == "panda_tabletop"


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as contents:
        for block in iter(lambda: contents.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file(root: Path, name: str) -> Path:
    path = root / name
    if Path(name).name != name or path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe replay file {name}")
    return path


def _replays(experiment: Experiment) -> Path:
    directory = experiment.project / "Replays"
    if directory.is_symlink():
        raise ValueError("The replay directory must be stored inside the project")
    return directory


def _location(experiment: Experiment, name: str) -> Path:
    if not _ID.fullmatch(name):
        raise ValueError("Use up to 64 lowercase letters, digits and hyphens for a replay ID")
    folder = _replays(experiment) / name
    if folder.is_symlink():
        raise ValueError("The replay must be stored inside the project")
    return folder


def _pack_digests(experiment: Experiment) -> dict[str, str]:
    arguments = json.loads(experiment.scene.read_text())["arguments"]
    names = [arguments[arguments.index(option) + 1] for option in _PACK_OPTIONS]
    return {name: _digest(_file(experiment.project, name)) for name in names}


def _capture(experiment: Experiment, folder: Path, manifest: dict) -> dict:
    force = folder / "force.tsv" if manifest["contact_body"] else None
    drive = folder / "drive.f32" if manifest.get("drive_effort_count") else None
    result = experiment.run(
        steps=manifest["controls"], seed=manifest["seed"],
        action_clip=folder / "actions.f32", state_trace=folder / "state.tsv",
        contact_force_trace=force, contact_body=manifest["contact_body"],
        outcome_trace=folder / "outcomes.f32", observation_trace=folder / "observations.f32",
        drive_effort_trace=drive,
        replay_backend=manifest.get("physics_backend", "legacy") if manifest.get("physics_backend") != "auto" else None,
    )
    backend = manifest.get("physics_backend")
    if backend not in (None, "auto", "legacy") and result.stats.get("physics_backend") != backend:
        raise ValueError("The recorded physics backend is unavailable for this project")
    if result.stats["failed_environment_steps"]:
        raise ValueError("The replay contains a rejected physics step")
    if result.stats["action_count"] != manifest["action_count"]:
        raise ValueError("The native action width changed")
    if "outcome_channels" in manifest and result.stats["outcome_trace_channels"] != manifest["outcome_channels"]:
        raise ValueError("The native outcome channel layout changed")
    return result.stats


def _timeline(
    experiment: Experiment, folder: Path, manifest: dict, *,
    outcome_data: bytes | None = None, output: Path | None = None,
) -> None:
    settings = json.loads((experiment.project / "project.json").read_text())
    profile = settings.get("profile")
    width = manifest["action_count"]
    actions = struct.iter_unpack(f"<{width}f", (folder / "actions.f32").read_bytes())
    outcomes = manifest["outcome_channels"]
    if outcome_data is None:
        outcome_data = (folder / "outcomes.f32").read_bytes()
    stride = 4 * len(outcomes)
    drive_width = manifest.get("drive_effort_count") or 0
    drive = (folder / "drive.f32").read_bytes() if drive_width else b""
    limits = [channel["maximum_effort"] for channel in settings.get("action_channels", ())]
    have_limits = bool(drive_width and drive_width == len(limits) and all(limit > 0 for limit in limits))
    forces: dict[int, dict[str, float]] = {}
    if manifest["contact_body"]:
        with (folder / "force.tsv").open(newline="") as source:
            for row in csv.DictReader(source, delimiter="\t"):
                tick, name = int(row["tick"]), row["other_body"]
                entry = forces.setdefault(tick, {})
                entry[name] = entry.get(name, 0.0) + float(row["normal_force_n"])
    panda = profile == "panda_tabletop"
    with (folder / "state.tsv").open() as states, (output or folder / "timeline.tsv").open("w", newline="") as dest:
        header = next(states)
        writer = csv.writer(dest, delimiter="\t", lineterminator="\n")
        channels = ["control", "peak_normalized_command", "commands_at_limit", *outcomes]
        if panda:
            channels += ["arm_tracking_rms_deg", "left_jaw_n", "right_jaw_n", "object_z_m"]
        if have_limits:
            channels += ["peak_drive_fraction", "drive_terms_at_limit"]
        writer.writerow(channels)
        for index, (control, state) in enumerate(zip(actions, states, strict=True)):
            tick = index + 1
            fields = state.split()
            if int(fields[0]) != tick or not header.startswith("# step"):
                raise ValueError("Invalid native replay tick order")
            row = [tick, max(map(abs, control)), sum(abs(value) >= 1 - 1e-6 for value in control)]
            row += struct.unpack_from(f"<{len(outcomes)}f", outcome_data, index * stride)
            if panda:
                tracking = math.degrees(math.sqrt(sum(
                    (float(q) - home - 2.5 * action) ** 2
                    for q, home, action in zip(fields[1:8], _PANDA_HOME[:7], control[:7])
                ) / 7))
                contacts = forces.get(tick, {})
                left = contacts.get("panda_leftfinger", 0.0) if manifest["contact_body"] else ""
                right = contacts.get("panda_rightfinger", 0.0) if manifest["contact_body"] else ""
                row += [tracking, left, right, float(fields[12])]
            if have_limits:
                effort = struct.unpack_from(f"<{drive_width}f", drive, 4 * drive_width * index)
                fractions = [abs(value / limit) for value, limit in zip(effort, limits)]
                row += [max(fractions), sum(value >= 1 - 1e-6 for value in fractions)]
            writer.writerow(row)


def record_replay(experiment: Experiment, name: str, action_clip: Path, *,
                  label: str, failure_control: int, seed: int = 0,
                  contact_body: str | None = None, drive_effort: bool = False) -> Path:
    """Store a finite clip, native traces and the marked control in a project.

    The caller marks a task-level event. Rejected physics steps fail recording.
    Controls are one-based accepted simulation controls.
    """
    return _record(experiment, name, action_clip, label=label, checkpoint=failure_control,
                   seed=seed, contact_body=contact_body, drive_effort=drive_effort)


def _record(experiment: Experiment, name: str, action_clip: Path, *,
            label: str, checkpoint: int, seed: int, contact_body: str | None,
            drive_effort: bool, parent: Path | None = None) -> Path:
    destination = _location(experiment, name)
    if destination.exists():
        raise FileExistsError(destination)
    settings = json.loads((experiment.project / "project.json").read_text())
    width = settings["action_count"]
    clip = Path(action_clip)
    size = clip.stat().st_size
    if not 0 < size <= 4 * 1024 * 1024 or width < 1 or size % (4 * width):
        raise ValueError("The action clip must contain complete frames and fit in 4 MiB")
    controls = size // (4 * width)
    if not 1 <= checkpoint <= controls or not 0 <= seed < 2**64 or not 0 < len(label) <= 160:
        raise ValueError("Provide a valid control, unsigned seed and replay label")
    packs = _pack_digests(experiment)
    destination.parent.mkdir(exist_ok=True)
    if destination.parent.resolve().parent != experiment.project:
        raise ValueError("The replay directory must be stored inside the project")
    with TemporaryDirectory(prefix=".recording-", dir=destination.parent) as scratch:
        staging = Path(scratch) / name
        staging.mkdir()
        (staging / "actions.f32").write_bytes(clip.read_bytes())
        manifest = {
            "format": _FORMAT, "label": label, "seed": seed, "controls": controls,
            "action_count": width, "failure_control": checkpoint, "contact_body": contact_body,
            "physics_inputs": packs, "parent": None,
        }
        if drive_effort:
            # Readback is opt-in. The native rollout reports the accepted velocity width.
            manifest["drive_effort_count"] = width
        manifest["physics_backend"] = (_read(experiment, parent.name)[1].get("physics_backend", "legacy")
                                       if parent is not None else "auto")
        stats = _capture(experiment, staging, manifest)
        manifest["physics_backend"] = stats.get("physics_backend", "legacy")
        if drive_effort:
            manifest["drive_effort_count"] = stats["drive_effort_count"]
        manifest["outcome_channels"] = stats["outcome_trace_channels"]
        manifest["actor_observation_count"] = stats["actor_observation_count"]
        _timeline(experiment, staging, manifest)
        if parent is not None:
            _verify_checkpoint(experiment, parent, staging, manifest)
            manifest["parent"] = {"id": parent.name, "after_control": checkpoint,
                                  "run_sha256": _digest(parent / "run.json")}
        manifest["evidence"] = {file.name: _digest(file) for file in staging.iterdir()}
        (staging / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(destination)
    return destination


def _read(experiment: Experiment, name: str) -> tuple[Path, dict]:
    folder = _location(experiment, name)
    manifest = json.loads(_file(folder, "run.json").read_text())
    manifest.setdefault("contact_body", None)
    if manifest["format"] != _FORMAT or manifest["physics_inputs"] != _pack_digests(experiment):
        raise ValueError("Replay belongs to a different project or physics configuration")
    expected = set(_EVIDENCE)
    if manifest["contact_body"]:
        expected.add("force.tsv")
    if manifest.get("drive_effort_count"):
        expected.add("drive.f32")
    if manifest["evidence"].keys() != expected:
        raise ValueError("Incomplete replay evidence")
    for file, digest in manifest["evidence"].items():
        if _digest(_file(folder, file)) != digest:
            raise ValueError(f"Replay evidence changed: {file}")
    if not 1 <= manifest["failure_control"] <= manifest["controls"]:
        raise ValueError("The marked replay control is out of range")
    if (_file(folder, "actions.f32").stat().st_size !=
            manifest["action_count"] * manifest["controls"] * 4):
        raise ValueError("Replay action bytes do not match its recorded shape")
    return folder, manifest


def _same_timeline(original: bytes, replay: bytes, controls: int) -> bool:
    """Swift and Python can spell equal Float64 display values differently."""
    left = original.splitlines()[:controls + 1]
    right = replay.splitlines()[:controls + 1]
    if left == right:
        return True
    if len(left) != controls + 1 or len(right) != controls + 1 or left[0] != right[0]:
        return False
    names = left[0].split(b"\t")
    for before, after in zip(left[1:], right[1:], strict=True):
        if before == after:
            continue
        a, b = before.split(b"\t"), after.split(b"\t")
        if len(a) != len(names) or len(b) != len(names):
            return False
        for column, old, new in zip(names, a, b, strict=True):
            if old == new:
                continue
            try:
                old_number, new_number = float(old), float(new)
            except ValueError:
                return False
            if not math.isfinite(old_number) or not math.isfinite(new_number):
                return False
            if old_number == new_number:
                continue
            if (column != b"arm_tracking_rms_deg" or abs(old_number - new_number) >
                    4 * max(math.ulp(old_number), math.ulp(new_number))):
                return False
    return True


def verify_replay(experiment: Experiment, name: str, *, strict: bool = False) -> dict:
    """Reconstruct native state and verify the recording.

    Panda reward scores may round differently on another GPU. Pass strict=True
    to require identical bytes for those scores as well.
    """
    source, manifest = _read(experiment, name)
    with TemporaryDirectory(prefix="numi-replay-") as scratch:
        target = Path(scratch)
        (target / "actions.f32").write_bytes((source / "actions.f32").read_bytes())
        stats = _capture(experiment, target, manifest)
        recorded_outcomes = None
        rounded = 0
        for file, digest in manifest["evidence"].items():
            if file == "timeline.tsv" or _digest(target / file) == digest:
                continue
            if file == "outcomes.f32" and not strict and _panda_tabletop(experiment):
                recorded_outcomes = (source / file).read_bytes()
                count = _reward_rounding_count(
                    recorded_outcomes, (target / file).read_bytes(), manifest["outcome_channels"],
                )
                if count is not None:
                    rounded = count
                    continue
            raise ValueError(f"Native replay differs from recorded evidence: {file}")
        _timeline(experiment, target, manifest, outcome_data=recorded_outcomes)
        if not _same_timeline((source / "timeline.tsv").read_bytes(),
                              (target / "timeline.tsv").read_bytes(), manifest["controls"]):
            raise ValueError("Native replay differs from recorded evidence: timeline.tsv")
    stats["replay_reward_rounding_count"] = rounded
    return stats


def branch_replay(experiment: Experiment, source: str, name: str, actions: Path, *,
                  label: str, after_control: int) -> Path:
    """Verify a source and branch by replacing only its suffix action bytes.

    The checkpoint is rebuilt by the native runner by replaying the original
    reset and action prefix, including solver warm starts.
    """
    folder, manifest = _read(experiment, source)
    if not 1 <= after_control < manifest["controls"]:
        raise ValueError("Branch after an accepted control with a remaining suffix")
    verify_replay(experiment, source)
    width = manifest["action_count"] * 4
    prefix = (folder / "actions.f32").read_bytes()[:after_control * width]
    tail = Path(actions)
    if tail.stat().st_size != (manifest["controls"] - after_control) * width:
        raise ValueError("Supply one new action frame for every remaining control")
    with TemporaryDirectory(prefix="numi-branch-") as scratch:
        clip = Path(scratch) / "actions.f32"
        clip.write_bytes(prefix + tail.read_bytes())
        return _record(
            experiment, name, clip, label=label, checkpoint=after_control,
            seed=manifest["seed"], contact_body=manifest["contact_body"],
            drive_effort=bool(manifest.get("drive_effort_count")), parent=folder,
        )


def _verify_checkpoint(experiment: Experiment, source: Path, target: Path, manifest: dict) -> None:
    checkpoint = manifest["failure_control"]
    prefix_rows = checkpoint + 1
    if ((source / "state.tsv").read_bytes().splitlines()[:prefix_rows] !=
            (target / "state.tsv").read_bytes().splitlines()[:prefix_rows]):
        raise ValueError("The branch changed state.tsv before the checkpoint")
    if manifest["contact_body"]:
        def forces(path: Path) -> list[bytes]:
            rows = path.read_bytes().splitlines()[1:]
            return [row for row in rows if int(row.split(maxsplit=1)[0]) <= checkpoint]

        if forces(source / "force.tsv") != forces(target / "force.tsv"):
            raise ValueError("The branch changed contact evidence before the checkpoint")
    widths = {"outcomes.f32": len(manifest["outcome_channels"]),
              "observations.f32": manifest["actor_observation_count"],
              "drive.f32": manifest.get("drive_effort_count", 0)}
    recorded_prefix = None
    for name, width in widths.items():
        if width:
            bound = 4 * checkpoint * width
            with (source / name).open("rb") as original, (target / name).open("rb") as branch:
                recorded, actual = original.read(bound), branch.read(bound)
            if recorded == actual and len(recorded) == bound:
                continue
            if (name == "outcomes.f32" and len(recorded) == bound and _panda_tabletop(experiment)
                    and _reward_rounding_count(recorded, actual, manifest["outcome_channels"]) is not None):
                recorded_prefix = recorded
                continue
            raise ValueError(f"The branch changed {name} before the checkpoint")
    timeline = (target / "timeline.tsv").read_bytes()
    if recorded_prefix is not None:
        outcomes = (target / "outcomes.f32").read_bytes()
        with TemporaryDirectory(prefix="numi-branch-check-") as temporary:
            comparison = Path(temporary) / "timeline.tsv"
            _timeline(experiment, target, manifest,
                      outcome_data=recorded_prefix + outcomes[len(recorded_prefix):], output=comparison)
            timeline = comparison.read_bytes()
    if not _same_timeline((source / "timeline.tsv").read_bytes(), timeline, checkpoint):
        raise ValueError("The branch changed timeline.tsv before the checkpoint")
