"""Compile and run portable Numi robot projects using the native Mac app."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from typing import Iterable, Sequence


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    stats: dict
    state_trace: Path | None
    contact_trace: Path | None
    action_clip: bytes | None = None
    contact_force_trace: Path | None = None
    outcome_trace: Path | None = None
    observation_trace: Path | None = None
    drive_effort_trace: Path | None = None


class Experiment:
    """A project and its native tools. Each run begins from the authored reset."""

    def __init__(self, project: Path, *, rollout: Path, metallib: Path):
        self.project = Path(project).resolve()
        self.rollout = Path(rollout).resolve()
        self.metallib = Path(metallib).resolve()
        candidates = list(self.project.glob("*.numi-window.json"))
        if len(candidates) != 1:
            raise ValueError("Expected one compiled scene in the project directory")
        self.scene = candidates[0]

    @classmethod
    def open(cls, project: Path, *, app: Path) -> Experiment:
        """Open a portable project with the tools from an installed Mac app."""
        contents = Path(app).resolve() / "Contents"
        return cls(project, rollout=contents / "MacOS" / "metalrobo_task_rollout",
                   metallib=contents / "Resources" / "MetalRobo.metallib")

    @classmethod
    def compile(
        cls, urdf: Path, project: Path, *, app: Path, srdf: Path | None = None,
        gravity: float | None = None, friction: float = 0.8, effort: float = 0.1,
    ) -> Experiment:
        """Cook a URDF or supported MJCF XML into an empty project."""
        contents = Path(app).resolve() / "Contents"
        metallib = contents / "Resources" / "MetalRobo.metallib"
        source = Path(urdf).resolve()
        arguments = [
            contents / "Helpers" / "metalrobo_numi_window_catalog_compile",
            "--mjcf" if source.suffix.lower() == ".xml" else "--urdf", str(source),
            "--output", str(Path(project).resolve()), "--metallib", str(metallib),
            "--friction", str(friction), "--effort", str(effort),
        ]
        if gravity is not None:
            arguments += ["--gravity", str(gravity)]
        if srdf is not None:
            arguments += ["--srdf", str(Path(srdf).resolve())]
        result = subprocess.run(arguments, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or "The robot could not be compiled")
        return cls.open(project, app=app)

    def run(
        self, *, steps: int = 200, environments: int = 1, chunk: int = 1,
        physics_substeps: int | None = None, seed: int = 0,
        actions: Iterable[Sequence[float]] | None = None,
        action_clip: Path | None = None, action_stream: Path | None = None,
        state_trace: Path | None = None, contact_trace: Path | None = None,
        state_trace_environment: int = 0,
        contact_force_trace: Path | None = None, contact_body: str | None = None,
        outcome_trace: Path | None = None, observation_trace: Path | None = None,
        drive_effort_trace: Path | None = None, replay_backend: str | None = None,
    ) -> ExperimentResult:
        """Run the stored controller or broadcast explicit normalized actions.

        Explicit rows follow the project's action_channels order. Their packed
        Float32 bytes are returned for export and replay via action_clip.
        The native runner holds the final action if the rollout outlasts the clip.
        """
        if sum(source is not None for source in (actions, action_clip, action_stream)) > 1:
            raise ValueError("Provide one action source")
        arguments = [
            self.rollout, "--scene-file", str(self.scene), "--headless",
            "--metallib", str(self.metallib), "--steps", str(steps),
            "--envs", str(environments), "--chunk", str(chunk),
            "--seed", str(seed),
        ]
        if physics_substeps is not None:
            arguments += ["--physics-substeps", str(physics_substeps)]
        if state_trace is not None:
            arguments += ["--state-trace", str(state_trace)]
        if state_trace_environment:
            arguments += ["--state-trace-environment", str(state_trace_environment)]
        if contact_trace is not None:
            arguments += ["--contact-trace", str(contact_trace)]
        if contact_force_trace is not None:
            arguments += ["--contact-force-trace", str(contact_force_trace)]
        if contact_body is not None:
            arguments += ["--contact-body", contact_body]
        if outcome_trace is not None:
            arguments += ["--outcome-trace", str(outcome_trace)]
        if observation_trace is not None:
            arguments += ["--observation-trace", str(observation_trace)]
        if drive_effort_trace is not None:
            arguments += ["--drive-effort-trace", str(drive_effort_trace)]
        if action_clip is not None:
            arguments += ["--action-clip", str(Path(action_clip).resolve())]
        if action_stream is not None:
            arguments += ["--action-stream", str(Path(action_stream).resolve())]
        submitted_clip = None
        with tempfile.TemporaryDirectory(prefix="numi-actions-") as temporary:
            if actions is not None:
                clip = Path(temporary) / "actions.f32"
                width = None
                with clip.open("wb") as target:
                    for row in actions:
                        if len(row) == 0 or any(not math.isfinite(x) or abs(x) > 1 for x in row):
                            raise ValueError("Action rows require finite values in [-1, 1]")
                        if width is not None and len(row) != width:
                            raise ValueError("Action rows must have the same width")
                        width = len(row)
                        target.write(struct.pack(f"<{width}f", *row))
                if width is None:
                    raise ValueError("Provide at least one action row")
                expected = json.loads((self.project / "project.json").read_text()).get("action_count")
                if expected is not None and expected != width:
                    raise ValueError("Action rows must contain one value per project actuator")
                submitted_clip = clip.read_bytes()
                arguments += ["--action-clip", str(clip)]
            env = None if replay_backend is None else {**os.environ, "NUMI_MAC_REPLAY_BACKEND": replay_backend}
            result = subprocess.run(arguments, check=True, capture_output=True, text=True, env=env)
        stats = json.loads(result.stdout)
        if submitted_clip is not None:
            digest = hashlib.sha256(submitted_clip).hexdigest()
            if stats.get("action_clip_sha256", digest) != digest:
                raise ValueError("The native runner reported different action bytes")
            stats["action_clip_sha256"] = digest
            stats.pop("action_clip", None)
        return ExperimentResult(stats, state_trace, contact_trace, submitted_clip, contact_force_trace,
                                outcome_trace, observation_trace, drive_effort_trace)
