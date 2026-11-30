"""Video jobs on disk: one directory per job, no database.

<root>/<id>/
  request.json   written once at creation
  state.json     replaced atomically; written only by the holder of runner.lock
  runner.lock    flock held for the runner's whole life: the liveness signal
  runner.pid     engine.pgid     for stopping and orphan cleanup
  cancel         marker: someone asks the job to stop
  grant          memory reservation in GB, written by the router
  job.log  inputs/  output.mp4  thumbnail.jpg

Everything the router, the CLI and the memory manager need to know can be read
from here, so jobs survive router restarts.
"""
from __future__ import annotations

import fcntl
import os
import re
import shutil
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from .schema import TERMINAL, JobInputs, JobRequest, JobState

if TYPE_CHECKING:
    from ..config import ModelConfig

_ID = re.compile(r"video_[0-9a-f]{32}")

_NEXT = {
    "queued": {"queued", "in_progress", "failed"},
    "in_progress": {"in_progress", "completed", "failed"},
    "completed": set(),
    "failed": set(),
}


class IllegalTransition(RuntimeError):
    pass


@dataclass
class Job:
    request: JobRequest
    state: JobState

    @property
    def id(self) -> str:
        return self.request.id

    @property
    def finished(self) -> bool:
        return self.state.status in TERMINAL


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    tmp.write_text(text)
    os.replace(tmp, path)


class JobStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def job_dir(self, job_id: str) -> Path:
        if not _ID.fullmatch(job_id):
            raise ValueError(f"not a video job id: {job_id!r}")
        return self.root / job_id

    # ── records ────────────────────────────────────────────────────────────

    def create(
        self,
        *,
        model: "ModelConfig",
        mode: str,
        prompt: str,
        inputs: Mapping[str, Path | Sequence[Path]] | None = None,
        **fields: Any,
    ) -> Job:
        """Create a queued job. Input files are moved into the job directory.

        The directory appears under its final name only once it is complete.
        """
        job_id = f"video_{uuid.uuid4().hex}"
        staging = self.root / f".tmp-{job_id}"
        (staging / "inputs").mkdir(parents=True)
        try:
            stored: dict[str, Any] = {}
            for key, value in (inputs or {}).items():
                many = not isinstance(value, Path)
                paths = list(value) if many else [value]
                names = []
                for i, path in enumerate(paths):
                    name = f"inputs/{key}{f'_{i}' if many else ''}{path.suffix.lower()}"
                    shutil.move(path, staging / name)
                    names.append(name)
                stored[key] = names if many else names[0]
            request = JobRequest(
                id=job_id,
                created_at=time.time(),
                model=model.name,
                mode=mode,
                prompt=prompt,
                snapshot=model.model_dump(),
                inputs=JobInputs(**stored),
                **fields,
            )
            state = JobState()
            (staging / "request.json").write_text(request.model_dump_json(indent=2))
            (staging / "state.json").write_text(state.model_dump_json())
            os.replace(staging, self.root / job_id)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return Job(request, state)

    def get(self, job_id: str) -> Job | None:
        if not _ID.fullmatch(job_id):
            return None
        directory = self.root / job_id
        try:
            return Job(
                JobRequest.model_validate_json((directory / "request.json").read_text()),
                JobState.model_validate_json((directory / "state.json").read_text()),
            )
        except (OSError, ValidationError):
            return None

    def ids(self) -> list[str]:
        """Names of the job directories, without reading them."""
        if not self.root.exists():
            return []
        return [p.name for p in self.root.iterdir() if _ID.fullmatch(p.name)]

    def list(self) -> list[Job]:
        """All jobs, oldest first."""
        jobs = [j for i in self.ids() if (j := self.get(i)) is not None]
        return sorted(jobs, key=lambda j: (j.request.created_at, j.id))

    def update(self, job_id: str, **changes: Any) -> JobState:
        """Change a job's state. The caller must hold the job's lock."""
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        old = job.state.status
        new = changes.get("status", old)
        if new not in _NEXT[old]:
            raise IllegalTransition(f"{job_id}: {old} → {new}")
        if new == "in_progress" and job.state.started_at is None:
            changes.setdefault("started_at", time.time())
        if new in TERMINAL:
            changes.setdefault("completed_at", time.time())
            changes.setdefault("stage", None)
        state = JobState.model_validate({**job.state.model_dump(), **changes})
        write_atomic(self.job_dir(job_id) / "state.json", state.model_dump_json())
        return state

    def delete(self, job_id: str) -> None:
        fd = self.try_lock(job_id)
        if fd is None:
            raise RuntimeError(f"{job_id} is still running")
        try:
            doomed = self.root / f".tmp-delete-{job_id}"
            os.replace(self.job_dir(job_id), doomed)
            shutil.rmtree(doomed, ignore_errors=True)
        finally:
            os.close(fd)

    # ── liveness ───────────────────────────────────────────────────────────

    def try_lock(self, job_id: str) -> int | None:
        """Exclusive lock on the job. Returns the fd (close to release) or None.

        The lock belongs to the open file, so it can be handed to a child
        process and stays held until that process exits, however it exits.
        """
        fd = os.open(self.job_dir(job_id) / "runner.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        return fd

    def is_running(self, job_id: str) -> bool:
        try:
            fd = os.open(self.job_dir(job_id) / "runner.lock", os.O_RDONLY)
        except FileNotFoundError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(fd)
        return False

    # ── markers ────────────────────────────────────────────────────────────

    def request_cancel(self, job_id: str) -> None:
        (self.job_dir(job_id) / "cancel").touch()

    def cancel_requested(self, job_id: str) -> bool:
        return (self.job_dir(job_id) / "cancel").exists()

    def grant_memory(self, job_id: str, gb: float) -> None:
        write_atomic(self.job_dir(job_id) / "grant", repr(float(gb)))

    def clear_grant(self, job_id: str) -> None:
        (self.job_dir(job_id) / "grant").unlink(missing_ok=True)

    def granted_gb(self, job_id: str) -> float | None:
        try:
            return float((self.job_dir(job_id) / "grant").read_text())
        except (OSError, ValueError):
            return None
